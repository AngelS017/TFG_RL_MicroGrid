import os
import random
import numpy as np
import gymnasium as gym
import torch


def set_global_seeds(seed):
    """
    Set global random seeds across `random`, `numpy`, `torch`, and `PYTHONHASHSEED` for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value.

    Returns
    -------
    None
        Configures global random number generators in place.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


class SafeScaleReward(gym.Wrapper):
    """
    Scales rewards by dividing by a fixed factor and optionally subtracts the
    exogenous baseline cost (Control Variate) and battery opportunity cost during training.
    This preserves relative differences between good and bad rewards while removing
    the massive variance of uncontrollable demand/solar fluctuations, allowing the
    Critic to learn the exact marginal value of battery storage.

    Parameters
    ----------
    env : gym.Env
        The environment to wrap.
    reward_scale : float, optional
        Fixed divisor used to scale step rewards (default: 10_000.0).
    clip_reward : float, optional
        Symmetric clipping bound `[-clip_reward, +clip_reward]` applied after scaling (default: 10.0).
    subtract_baseline : bool, optional
        Whether to apply differential reward shaping (`baseline_cost - opportunity_cost`) (default: True).
    """

    def __init__(self, env, reward_scale=10_000.0, clip_reward=10.0, subtract_baseline=True):
        super().__init__(env)
        self.reward_scale = reward_scale
        self.clip_reward = clip_reward
        self.subtract_baseline = subtract_baseline
        unwrapped = self.env.unwrapped
        self.grid = list(unwrapped._modules['grid'])[0] if 'grid' in unwrapped._modules else None
        self.batt = list(unwrapped._modules['battery'])[0] if 'battery' in unwrapped._modules else None

        # Dynamically compute battery opportunity cost (water value per internal kWh) from the scenario's
        # grid import tariffs, CO2 intensity, battery efficiency, and wear cost.
        self.opportunity_cost_per_kwh = 0.0
        if self.grid is not None and self.batt is not None:
            imp_prices = self.grid._time_series[:, 0]
            co2_series = self.grid._time_series[:, 2]
            if float(np.max(imp_prices) - np.min(imp_prices)) > 1e-6:
                unit_grid_cost = imp_prices + co2_series * float(self.grid.cost_per_unit_co2)
                v_int = float(self.batt.efficiency) * unit_grid_cost - float(self.batt.battery_cost_cycle)
                offpeak_mask = imp_prices <= (float(np.min(imp_prices)) + 1e-6)
                self.opportunity_cost_per_kwh = max(0.0, float(np.max(v_int[offpeak_mask])))

    def step(self, action):
        """
        Execute the action in the environment and apply baseline subtraction, opportunity cost, and reward scaling.

        Parameters
        ----------
        action : np.ndarray
            Action to execute in the wrapped environment.

        Returns
        -------
        tuple
            Tuple containing `(obs, scaled_reward, terminated, truncated, info)`.
        """
        # Compute exogenous baseline cost and battery charge BEFORE stepping (since step advances current_step)
        baseline_cost = 0.0
        charge_before = float(self.batt._current_charge) if self.batt is not None else 0.0
        if self.subtract_baseline and self.grid is not None:
            net_load = float(self.env.unwrapped.compute_net_load())
            if net_load > 0.0:
                grid_import = min(net_load, float(self.grid.max_import))
                # grid.get_cost returns a negative value (reward = -cost); baseline_cost is positive cost
                baseline_cost = -float(self.grid.get_cost(grid_import, as_source=True, as_sink=False))

        obs, reward, terminated, truncated, info = self.env.step(action)

        # Protection against environment NaN/Inf
        if not np.isfinite(reward):
            reward = -self.reward_scale  # Strong but finite penalty
        elif self.subtract_baseline:
            # Add back the unavoidable exogenous baseline cost so reward = 0 when "Grid-Only",
            # and subtract the scenario-calibrated opportunity cost (water value) of discharged battery energy
            # so discharging in off-peak yields a strictly negative reward (< 0) while peak yields (> 0).
            charge_after = float(self.batt._current_charge) if self.batt is not None else 0.0
            discharged_internal = max(0.0, charge_before - charge_after)
            opportunity_cost = self.opportunity_cost_per_kwh * discharged_internal
            reward = reward + baseline_cost - opportunity_cost

        # Scale by fixed factor: preserves relative differences
        scaled_reward = reward / self.reward_scale

        # Final clip to avoid exploding gradients in extreme cases
        scaled_reward = np.clip(scaled_reward, -self.clip_reward, self.clip_reward)

        return obs, float(scaled_reward), terminated, truncated, info


class StretchedBoundaryActionWrapper(gym.ActionWrapper):
    """
    Maps the interval [eps, 1 - eps] of the Beta distribution exactly to [0.0, 1.0].
    Allows the continuous agent to output exact 0.0 (shut down modules completely)
    and exact 1.0 (maximum capacity) without suffering from the asymptotic tail of the Beta distribution.

    Parameters
    ----------
    env : gym.Env
        The environment to wrap.
    eps : float, optional
        Boundary margin stretched linearly to 0.0 and 1.0 (default: 0.05).
    """

    def __init__(self, env, eps=0.05):
        super().__init__(env)
        self.eps = eps

    def action(self, action):
        """
        Linearly stretch and clip the input action from `[eps, 1 - eps]` to `[0.0, 1.0]`.

        Parameters
        ----------
        action : np.ndarray
            Raw action in `[0.0, 1.0]` sampled from the Beta distribution.

        Returns
        -------
        np.ndarray
            Stretched action clipped to the wrapped environment's action space bounds.
        """
        stretched = (action - self.eps) / (1.0 - 2.0 * self.eps)
        return np.clip(stretched, self.env.action_space.low, self.env.action_space.high)


class SlackBusWrapper(gym.ActionWrapper):
    """
    Scenario-agnostic Slack Bus and physical coherence wrapper for PyMgrid:
    - Dynamically reduces the agent's action space to the active controllable modules
      `[a_batt, a_gen]` in `[0, 1]`, eliminating the phantom grid action (which polluted
      PPO's joint `log_prob`) and unifying diesel generator control.
    - Fixes the PyMgrid bug where `BatteryModule.reset()` does not restore `_current_charge`
      and `_soc` at the start of each episode.
    - Enforces deterministic 100% capture of free solar surplus (`net_load < 0`) and maps
      `a_batt` in `[0, 1]` directly to battery discharge `[0, max_useful_dis]` without dead
      zones when `net_load >= 0`, optionally applying a 4-5h PV forecast pre-solar reserve.
    - Analytically computes the grid Slack Bus action (`P_grid = net_load - P_gen - P_batt`)
      and reconstructs the normalized PyMgrid action vector in the scenario's module order.

    Parameters
    ----------
    env : gym.Env
        The continuous PyMgrid environment to wrap.
    use_presolar_reserve : bool, optional
        Whether to preserve an overnight battery SoC reserve until solar generation enters
        the 4-5h forecast horizon (default: True).
    presolar_reserve_soc : float, optional
        Battery SoC level in `[0.0, 1.0]` reserved overnight before solar recharge enters
        the 4-5h forecast horizon (default: 0.58, clamped to `[min_soc, 1.0]`).
    """

    def __init__(self, env, use_presolar_reserve=True, presolar_reserve_soc=0.58):
        super().__init__(env)
        unwrapped = self.env.unwrapped
        self.use_presolar_reserve = use_presolar_reserve
        self.presolar_reserve_soc = float(np.clip(presolar_reserve_soc, 0.0, 1.0))

        self.batt = list(unwrapped._modules['battery'])[0] if 'battery' in unwrapped._modules else None
        self.genset = list(unwrapped._modules['genset'])[0] if 'genset' in unwrapped._modules else None
        self.grid = list(unwrapped._modules['grid'])[0] if 'grid' in unwrapped._modules else None
        self.pv = list(unwrapped._modules['pv'])[0] if 'pv' in unwrapped._modules else None

        # Action order expected by PyMgrid's nested action space (varies by scenario architecture)
        self.module_action_order = list(unwrapped._nested_action_space.spaces.keys())

        # Active agent actions: [battery] and/or [genset] depending on which controllable modules exist
        self.active_modules = []
        if self.batt is not None:
            self.active_modules.append('battery')
        if self.genset is not None:
            self.active_modules.append('genset')
        self.action_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(max(1, len(self.active_modules)),), dtype=np.float32
        )

        # Read battery physical bounds dynamically from the scenario
        if self.batt is not None:
            self.batt_zero_point = float(self.batt.to_normalized([0.0], act=True))
            self.batt_max_chg = float(self.batt.max_external_charge)
            self.batt_max_dis = float(self.batt.max_external_discharge)
            self.batt_min_soc = float(self.batt.min_soc)
            self.batt_max_cap = float(self.batt.max_capacity)
            self.batt_eff = float(self.batt.efficiency)
            # Pre-solar overnight reserve as a battery SoC level in [min_soc, 1.0]
            reserve_soc = max(self.batt_min_soc, self.presolar_reserve_soc)
            self.reserve_cap = reserve_soc * self.batt_max_cap
        else:
            self.batt_zero_point = 0.5
            self.batt_max_chg = 0.0
            self.batt_max_dis = 0.0
            self.batt_min_soc = 0.0
            self.batt_max_cap = 0.0
            self.batt_eff = 1.0
            self.reserve_cap = 0.0

        # Read genset physical bounds dynamically from the scenario
        if self.genset is not None:
            self.genset_min_pwr = float(self.genset.running_min_production)
            self.genset_max_pwr = float(self.genset.running_max_production)
        else:
            self.genset_min_pwr = 0.0
            self.genset_max_pwr = 0.0

        # Read grid physical bounds dynamically from the scenario
        if self.grid is not None:
            self.grid_max_import = float(self.grid.max_import)
            self.grid_max_export = float(self.grid.max_export)
        else:
            self.grid_max_import = 0.0
            self.grid_max_export = 0.0

        # Read PV scale dynamically from the scenario for the 4-5h pre-solar horizon check
        if self.pv is not None:
            self.pv_max = float(np.max(self.pv._time_series))
            self.pv_horizon_threshold = 0.135 * self.pv_max
        else:
            self.pv_max = 0.0
            self.pv_horizon_threshold = 0.0

    def reset(self, *, seed=None, options=None):
        """
        Reset the environment and restore the battery's initial charge and state of charge (SoC).

        Parameters
        ----------
        seed : int or None, optional
            Random seed for the environment reset (default: None).
        options : dict or None, optional
            Additional options for the environment reset (default: None).

        Returns
        -------
        tuple
            Tuple containing `(obs, info)` from the reset environment.
        """
        # Fix PyMgrid bug: BatteryModule.reset() does not reset _current_charge or _soc
        if self.batt is not None:
            self.batt._current_charge, self.batt._soc = self.batt._init_battery(
                self.batt.init_charge, self.batt.init_soc
            )
        return super().reset(seed=seed, options=options)

    def action(self, action):
        """
        Transform the 2D agent action `[a_batt, a_gen]` into the 4D normalized PyMgrid action vector
        `[a_batt_out, a_gen_stat_out, a_gen_pwr_out, a_grid]` enforcing Slack Bus power balance.

        Parameters
        ----------
        action : np.ndarray
            Agent action vector of shape `(2,)` (or `(4,)` for backward compatibility) in `[0.0, 1.0]`.

        Returns
        -------
        np.ndarray
            Normalized 4-element action vector for PyMgrid.
        """
        # Unpack agent actions dynamically according to active controllable modules
        action = np.atleast_1d(action)
        a_batt = 0.0
        a_gen = 0.0
        if len(action) == len(self.active_modules):
            for idx, mod_name in enumerate(self.active_modules):
                if mod_name == 'battery':
                    a_batt = float(action[idx])
                elif mod_name == 'genset':
                    a_gen = float(action[idx])
        elif len(action) == 2:
            a_batt, a_gen = float(action[0]), float(action[1])
        else:
            a_batt, a_gen = float(action[0]), float(action[1] * action[2])

        # 1. INSTANTANEOUS NET LOAD (Demand - Photovoltaics)
        net_load = float(self.env.unwrapped.compute_net_load())

        # 2. BATTERY: Physical operation coherent with the sign of net_load without dead zones
        if self.batt is not None:
            if net_load < 0.0:
                # Free solar surplus (surplus_pv = -net_load > 0):
                # Fully absorb available free solar surplus without wasting it to the grid at 0 €/kWh
                surplus_pv = -net_load
                max_useful_chg = min(float(self.batt.max_consumption), surplus_pv)
                p_batt = -max_useful_chg
            else:
                # Positive net demand (net_load >= 0):
                # Map the full [0.0, 1.0] range of a_batt to discharging [0.0, max_useful_dis]
                if self.use_presolar_reserve:
                    if self.pv is not None and self.pv_max > 0.0:
                        step_idx = self.pv.current_step
                        pv_horizon = float(np.sum(self.pv._time_series[step_idx + 4 : step_idx + 6]))
                    else:
                        pv_horizon = float('inf')

                    if pv_horizon <= self.pv_horizon_threshold:
                        avail_dis = max(0.0, (float(self.batt._current_charge) - self.reserve_cap) * self.batt_eff)
                        max_useful_dis = min(float(self.batt.max_production), avail_dis, net_load)
                    else:
                        max_useful_dis = min(float(self.batt.max_production), net_load)
                else:
                    max_useful_dis = min(float(self.batt.max_production), net_load)
                p_batt = a_batt * max_useful_dis

            # Convert actual p_batt back to the exact normalized PyMgrid action
            a_batt_out = float(self.batt.to_normalized([p_batt], act=True))
            a_batt_out = np.clip(a_batt_out, 0.0, 1.0)
        else:
            p_batt = 0.0
            a_batt_out = self.batt_zero_point

        # 3. DIESEL GENERATOR: Unified control (turned off if no genset or a_gen < 0.50)
        if self.genset is None or a_gen < 0.50:
            p_gen = 0.0
            a_gen_stat_out = 0.0
            a_gen_pwr_out = 0.0
        else:
            # Continuously maps [0.50, 1.0] to [genset_min_pwr, genset_max_pwr]
            frac_gen = (a_gen - 0.50) / 0.50
            p_gen = self.genset_min_pwr + frac_gen * (self.genset_max_pwr - self.genset_min_pwr)
            a_gen_stat_out = 1.0
            genset_action = self.genset.to_normalized(
                [a_gen_stat_out, p_gen],
                act=True
            )
            genset_action = np.clip(genset_action, 0.0, 1.0)
            a_gen_stat_out = float(genset_action[0])
            a_gen_pwr_out = float(genset_action[1])

        # 4. SLACK BUS: The electrical grid absorbs the exact remaining difference
        p_grid_slack = net_load - p_gen - p_batt

        if self.grid is not None:
            p_grid_clipped = np.clip(p_grid_slack, -self.grid_max_export, self.grid_max_import)
            a_grid = float(self.grid.to_normalized([p_grid_clipped], act=True))
            a_grid = np.clip(a_grid, 0.0, 1.0)
        else:
            a_grid = 0.5

        # Reconstruct the normalized action vector in the exact order expected by this scenario
        env_action_parts = []
        for mod_name in self.module_action_order:
            if mod_name == 'battery':
                env_action_parts.append(a_batt_out)
            elif mod_name == 'genset':
                env_action_parts.extend([a_gen_stat_out, a_gen_pwr_out])
            elif mod_name == 'grid':
                env_action_parts.append(a_grid)

        self.last_env_action = np.array(env_action_parts, dtype=np.float64)
        return self.last_env_action

    def step(self, action):
        """
        Execute the action in the environment and attach the reconstructed 4D `env_action` to `info`.

        Parameters
        ----------
        action : np.ndarray
            Agent action vector.

        Returns
        -------
        tuple
            Tuple containing `(obs, reward, terminated, truncated, info)`.
        """
        obs, reward, terminated, truncated, info = super().step(action)
        info["env_action"] = self.last_env_action
        return obs, reward, terminated, truncated, info


def make_env_continuous(base_env, seed, use_presolar_reserve=True, presolar_reserve_soc=0.58):
    """
    Create a factory function (`thunk`) that initializes and wraps a continuous PyMgrid
    environment for PPO training.

    Parameters
    ----------
    base_env : callable
        Zero-argument callable returning a `ContinuousMicrogridEnv` instance.
    seed : int
        Random seed used to initialize the environment and its spaces.
    use_presolar_reserve : bool, optional
        Whether to enable the overnight pre-solar battery reserve in `SlackBusWrapper` (default: True).
    presolar_reserve_soc : float, optional
        Battery SoC level in `[0.0, 1.0]` reserved overnight before solar recharge enters
        the 4-5h forecast horizon (default: 0.58, clamped to `[min_soc, 1.0]`).

    Returns
    -------
    callable
        Factory function returning the wrapped training environment.
    """
    def thunk():
        env = base_env()
        # Slack Bus and Physical Coherence Wrapper
        env = SlackBusWrapper(
            env,
            use_presolar_reserve=use_presolar_reserve,
            presolar_reserve_soc=presolar_reserve_soc
        )
        # Boundary stretching [0.05, 0.95] -> [0.0, 1.0] over the 2 actions [a_batt, a_gen]
        env = StretchedBoundaryActionWrapper(env, eps=0.05)
        env = gym.wrappers.RecordEpisodeStatistics(env)

        # PyMgrid already normalizes observations internally to [0, 1]!
        # We only add a safety clip in case the unbounded variable (-inf) causes an extreme spike
        env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10), observation_space=env.observation_space)

        # Fixed reward scaling
        env = SafeScaleReward(env, reward_scale=10_000.0, clip_reward=10.0)

        # Ensure actions do not exceed bounds
        env = gym.wrappers.ClipAction(env)

        # Set the seed properly in Gymnasium
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)

        return env

    return thunk


def make_env_continuous_test(base_env, seed, use_presolar_reserve=True, presolar_reserve_soc=0.58):
    """
    Create a factory function (`thunk`) that initializes and wraps a continuous PyMgrid
    environment for deterministic evaluation (without reward scaling).

    Parameters
    ----------
    base_env : callable
        Zero-argument callable returning a `ContinuousMicrogridEnv` instance.
    seed : int
        Random seed used to initialize the environment and its spaces.
    use_presolar_reserve : bool, optional
        Whether to enable the overnight pre-solar battery reserve in `SlackBusWrapper` (default: True).
    presolar_reserve_soc : float, optional
        Battery SoC level in `[0.0, 1.0]` reserved overnight before solar recharge enters
        the 4-5h forecast horizon (default: 0.58, clamped to `[min_soc, 1.0]`).

    Returns
    -------
    callable
        Factory function returning the wrapped evaluation environment.
    """
    def thunk():
        env = base_env()
        # Slack Bus and Physical Coherence Wrapper in test
        env = SlackBusWrapper(
            env,
            use_presolar_reserve=use_presolar_reserve,
            presolar_reserve_soc=presolar_reserve_soc
        )
        # Boundary stretching [0.05, 0.95] -> [0.0, 1.0] over the 2 actions [a_batt, a_gen]
        env = StretchedBoundaryActionWrapper(env, eps=0.05)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10), observation_space=env.observation_space)
        env = gym.wrappers.ClipAction(env)

        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        return env

    return thunk


def make_env_discrete(base_env, seed, max_episode_steps):
    """
    Create a factory function (`thunk`) that initializes and wraps a discrete PyMgrid
    environment for PPO training.

    Parameters
    ----------
    base_env : callable
        Zero-argument callable returning a `DiscreteMicrogridEnv` instance.
    seed : int
        Random seed used to initialize the environment and its spaces.
    max_episode_steps : int
        Maximum number of timesteps before episode truncation.

    Returns
    -------
    callable
        Factory function returning the wrapped discrete environment.
    """
    def thunk():
        env = base_env()
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)

        # Set the seed properly in Gymnasium
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)

        return env

    return thunk

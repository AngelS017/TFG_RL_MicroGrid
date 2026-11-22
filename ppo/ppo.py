import os
import time
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.tensorboard.summary import hparams
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast

from .ppo_buffer import PPORolloutBuffer
from .envs_utils import set_global_seeds

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
torch.use_deterministic_algorithms(True, warn_only=True)


class RunningMeanStd:
    """
    Exponential moving average (EMA) tracker of return mean and variance
    used for Value Function Normalization (VFN) in the PPO Critic.

    Parameters
    ----------
    momentum : float, optional
        EMA update weight for new batch statistics (default: 0.05).
    shape : tuple of int, optional
        Shape of the tracked statistics tensors (default: ()).
    device : str or torch.device, optional
        Device where the mean and variance tensors are stored (default: "cpu").
    **kwargs : dict
        Additional keyword arguments for compatibility.
    """

    def __init__(self, momentum=0.05, shape=(), device="cpu", **kwargs):
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.momentum = momentum
        self.first_step = True

    def update(self, x):
        """
        Update the running mean and variance with a new batch of returns.

        Parameters
        ----------
        x : torch.Tensor
            Batch of return values used to update the EMA statistics.

        Returns
        -------
        None
            Updates `self.mean` and `self.var` in place.
        """
        batch_mean = torch.mean(x, dim=0)
        batch_var = torch.var(x, dim=0, unbiased=False)

        if self.first_step:
            self.mean = batch_mean
            self.var = batch_var
            self.first_step = False
        else:
            self.mean = (1.0 - self.momentum) * self.mean + self.momentum * batch_mean
            self.var = (1.0 - self.momentum) * self.var + self.momentum * batch_var


@torch.jit.script
def compiled_compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_observation_done: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    num_rollout_steps: int
):
    """
    TorchScript-compiled Generalized Advantage Estimation (GAE) and target return computation.

    Parameters
    ----------
    rewards : torch.Tensor
        Rollout rewards tensor of shape `(num_rollout_steps, num_envs)`.
    values : torch.Tensor
        Critic value predictions of shape `(num_rollout_steps, num_envs)`.
    dones : torch.Tensor
        Episode termination flags of shape `(num_rollout_steps, num_envs)`.
    next_observation_done : torch.Tensor
        Termination flag for the bootstrap observation after the last rollout step.
    next_value : torch.Tensor
        Critic value prediction for the bootstrap observation after the last rollout step.
    gamma : float
        Discount factor for future rewards.
    gae_lambda : float
        Exponential weight discount factor lambda for GAE.
    num_rollout_steps : int
        Number of steps in the rollout trajectory.

    Returns
    -------
    tuple of torch.Tensor
        Tuple containing `(advantages, returns)`.
    """
    advantages = torch.zeros_like(rewards)
    lastgaelam = torch.zeros_like(rewards[0])  # Initialize with correct shape

    for t in range(num_rollout_steps - 1, -1, -1):
        if t == num_rollout_steps - 1:
            nextnonterminal = 1.0 - next_observation_done
            nextvalues = next_value.squeeze()  # Vital squeeze here
        else:
            nextnonterminal = 1.0 - dones[t + 1]
            nextvalues = values[t + 1]

        # Compute delta and flatten any extra dimensions to [num_envs]
        delta = (rewards[t] + gamma * nextvalues * nextnonterminal - values[t]).squeeze()
        lastgaelam = (delta + gamma * gae_lambda * nextnonterminal * lastgaelam).squeeze()

        advantages[t] = lastgaelam

    returns = advantages + values
    return advantages, returns


class PPO:
    """
    Proximal Policy Optimization (PPO) trainer with clipped surrogate objective,
    Generalized Advantage Estimation (GAE) recalculated per epoch, Value Function
    Normalization (VFN), mixed-precision training, and `torch.compile` acceleration.

    Parameters
    ----------
    run_name : str
        Identifier for the TensorBoard log directory and test action CSV export.
    agent : DiscreteAgent or ContinuousAgent
        Actor-Critic neural network module.
    vectorized_environments : gym.vector.VectorEnv
        Vectorized training environment instance.
    learning_rate_actor : float, optional
        Learning rate for the Actor parameters in AdamW (default: 3e-4).
    learning_rate_critic : float, optional
        Learning rate for the Critic parameters in AdamW (default: 1e-3).
    max_grad_norm : float, optional
        Maximum L2 norm for gradient clipping (default: 0.5).
    num_rollout_steps : int, optional
        Number of steps collected per environment per rollout (default: 2048).
    num_epochs : int, optional
        Number of optimization epochs over each rollout batch (default: 10).
    minibatch_size : int, optional
        Minibatch size used during each optimization epoch (default: 32).
    gamma : float, optional
        Discount factor for future rewards (default: 0.99).
    gae_lambda : float, optional
        Lambda parameter for Generalized Advantage Estimation (default: 0.95).
    normalize_advantages : bool, optional
        Whether to standardize advantages across the rollout batch (default: True).
    clip_threshold : float, optional
        PPO surrogate clipping parameter epsilon (default: 0.2).
    entropy_loss_coefficient : float, optional
        Weight coefficient for the policy entropy bonus (default: 0.0).
    value_loss_coefficient : float, optional
        Weight coefficient for the Critic MSE value loss (default: 0.5).
    target_kl_earlystop : float or None, optional
        KL divergence threshold for early stopping of update epochs (default: None).
    device : torch.device or None, optional
        Device (CPU or CUDA) used for training (default: None).
    seed : int, optional
        Global random seed for reproducibility (default: 1234).
    verbose : bool, optional
        Whether to print loss and diagnostic metrics after each rollout update (default: False).
    """

    def __init__(
        self,
        run_name,
        agent,
        vectorized_environments,
        learning_rate_actor=3e-4,
        learning_rate_critic=1e-3,
        max_grad_norm=0.5,
        num_rollout_steps=2048,
        num_epochs=10,
        minibatch_size=32,
        gamma=0.99,
        gae_lambda=0.95,
        normalize_advantages=True,
        clip_threshold=0.2,
        entropy_loss_coefficient=0.0,
        value_loss_coefficient=0.5,
        target_kl_earlystop=None,
        device=None,
        seed=1234,
        verbose=False
    ):
        # Auto-capture all arguments like PyTorch Lightning's save_hyperparameters()
        _args = locals().copy()
        for key in ['self', 'agent', 'vectorized_environments', 'device', 'verbose']:
            del _args[key]

        self.run_name = run_name
        self.agent = torch.compile(agent, mode="reduce-overhead")
        self.vectorized_environments = vectorized_environments
        self.seed = seed
        set_global_seeds(seed)
        self.device = device
        self.verbose = verbose

        # Save optimizer and learning rates
        self.learning_rate_actor = learning_rate_actor
        self.learning_rate_critic = learning_rate_critic
        self.max_grad_norm = max_grad_norm
        self.optimizer = torch.optim.AdamW([
            {'params': agent.actor.parameters(), 'lr': learning_rate_actor},
            {'params': agent.critic.parameters(), 'lr': learning_rate_critic},
        ])

        # Save training params
        self.num_envs = vectorized_environments.num_envs
        self.num_rollout_steps = num_rollout_steps
        self.num_epochs = num_epochs
        self.batch_size = self.num_rollout_steps * self.num_envs
        self.minibatch_size = minibatch_size

        # Save PPO params
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.normalize_advantages = normalize_advantages
        self.clip_threshold = clip_threshold
        self.entropy_loss_coefficient = entropy_loss_coefficient
        self.value_loss_coefficient = value_loss_coefficient
        self.target_kl_earlystop = target_kl_earlystop

        # Initialize PPO Rollout Buffer
        self.ppo_buffer = PPORolloutBuffer(
            num_rollout_steps,
            self.num_envs,
            vectorized_environments.observation_space,
            vectorized_environments.action_space,
            device
        )

        self.global_timestep = 0
        self.episode_returns_history = []
        self.episodes_finished_count = 0

        # Initialize TensorBoard
        self.log_dir = os.path.join("logs_tensorflow", "ppo", run_name)
        self.writer = SummaryWriter(self.log_dir)

        if hasattr(agent, 'hidden_layers_actor'):
            _args['hidden_layers_actor'] = agent.hidden_layers_actor
        if hasattr(agent, 'hidden_layers_critic'):
            _args['hidden_layers_critic'] = agent.hidden_layers_critic

        # Store processed hyperparameters to add them later in learn()
        self.tb_hparams = {}
        for k, v in _args.items():
            if isinstance(v, (int, float, str, bool, torch.Tensor)):
                self.tb_hparams[k] = v
            else:
                self.tb_hparams[k] = str(v)

        if device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda")
        else:
            self.scaler = torch.amp.GradScaler("cpu")

        self.return_rms = RunningMeanStd(shape=(), device=device)

    def rollout_data(self, next_observation, next_observation_done):
        """
        Collect `num_rollout_steps` of experience from the vectorized environments
        and store transitions in the rollout buffer.

        Parameters
        ----------
        next_observation : torch.Tensor
            Initial observation tensor at the start of the rollout.
        next_observation_done : torch.Tensor
            Initial termination flag tensor at the start of the rollout.

        Returns
        -------
        tuple of torch.Tensor
            Tuple containing `(batch_observations, batch_actions, batch_log_probs, next_observation, next_observation_done)`.
        """
        for rollout_step in range(self.num_rollout_steps):
            # Get the action, probability and value of the next_observation
            with torch.inference_mode():
                action, log_prob = self.agent.sample_action_and_probability(next_observation)
                value = self.agent.get_value(next_observation)

            # Execute the action in the vectorized_environments to get the next observation, reward, etc.
            next_obs, reward, terminated, truncated, info = self.vectorized_environments.step(action.cpu().numpy())

            self.global_timestep += self.num_envs

            done = np.logical_or(terminated, truncated)

            # Save the observation, action, log_prob, reward, done and value into the rollout buffer
            self.ppo_buffer.store(next_observation, action, log_prob, reward, next_observation_done, value.reshape(-1,))

            # Get the next observation and check if it is terminated
            next_observation = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
            next_observation_done = torch.as_tensor(done, dtype=torch.float32, device=self.device)

            if "episode" in info.keys():
                num_finished = len(info["episode"]["r"])
                self.episodes_finished_count += num_finished
                ep_reward = info["episode"]["r"].mean()
                ep_length = info["episode"]["l"].mean()
                ep_mean_reward = ep_reward / ep_length
                print(
                    f"Episode {self.episodes_finished_count} | Global Step {self.global_timestep} --> "
                    f"Episodic Return (reward): {ep_reward} + Mean Return (reward): {ep_mean_reward}"
                )
                self.writer.add_scalar("charts/total_reward_episode", ep_reward, self.global_timestep)
                self.writer.add_scalar("charts/episode_length", ep_length, self.global_timestep)
                self.writer.add_scalar("charts/mean_reward_episode", ep_mean_reward, self.global_timestep)

        # Flatten the data from this batch for later use in update_policy
        batch_observations = self.ppo_buffer.observations.reshape((-1,) + self.vectorized_environments.single_observation_space.shape)
        batch_log_probs = self.ppo_buffer.log_probs.reshape(-1,)
        batch_actions = self.ppo_buffer.actions.reshape((-1,) + self.vectorized_environments.single_action_space.shape)
        return batch_observations, batch_actions, batch_log_probs, next_observation, next_observation_done

    def calculate_policy_gradient_loss(self, minibatch_advantages, ratio):
        """
        Compute the clipped PPO policy surrogate loss L^CLIP.

        Parameters
        ----------
        minibatch_advantages : torch.Tensor
            Normalized advantage estimates for the current minibatch.
        ratio : torch.Tensor
            Probability ratio pi_theta(a|s) / pi_theta_old(a|s) for the current minibatch.

        Returns
        -------
        torch.Tensor
            Scalar clipped policy gradient loss.
        """
        # L^PG(θ) = r_t(θ) * A_t
        unclipped_part = -minibatch_advantages * ratio

        # L^CLIP(θ) = clip(r_t(θ), 1-ε, 1+ε) * A_t
        clipped_part = -minibatch_advantages * torch.clamp(ratio, 1.0 - self.clip_threshold, 1.0 + self.clip_threshold)

        # L^CLIP(θ) = -min(L^PG(θ), L^CLIP(θ))
        # We negate the loss to perform Gradient Ascent when training the PPO algorithm,
        # since standard optimizers perform Gradient Descent (minimizing the loss).
        policy_gradient_loss = torch.max(unclipped_part, clipped_part).mean()

        return policy_gradient_loss

    def calculate_value_loss(self, newvalues, minibatch_returns, minibatch_values):
        """
        Compute the Critic Mean Squared Error (MSE) value loss.

        Parameters
        ----------
        newvalues : torch.Tensor
            Normalized value predictions from the Critic for the current minibatch.
        minibatch_returns : torch.Tensor
            Normalized target returns for the current minibatch.
        minibatch_values : torch.Tensor
            Previous value predictions for the current minibatch.

        Returns
        -------
        torch.Tensor
            Scalar value function loss.
        """
        newvalues = newvalues.reshape(-1,)
        value_loss = 0.5 * ((newvalues - minibatch_returns) ** 2).mean()

        return value_loss

    def calculate_explained_variance(self, y_true, y_pred):
        """
        Compute the explained variance metric 1 - Var(y_true - y_pred) / Var(y_true).

        Parameters
        ----------
        y_true : torch.Tensor
            Target GAE returns in the original cost scale.
        y_pred : torch.Tensor
            Denormalized Critic value predictions in the original cost scale.

        Returns
        -------
        float or torch.Tensor
            Explained variance ratio (`np.nan` if `Var(y_true) == 0`).
        """
        var_y_true = torch.var(y_true, correction=0)

        return np.nan if var_y_true == 0 else 1 - torch.var(y_true - y_pred, correction=0) / var_y_true

    def update_policy(self, batch_observations, batch_actions, batch_log_probs, next_observation, next_observation_done):
        """
        Perform `num_epochs` of minibatch PPO updates on the Actor and Critic networks,
        recomputing GAE advantages at the start of each epoch and applying KL early stopping.

        Parameters
        ----------
        batch_observations : torch.Tensor
            Flattened rollout observations tensor.
        batch_actions : torch.Tensor
            Flattened rollout actions tensor.
        batch_log_probs : torch.Tensor
            Flattened log-probabilities of the rollout actions under the old policy.
        next_observation : torch.Tensor
            Bootstrap observation immediately following the rollout.
        next_observation_done : torch.Tensor
            Termination flag for the bootstrap observation.

        Returns
        -------
        dict
            Dictionary of training loss and diagnostic metrics for TensorBoard logging.
        """
        for epoch in range(self.num_epochs):
            with torch.no_grad():
                # VFN: The network predicts normalized values, so we store them.
                new_values_norm_flat = self.agent.get_value(batch_observations).reshape(-1,)
                next_value_norm_flat = self.agent.get_value(next_observation).reshape(-1,)

                # VFN: Denormalize predictions by multiplying by standard deviation
                # and adding the mean to recover real cost scale and calculate GAE.
                new_values_raw_flat = (new_values_norm_flat * torch.sqrt(self.return_rms.var + 1e-8)) + self.return_rms.mean
                next_value_raw_flat = (next_value_norm_flat * torch.sqrt(self.return_rms.var + 1e-8)) + self.return_rms.mean

                new_values = new_values_raw_flat.reshape(self.num_rollout_steps, self.num_envs)
                next_value = next_value_raw_flat.reshape(1, -1)

                # Use denormalized (real) values in the GAE function
                advantages_gae, returns_gae = compiled_compute_gae(
                    rewards=self.ppo_buffer.rewards,
                    values=new_values,
                    dones=self.ppo_buffer.dones,
                    next_observation_done=next_observation_done,
                    next_value=next_value,
                    gamma=self.gamma,
                    gae_lambda=self.gae_lambda,
                    num_rollout_steps=self.num_rollout_steps
                )
                batch_advantages = advantages_gae.reshape(-1,)
                batch_returns = returns_gae.reshape(-1,)  # Real Returns
                batch_values = new_values.reshape(-1,)    # Real Values

            # VFN: At the beginning of each Epoch (only on the first to avoid inflating data),
            # update the tracker with the real returns just calculated.
            if epoch == 0:
                self.return_rms.update(batch_returns)

            # VFN: Now that mean and variance are updated, create
            # the "Normalized Target" (Mean 0, Std 1) used to train the Critic.
            batch_returns_norm = (batch_returns - self.return_rms.mean) / torch.sqrt(self.return_rms.var + 1e-8)

            # Normalize advantages to reduce variance in the update of the policy
            if self.normalize_advantages:
                batch_advantages = (batch_advantages - batch_advantages.mean()) / (batch_advantages.std() + 1e-8)

            batch_indices = torch.randperm(self.batch_size, device=self.device)

            for start in range(0, self.batch_size, self.minibatch_size):
                minibatch_indices = batch_indices[start : start + self.minibatch_size]
                # Obtain the observations, log_probs, actions, advantages, returns and values of the current minibatch
                minibatch_observations = batch_observations[minibatch_indices]
                minibatch_log_probs = batch_log_probs[minibatch_indices]
                minibatch_actions = batch_actions[minibatch_indices]
                minibatch_advantages = batch_advantages[minibatch_indices]

                # VFN: Extract the Normalized Target for this minibatch instead of the real one
                minibatch_returns_norm = batch_returns_norm[minibatch_indices]
                minibatch_values = batch_values[minibatch_indices]

                with autocast(device_type=self.device.type):
                    # Get the new log_probs of the minibatch actions, the entropy and values of the minibatch observations
                    _, new_log_probs = self.agent.sample_action_and_probability(minibatch_observations, minibatch_actions)
                    entropy = self.agent.get_entropy(minibatch_observations)

                    # VFN: The Critic outputs normalized values directly
                    newvalues = self.agent.get_value(minibatch_observations)

                    # Ratio between old and new policy
                    # π_θ(at | st) / π_θold (at | st)
                    log_ratio = new_log_probs - minibatch_log_probs
                    ratio = log_ratio.exp()

                    # Compute the clip loss
                    # L^CLIP(θ) = -E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]
                    policy_gradient_loss = self.calculate_policy_gradient_loss(minibatch_advantages, ratio)

                    # Compute the value loss
                    # L^VF(θ) = E[(V_θ(s_t) - R_t)^2]
                    # VFN: Pass normalized prediction and normalized target
                    value_loss = self.calculate_value_loss(newvalues, minibatch_returns_norm, minibatch_values)

                    # Compute entropy loss
                    entropy_loss = entropy.mean()

                    # Compute PPO loss
                    # In the original PPO paper: L^CLIP+VF+S(θ) = L^CLIP(θ) - c1 * L^VF(θ) + c2 * entropy_loss
                    # We minimize policy_gradient_loss and value_loss while maximizing entropy_loss.
                    ppo_loss = policy_gradient_loss + self.value_loss_coefficient * value_loss - self.entropy_loss_coefficient * entropy_loss

                # Perform the update/optimization of the policy
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(ppo_loss).backward()
                # Unscale the optimizer parameters before clipping gradients
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            # Compute KL-divergence
            with torch.inference_mode():
                old_approx_kl = (-log_ratio).mean()
                approx_kl = ((ratio - 1) - log_ratio).mean()

            # Check if KL early stop applies
            if self.target_kl_earlystop is not None:
                if approx_kl > self.target_kl_earlystop:
                    break

        # Calculate the explained variance using real returns and
        # denormalized predictions so that the metric retains its physical meaning.
        explained_variance = self.calculate_explained_variance(batch_returns, batch_values)

        # Record results for saving info
        update_results = {
            "ppo_loss": ppo_loss,
            "policy_loss": policy_gradient_loss,
            "value_loss": value_loss,
            "entropy_loss": entropy_loss,
            "learning_rate_actor": self.learning_rate_actor,
            "learning_rate_critic": self.learning_rate_critic,
            "old_approx_kl": old_approx_kl,
            "approx_kl": approx_kl,
            "explained_variance": explained_variance,
        }

        return update_results

    def learn(self, total_timesteeps):
        """
        Execute the main PPO training loop for a total number of environment timesteps.

        Parameters
        ----------
        total_timesteeps : int
            Total number of environment timesteps to train the agent.

        Returns
        -------
        None
            Trains the Actor-Critic agent and logs metrics to TensorBoard.
        """
        self.total_timesteeps = total_timesteeps

        # Add total_timesteeps to hparams and log to TensorBoard
        self.tb_hparams["total_timesteeps"] = total_timesteeps
        metrics_placeholders = {
            "charts/total_reward_episode": 0.0,
            "charts/mean_reward_episode": 0.0
        }
        exp, ssi, sei = hparams(self.tb_hparams, metrics_placeholders)

        # Write directly to disk avoiding forced writing of 0.0
        self.writer.file_writer.add_summary(exp)
        self.writer.file_writer.add_summary(ssi)
        self.writer.file_writer.add_summary(sei)

        self.num_updates = self.total_timesteeps // self.batch_size

        # Initialize the first observation and check if it is terminated
        next_observation, _ = self.vectorized_environments.reset(seed=self.seed)
        next_observation = torch.tensor(next_observation, dtype=torch.float32, device=self.device)
        next_observation_done = torch.zeros(self.num_envs, device=self.device)

        for update in range(self.num_updates):
            # Perform the rollout data step
            batch_observations, batch_actions, batch_log_probs, next_observation, next_observation_done = self.rollout_data(
                next_observation, next_observation_done
            )

            # Update the policy (perform training on the actor and critic neural networks)
            update_results = self.update_policy(
                batch_observations, batch_actions, batch_log_probs, next_observation, next_observation_done
            )

            # Save all info into TensorBoard
            for key, value in update_results.items():
                self.writer.add_scalar("metrics/" + key, value, self.global_timestep)
            if self.verbose:
                print(
                    f"Global Step {self.global_timestep} --> "
                    f"PPO Loss: {update_results['ppo_loss']:.4f} | "
                    f"Policy Loss: {update_results['policy_loss']:.4f} | "
                    f"Value Loss: {update_results['value_loss']:.4f} | "
                    f"Entropy: {update_results['entropy_loss']:.4f} | "
                    f"KL: {update_results['approx_kl']:.4f} | "
                    f"Explained Var: {update_results['explained_variance']:.3f}"
                )

        self.vectorized_environments.close()
        self.writer.close()

    def test(self, environment, num_episodes_testing=1, filename=None):
        """
        Evaluate the trained PPO agent deterministically and export the executed actions to CSV.

        Parameters
        ----------
        environment : gym.Env or gym.vector.VectorEnv
            Evaluation environment instance.
        num_episodes_testing : int, optional
            Number of episodes to run during evaluation (default: 1).
        filename : str or None, optional
            Custom CSV file path for saving the test actions (default: None, saves to `test_actions/`).

        Returns
        -------
        tuple of (np.ndarray, np.ndarray)
            Tuple containing `(total_episode_return, mean_step_return)` for the first test episode.
        """
        episode_returns = []
        mean_return = []
        actions = []

        for episode in range(num_episodes_testing):
            score = 0
            episode_length = 0

            # Initialize the first observation and check if it is terminated
            state, _ = environment.reset(seed=self.seed)
            state = torch.tensor(state, dtype=torch.float32, device=self.device)

            end_episode = False
            with torch.inference_mode():
                while not end_episode:
                    episode_length += 1
                    # Select an action for the current state
                    action = self.agent.predict_test(state)

                    # Execute the action in the environment
                    state_next, reward, terminal_state, truncated, info = environment.step(action.cpu().numpy())

                    # Store the real action sent to the environment (if transformed by wrapper) or the agent's action
                    if "env_action" in info:
                        actions.append(np.asarray(info["env_action"]).squeeze())
                    else:
                        actions.append(action.cpu().numpy().squeeze())

                    state_next = torch.tensor(state_next, dtype=torch.float32, device=self.device)
                    terminal_state = torch.tensor(terminal_state, dtype=torch.bool, device=self.device)

                    score += reward

                    # Detect end of episode
                    if terminal_state or truncated:
                        episode_returns.append(score)
                        mean_return.append(score / episode_length)
                        end_episode = True
                    else:
                        state = state_next

        if filename is None:
            os.makedirs("test_actions", exist_ok=True)
            filename = os.path.join("test_actions", f"test_actions_{os.path.basename(self.run_name)}.csv")

        if len(actions) > 0:
            sample_act = np.atleast_1d(actions[0])
            if len(sample_act) == 2:
                columns = ["battery", "genset"]
            elif len(sample_act) == 4:
                columns = ["battery", "genset_status", "genset_pwr", "grid"]
            elif len(sample_act) == 1:
                columns = ["action"]
            else:
                columns = [f"action_{i}" for i in range(len(sample_act))]
        else:
            columns = None

        pd.DataFrame(actions, columns=columns).to_csv(filename, index=False)

        return episode_returns[0], mean_return[0]

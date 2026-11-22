<h1 align="center"> Microgrid Management with Reinforcement Learning </h1>

<p style="text-align:center;">
  <img src="images/Microgrid_DQN_PPO_logo.png" alt="ABC Logo"
       style="max-height:70vh; width:auto; display:block; margin:0 auto;">
</p>


<h3 align="center"> Comparative study of Deep Q-Network (DQN) and Proximal Policy Optimization (PPO) versus Rule-Based Controller (RBC) in Microgrid Energy Management</h3>


## :book: Table of Contents

<details open="open">
  <summary>Table of Contents</summary>

0. [➤ Post-TFG Updates: Continuous PPO & Outperforming the RBC](#updates)
1. [➤ About The Project](#about-the-project)
2. [➤ Folder Structure](#folder-structure)
3. [➤ Test Environment](#test-environment)
4. [➤ Implementation of DQN and PPO](#dqn-ppo)
5. [➤ Microgrid](#microgrid)
6. [➤ Pymgrid](#pymgrid)
7. [➤ Results and Discussion (Original Discrete TFG)](#results-and-discussion)
8. [➤ Conclusion](#conclusion)
9. [➤ References](#references)

</details>

</br>


## :rocket: Post-TFG Updates: Continuous PPO & Outperforming the RBC <a id="updates"></a>

Following the defense of the original Final Degree Project (TFG)—which focused on `DiscreteMicrogridEnv` where RL agents converged to the same priority-list behavior as the Rule-Based Controller (RBC)—the project was extended to the **continuous action space (`ContinuousMicrogridEnv`)** on **Scenario 22**. Through environment profiling, physics-informed wrappers, and architectural/training improvements in PPO, the continuous RL agent now **significantly outperforms the industrial RBC baseline**.

---

### 1. Continuous Actor-Critic Architecture & Training Improvements

To handle continuous bounded actions in $[0, 1]^d$ and the non-stationary economic scale of microgrid returns, the PPO implementation ([`ppo/`](ppo)) was redesigned across 64 systematic ablation experiments (documented in [`Experiments.md`](Experiments.md)):

* **State-Dependent Beta Policy Distribution ($\text{Beta}(\alpha, \beta)$):**
  * Instead of an unbounded Gaussian distribution (which suffers from boundary clipping bias when actions are clamped to $[0, 1]$), the Actor parameterizes a state-dependent **Beta distribution** natively supported on $[0, 1]$.
  * Both concentration heads ($\alpha$ and $\beta$) are bounded to $[1.0, 31.0]$ via Sigmoid scaling ($\alpha, \beta = 30.0 \cdot \sigma(x) + 1.0$), preventing U-shaped bimodal singularities ($\alpha, \beta < 1$) while allowing sharp unimodal or J-shaped densities at the boundaries.
  * During deterministic test evaluation (`predict_test`), the agent selects the **mode** of the Beta distribution (`action_dist.mode`) rather than the mean, eliminating the inward mean-pulling bias of asymmetric Beta distributions near `0.0` and `1.0`.
* **Modernized Network Architecture (`LayerNorm` + `SiLU` + Input Skip Connections):**
  * Replaced standard `Tanh` activations and orthogonal hidden initialization with **Kaiming Normal initialization**, **`LayerNorm`**, and **`SiLU` (Swish)** activations to prevent activation saturation.
  * Added **normalized input skip connections** (`LayerNorm(x)` concatenated directly with the deep latent features before the output linear heads in both Actor and Critic), allowing the networks to preserve sharp linear decision thresholds on raw observations (such as grid tariffs, $\text{SoC}$, and net load) alongside non-linear temporal features.
* **PPO Training Pipeline Enhancements:**
  * **Value Function Normalization (VFN) with EMA:** Implemented `RunningMeanStd` using an Exponential Moving Average (`momentum = 0.05`) to normalize Critic target returns to zero mean and unit variance during gradient updates, while denormalizing Critic predictions back to the real monetary scale when computing Generalized Advantage Estimation (GAE).
  * **Per-Epoch GAE Recalculation (JIT-Compiled):** Recomputes GAE advantages at the beginning of each optimization epoch using the updated Critic values via a `@torch.jit.script` compiled kernel (`compiled_compute_gae`), preventing stale advantage estimates across epochs.
  * **Full-Batch Advantage Normalization & Pure MSE Value Loss:** Normalizes advantages across the entire rollout batch (`2,048` steps) rather than per minibatch to reduce gradient variance, removes PPO-style value loss clipping in favor of pure MSE, uses **`torch.compile(agent, mode="reduce-overhead")`** with FP16 mixed precision, and applies **KL-divergence early stopping** (`target_kl_earlystop = 0.05`).

---

### 2. Physics-Informed Environment Wrappers & Differential Reward Shaping

In `ContinuousMicrogridEnv`, the raw 4D action vector `[battery, genset_status, genset_power, grid]` forces the agent to guess the exact grid import/export power at every step; any mismatch against net demand triggers severe artificial `loss_of_load` (`10 €/kWh`) or `overgeneration` (`2 €/kWh`) penalties (`-70.67M €` in `Test 48`). Three specialized, scenario-agnostic Gymnasium wrappers were implemented in [`ppo/envs_utils.py`](ppo/envs_utils.py):

* **`SlackBusWrapper` (Action-Space Reduction & Physical Coherence):**
  * **Reduces the agent's action space from 4 to 2 active actions** $[a_{\text{batt}}, a_{\text{gen}}] \in [0, 1]^2$: eliminates the redundant grid action (which polluted PPO's joint `log_prob`) and unifies diesel generator status and power into a single continuous control variable (off for $a_{\text{gen}} < 0.50$, and linearly mapped to $[P_{\text{gen,min}}, P_{\text{gen,max}}]$ for $a_{\text{gen}} \in [0.50, 1.0]$).
  * **Analytical Grid Slack Bus:** The main utility grid automatically absorbs or supplies the exact residual power balance ($P_{\text{grid}} = P_{\text{net\_load}} - P_{\text{gen}} - P_{\text{batt}}$), completely eliminating unforced loss-of-load and overgeneration penalties.
  * **PyMgrid `BatteryModule.reset()` Bug Fix:** Fixes a bug in PyMgrid where `BatteryModule.reset()` did not restore `_current_charge` and `_soc` to `init_charge` / `init_soc` at the start of new episodes.
  * **Deterministic Solar Surplus Capture & Dynamic Pre-Solar Reserve Envelope:** When there is free solar surplus ($\text{net\_load} < 0$), the battery automatically absorbs 100% of it (since grid export pays `0.00 €/kWh`). When demand exceeds solar ($\text{net\_load} \ge 0$), the agent controls battery discharge while optionally keeping a 58% SoC physical reserve until upcoming PV generation enters the 4–5h forecast horizon ($\text{pv\_horizon} > 0.135 \cdot P_{\text{pv,max}}$, i.e., `15,081.81 kW` in Scenario 22), unlocking full discharge during high-tariff, high-$\text{CO}_2$ morning peak periods.
* **`StretchedBoundaryActionWrapper`:**
  * Linearly maps the interval $[\varepsilon, 1 - \varepsilon]$ ($\varepsilon = 0.05$) of the Beta distribution to $[0.0, 1.0]$, allowing the Actor to output exact `0.0` (100% battery hold during off-peak periods) and exact `1.0` (maximum discharge during peak periods) without suffering from the asymptotic tail of Sigmoid/Beta outputs.
* **`SafeScaleReward` (Baseline Subtraction & Scenario-Calibrated Opportunity Cost):**
  * Removes the unavoidable *"Grid-Only"* baseline cost $C_{\text{grid-only}}(t)$ from each step reward and charges a dynamically calibrated opportunity cost ($\lambda = 0.08582\text{ €/kWh}_{\text{int}}$ in Scenario 22, derived automatically from the scenario's off-peak grid import tariffs, $\text{CO}_2$ intensity, battery efficiency, and cycle wear cost) per internal kWh discharged from the battery, then scales by `10,000`:
    $$r_{\text{shaped}}(t) = \frac{r_{\text{env}}(t) + C_{\text{grid-only}}(t) - \lambda \cdot \Delta E_{\text{dis,int}}(t)}{10\,000}$$
  * This eliminates exogenous demand variance for the Critic and gives the agent a clear immediate signal: discharging during cheap off-peak periods yields a strictly negative reward (`< 0`), whereas discharging during expensive peak periods yields a strictly positive reward (`> 0`).

---

### 3. Comparative Results: Continuous PPO vs. RBC (Scenario 22)

The table below summarizes the progression across key milestones in [`Experiments.md`](Experiments.md) over the full 1-year evaluation episode (`8,759` hourly steps) in Scenario 22:

| Model / Milestone | Total Annual Cost (€) | Mean Hourly Cost (€/h) | Cost Savings vs. RBC (€/year) |
| :--- | :---: | :---: | :---: |
| **`Test 48` (Raw 4-Action Continuous PPO)** | `70,673,246.05 €` | `8,068.64 €/h` | `-26,530,425.04 €` |
| **`Test 53` (Initial 4-Action `SlackBusWrapper`)** | `45,267,613.12 €` | `5,168.13 €/h` | `-1,124,792.11 €` |
| **`Test 55` (2-Action `SlackBusWrapper` — Grid-Only)** | `44,937,047.28 €` | `5,130.39 €/h` | `-794,226.27 €` |
| **`Test 57` (`BatteryModule.reset()` Fix + Mode Inference)** | `44,203,866.24 €` | `5,046.68 €/h` | `-61,045.23 €` |
| **Rule-Based Controller (RBC Baseline)** | **`44,142,821.01 €`** | **`5,039.71 €/h`** | **`0.00 €` (Baseline)** |
| **`Test 59` (Solar Surplus Capture + TOU Arbitrage)** | `44,101,514.07 €` | `5,034.99 €/h` | **`+41,306.94 €`** |
| **`Test 60` (+ Control Variate `subtract_baseline`)** | `44,051,334.62 €` | `5,029.27 €/h` | **`+91,486.39 €`** |
| **`Test 61` (+ `StretchedBoundaryActionWrapper`)** | `44,047,522.83 €` | `5,028.83 €/h` | **`+95,298.18 €`** |
| **`Test 62` (+ Pre-Solar Reserve & Opportunity Cost)** | `44,000,013.75 €` | `5,023.41 €/h` | **`+142,807.26 €`** |
| **`Test 63` (+ Dynamic Calibration — Best Model)** | **`43,996,907.19 €`** | **`5,023.05 €/h`** | **`+145,913.82 €`** |
| **`Test 64` (Ablation: Without Pre-Solar Reserve)** | `44,050,405.34 €` | `5,029.16 €/h` | **`+92,415.67 €`** |

> **Key Takeaway:** Unlike the myopic RBC—which immediately discharges the battery as soon as solar generation is no longer enough to cover demand—the continuous PPO agent (`Test 63`) learns to hold its stored energy during cheap off-peak afternoon hours and wait to discharge during high-tariff evening and high-$\text{CO}_2$ morning peak hours, breaking below the `44.00M €` annual cost barrier and reducing annual operational costs by **`145,913.82 €`** compared to the RBC (`95.62%` of the global 8,759-hour Perfect-Foresight Linear Programming Oracle).

---

### 4. Performance Profiling & Simulator Optimization

To make 1,000,000-timestep continuous PPO training runs fast enough for rapid experimentation (~25 minutes per 1M steps), we profiled and optimized `pymgrid`'s core execution loop over 10,000 continuous steps, reducing simulator overhead by **80.2%**: 

### Benchmark Setup

We used Python's built-in `cProfile` to trace the execution time. To ensure we are only measuring the computational overhead of the environment's core logic, all internal loggers were disabled before running the simulation. 

Here is the profiling script used to generate the benchmarks:

```python
import time
import numpy as np
import warnings
import pandas as pd
import cProfile
import pstats

# Note: Ensure pymgrid is imported correctly in your actual script
# from pymgrid.envs import ContinuousMicrogridEnv 

env = ContinuousMicrogridEnv.from_scenario(microgrid_number=22)
number_of_observations = env.observation_space
number_of_actions = env.action_space

# Optimization: disable the logs of all modules in the microgrid and the microgrid itself 
for module_list in env.modules.iterlist():
    module_list._logger.log = lambda *args, **kwargs: None
env._balance_logger.log = lambda *args, **kwargs: None
env._microgrid_logger.log = lambda *args, **kwargs: None

profiler = cProfile.Profile()
profiler.enable()

obs, info = env.reset()

for _ in range(10000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()

profiler.disable()

stats = pstats.Stats(profiler)
stats.sort_stats("cumtime")
stats.print_stats(40)
```

| Optimization Phase | Technical Change Description | Profiler Time | Improvement vs. Original |
| :--- | :--- | :--- | :--- |
| **0. Original Execution** | Out-of-the-box code with pandas, dynamic collection, and uncontrolled recursion. | 19.603 s | Baseline (0%) |
| **1. Pandas Bypass** | Rewrite `_get_obs` to avoid creating `pd.Series` and `MultiIndex`. Replace `is_list_like` with `hasattr`. And disable logs.| 9.248 s | -52.8% |
| **2. Dictionary Caching** | Injection of `_cached_dict` in `__init__` to avoid dynamically grouping modules in the `step` and `state_dict` methods. | 8.418 s | -57.1% |
| **3. List Caching** | Use of Python C-native generators and cached lists for the `compute_net_load` mathematical function. | 7.448 s | -62.0% |
| **4. Global Dynamic Purge** | Absolute removal of `iterdict` and `iterlist` calls throughout the library (normalization, horizons, logs, etc.). | 7.229 s | -63.1% |
| **5. Recursion Blocking** | Refactoring of `state_dict` and `state` in `base_module.py` to avoid reading physical sensors 3 times per step. | 7.174 s | -63.4% |
| **6. Closure Suppression** | Removal of the nested function (closure) `as_run_output_f` that was instantiated in memory 10,000 times in `microgrid.py`. | 6.993 s | -64.3% |
| **7. Direct State Access** | Bypass wrappers (`self.state`, `to_normalized`) in `base_module.py`'s `step` method, calling `_state_dict` directly to prevent redundant dictionary/array creation. | 6.961 s | -64.5% |
| **8. Analytical Slicing** | Replace Gymnasium's recursive `unflatten` with `_precompute_action_slices_analytically` to map and slice 1D NumPy arrays dynamically in O(1). | 6.050 s | -69.1% |
| **9. Scalar Math Validation** | Replace NumPy's heavy array-based `np.isclose` with Python's C-native `math.isclose` for energy balance checks in the main execution loop. | 5.553 s | -71.7% |
| **10. Silent RL Mode** | Implementation of an architectural `activate_logs` flag to systematically bypass all text formatting and dictionary updates during step execution. | 4.870 s | -75.1% |
| **11. Observation Bypass** | Injection of `compute_obs=False` parameter across module hierarchy to skip redundant normalization and array packing during the execution step. | 4.362 s | -77.7% |
| **12. Direct Array Extraction** | Bypass `Microgrid.state_dict()` via `get_normalized_obs_array()` to extract state matrices directly into memory without intermediate nested dictionaries. | 4.255 s | -78.3% |
| **13. Space Architecture Bypass** | Move clip bound validation to `__init__` (Fail-Fast) and `_construct_space`. Pre-cache normalized and unnormalized module action lower/upper bound and normalization/denormalization ratios in `__init__`. | 3.881 s | -80.2% |

## :memo: About The Project <a id="about-the-project"></a>

This work corresponds to the **Final Degree Project (TFG)** in **Computer Engineering**. What is presented in this README is a summary of the thesis submitted for the project defense.

This project investigates the **optimization of a microgrid** using Reinforcement Learning (RL), focusing on **Deep Q-Network (DQN)** and **Proximal Policy Optimization (PPO)**, and comparing them against a **Rule-Based Controller (RBC)** baseline. It combines theoretical study of the trial-and-error RL paradigm with practical implementation in PyTorch, simulation using **Pymgrid** (built on Gymnasium), and automated hyperparameter search with **Ray Tune / Optuna**. The workflow covers learning the paradigm, mastering the key libraries, implementing and optimizing agents (including GPU support and further optimizations such as vectorization wherever possible in both algorithms), and validating them in discrete scenarios.

Experiments show both agents learn sensible policies, yet they do **not consistently outperform** a well-designed RBC on operational cost in the tested scenarios. Recommended next steps include expanding hyperparameter searches, trying alternative algorithms or continuous-action formulations, and revising reward design to boost RL performance.

</br>

## :file_folder: Folder Structure <a id="folder-structure"></a>

    TFG_RL_MicroGrid
    ├── TFG_RL_MicroGrid.ipynb
    ├── utils.py
    ├── Experiments.md
    ├── Microgrid_RL.yml
    ├── LICENSE
    ├── README.md
    │   
    ├── dqn
    │   ├── __init__.py
    │   ├── replay_memory.py
    │   └── dqn.py
    │   
    ├── ppo
    │   ├── __init__.py
    │   ├── envs_utils.py
    │   ├── ppo_agents.py
    │   ├── ppo_buffer.py
    │   └── ppo.py
    │
    ├── logs_tensorflow
    │   ├── dqn
    │   │   ├── escenario_0
    │   │   │   └── ...
    │   │   └── escenario_22
    │   │       └── ...
    │   └── ppo
    │       ├── escenario_0
    │       │   └── ...
    │       └── escenario_22
    │           └── ...
    │
    ├── rbc_results
    │   ├── microgrid_scenario_0.csv
    │   ├── ...
    │   └── microgrid_scenario_24.csv
    │
    ├── test_actions
    │   └── ...
    │
    ├── train_logs
    │   └── ...
    │
    └── images
        └── ...

</br>

## :computer: Test Environment <a id="test-environment"></a>

The project and algorithms were developed in a controlled environment with the following hardware and software configuration:

* Processor (CPU): Intel Core i9-12900K up to 5.2 GHz Max Turbo (16 cores, 24 threads)
* Memory (RAM): 32 GB DDR5 at 5600 MHz
* Graphics Card (GPU): NVIDIA GeForce RTX 3080 Ti with 12 GB VRAM
* Operating System: Ubuntu 24.04 (64-bit)
* Python Version: 3.12
* Key Libraries and Dependencies:

  * torch 2.7.0+cu128
  * tensorboard 2.17.1
  * pymgrid 1.2.2
  * gymnasium 1.1.1
  * ray 2.45.0
  * optuna 4.3.0
  * numpy 1.26.4
  * matplotlib 3.9.2
  * pandas 2.2.3

</br>

## :brain: Implementation of DQN and PPO <a id="dqn-ppo"></a>

The reinforcement learning algorithms **Deep Q-Network (DQN)** and **Proximal Policy Optimization (PPO)** were implemented and adapted to the Pymgrid environments.  
To improve training efficiency and scalability, several optimizations were applied:

- **GPU Acceleration**: Both algorithms were executed on NVIDIA GPUs to significantly reduce training time compared to CPU execution.  
- **Mixed Precision Training**: By using FP16 precision (mixed precision), memory consumption was reduced and throughput was improved while maintaining stable convergence.  
- **Vectorization**: Environments were vectorized to enable parallel rollouts, allowing the agents to collect more experience per unit of time and improve sample efficiency.  

These optimizations allowed faster experimentation and better use of computational resources, making large-scale hyperparameter searches feasible within limited time and hardware budgets.

</br>

## :zap: Microgrid <a id="microgrid"></a>

A microgrid is a small-scale, localized energy system designed to provide reliable power to a specific area, such as a university campus or an industrial complex. Its primary goal is to enhance efficiency, reliability, and reduce operational costs.

A key feature of a microgrid is its ability to operate in two modes:

* **Grid-Connected Mode:** It functions while connected to the main electrical grid, allowing it to import or export power as needed.

* **Island Mode:** It can operate independently and disconnected from the main grid, which is crucial for maintaining power during outages.

A microgrid consists of distributed generation sources (like renewable energy and/or generators), energy storage systems (such as batteries), the energy demand it needs to meet, and a control system that manages energy flow. The complexity of managing these components makes it a challenging optimization problem. It also includes the main utility grid (the general electrical network), with the capability to connect to or disconnect from it when required and working in the two modes established.

</br>

## :test_tube: Pymgrid <a id="pymgrid"></a>

**Pymgrid** is the main library used in this project to simulate the behavior of microgrids.  
It is an open-source simulator developed in Python, specifically designed for research in **Artificial Intelligence** applied to microgrid management.  

One of its key features is that it inherits from **Gymnasium (OpenAI)**, meaning it provides standardized environments that are directly compatible with **Reinforcement Learning (RL)** algorithms.  

---

### Microgrid Modules

Pymgrid allows modeling a microgrid by combining different modules, each representing a component of the system:

- **RenewableModule** → Simulates uncontrollable renewable energy sources, such as photovoltaic production.  
- **BatteryModule** → Simulates batteries, a controllable module that can store (charge) or supply (discharge) energy.  
- **GensetModule** → Represents a diesel generator, a controllable energy source with associated production costs.  
- **GridModule** → Models the connection to the main power grid, allowing energy imports and exports at specific costs.  
- **LoadModule** → Simulates the energy demand that the microgrid must satisfy at each time step.  

---

### Environments for RL Agents

Pymgrid provides two types of environments to interact with RL agents, depending on the action space:

- **DiscreteMicrogridEnv**  
  - The action space is **discrete**.  
  - Actions are represented as **priority lists** that define the order in which controllable modules (battery, grid, generator) are used to meet demand.  

- **ContinuousMicrogridEnv**  
  - The action space is **continuous**.  
  - Actions represent **percentages of charging or discharging** for each controllable module.  

---

### Reward Function

Reward calculation, a crucial element in RL, is based on the **economic costs of management**.  
At each time step, the reward is the **negative sum** of all incurred costs:

- Energy import costs
- CO₂ penalty costs  
- Costs of unmet demand  
- Costs of overgeneration
- Cost of supply failure

➡️ The goal of the RL agent is to **maximize the reward**, which is equivalent to **minimizing the total operational cost** of the microgrid.

---

Out of the **25 possible scenarios** provided by **Pymgrid**, in this work we focus exclusively on scenarios **0** and **22** for training and analysis of the RL agents.  

| ID | Avg Load  | Avg PV   | Max Battery | Min Battery | Max Genset | Min Genset | Max Grid Import | Max Grid Export |
|----|-----------|----------|-------------|-------------|------------|------------|-----------------|-----------------|
| 0  | 483.87    | 160.37   | 1452.00     | 290.40      | -          | -          | 1920.00         | 1920.00         |
| 22 | 58584.64  | 18478.25 | 292924.00   | 58584.80    | 80372.70   | 4465.15    | 160744.00       | 160744.00       |

</br>

## :mag_right: Results and Discussion <a id="results-and-discussion"></a>

### Experimental setup
The experiments were run using the **discrete** Pymgrid environments to prioritize reproducibility and control compute cost. Each experiment followed the same pipeline: (1) scenario definition, (2) automated hyperparameter search (Ray Tune + Optuna with ASHA), and (3) evaluation of the best learned policy versus a rule-based controller (RBC). Training budgets and search spaces are described in the project report.

### Key results

#### Comparative results: DQN vs RBC

| Scenario   | Rule Based Control (RBC)     | DQN                            | Improvement (%) | Cost Benefit (€) |
|------------|------------------------------|--------------------------------|-----------------|------------------|
| **0**      | Total cost: 956,059.6622     | Total cost: 956,130.4997       | -0.007413 %     | -70.88 €         |
|            | Mean cost: 109.15            | Mean cost: 109.1597            |                 |                  |
| **22**     | Total cost: 44,142,821.0118  | Total cost: 44,142,821.0118    | ≈ 0 %           | ≈ 0 €            |
|            | Mean cost: 5,039.71          | Mean cost: 5,039.7101          |                 |                  |


#### Comparative results: PPO vs RBC


| Scenario   | Rule Based Control (RBC)     | PPO                            | Improvement (%) | Cost Benefit (€) |
|------------|------------------------------|--------------------------------|-----------------|------------------|
| **0**      | Total cost: 956,059.6622     | Total cost: 956,130.4997       | ≈ 0 %           | -0.34 €          |
|            | Mean cost: 109.15            | Mean cost: 109.15              |                 |                  |
| **22**     | Total cost: 44,142,821.0118  | Total cost: 44,142,821.0118    |   0 %           |  0 €             |
|            | Mean cost: 5,039.71          | Mean cost: 5,039.71            |                 |                  |


### Discussion / interpretation
1. **Learned policies mirror RBC behavior.** In multiple experiments the most frequently selected actions by RL agents matched the RBC’s priority list. That explains the parity in economic performance: the rule-based logic is already close to a locally optimal policy for the tested scenarios. This can be verified by comparing the energy flow graphs in the memory of the RBC algorithm with those of the DQN and PPO algorithms.

2. **Action space and problem formulation limit improvement.** When the discrete action set and reward design strongly reflect the RBC logic, agents tend to learn equivalent strategies rather than superior alternatives.

3. **Temporal dependencies may be underexploited.** Microgrids exhibit strong temporal dynamics. Using feed-forward approximators can miss useful temporal patterns — recurrent architectures (LSTM/GRU) or sequence-aware input representations may capture more long-term structure.

4. **Search depth and compute budget.** The explored hyperparameter ranges and training budgets were limited by available compute. Wider or longer searches might uncover configurations that outperform RBC.

### Limitations & recommended next steps
**Limitations**
- Experiments limited to discrete environments and a small set of scenarios.  
- Compute constraints limited the depth of hyperparameter search and training length.

**Recommendations**
1. **Try sequence models (LSTM/GRU):** in the policy/Q network to capture temporal dependencies.

2. **Expand hyperparameter search and increase training timesteps** 

3. **Experiment with hybrid approaches:** Experiment with **hybrid approaches**. The selected algorithms (DQN/PPO) may not be the most suitable for this specific problem. The original **Pymgrid paper** suggests that to achieve superior performance over the Rule-Based Control (RBC) method, a hybrid algorithm combining **Q-Learning with Decision Trees** was used. Exploring a similar combination (e.g., **DQN or PPO with a Decision Tree**) could be highly beneficial, as it would leverage the feature-learning capabilities of DRL with the explicit decision-making structure of a tree-based model.

</br>

## :bulb: Conclusion <a id="conclusion"></a>
For the tested scenarios and settings, **DQN and PPO did not produce economically significant improvements over the rule-based controller**: learned policies converged to behaviors similar to the RBC and produced comparable costs. To obtain practical improvements, future work should explore temporal architectures, broader hyperparameter searches, and combination of diferent arquitectures (hybrid approache) to improve performance.

</br>

## :link: References <a id="references"></a>

Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller,M.(2013).Playing atari with deep reinforcement learning. https://doi.org/10.48550/arXiv.1312.5602

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., 60 Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. Nature, 518(7540), 529–533. https://doi.org/10.1038/nature14236

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv. https://doi.org/10.48550/arXiv.1707.06347

“The 37 Implementation Details of Proximal Policy Optimization,” ICLR Blog Track (implementation checklist), Mar. 2022. [Online]. Available: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/

Henri, G., Levent, T., Halev, A., Alami, R., & Cordier, P. (2020).pymgrid: An Open-Source Python Microgrid Simulator for Applied Artificial Intelligence Research. https://arxiv.org/abs/2011.08004
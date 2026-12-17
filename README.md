<h1 align="center"> Microgrid Management with Reinforcement Learning </h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.7"></a>
  <a href="https://gymnasium.farama.org/"><img src="https://img.shields.io/badge/Gymnasium-1.1-0081A5" alt="Gymnasium 1.1"></a>
  <a href="https://github.com/Total-RD/pymgrid"><img src="https://img.shields.io/badge/PyMgrid-1.2.2-10B981" alt="PyMgrid 1.2.2"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

<p style="text-align:center;">
  <img src="images/Microgrid_DQN_PPO_logo.png" alt="Microgrid Management with Reinforcement Learning Logo"
       style="max-height:70vh; width:auto; display:block; margin:0 auto;">
</p>

<h3 align="center"> Comparative study of Deep Q-Network (DQN) and Proximal Policy Optimization (PPO) versus Rule-Based Controller (RBC) in Microgrid Energy Management</h3>


## :book: Table of Contents

<details open="open">
  <summary>Table of Contents</summary>

1. [➤ Overview & Highlights](#overview)
2. [➤ Key Results (Scenario 22)](#key-results)
3. [➤ Domain Background: Microgrid & PyMgrid](#microgrid-pymgrid)
4. [➤ Architecture & Methodology](#architecture)
5. [➤ PyMgrid Simulator Profiling & Optimization](#simulator-optimization)
6. [➤ Quickstart & Folder Structure](#quickstart)
7. [➤ Test Environment](#test-environment)
8. [➤ Original Discrete TFG Study (Scenarios 0 & 22)](#discrete-tfg-study)
9. [➤ Limitations & Future Work](#future-work)
10. [➤ Conclusion](#conclusion)
11. [➤ Citation & References](#citation)

</details>

</br>

---

## :memo: Overview <a id="overview"></a>

This repository presents a custom **Deep Reinforcement Learning (DRL)** framework in PyTorch for optimal **Microgrid Energy Management** using [PyMgrid](https://github.com/Total-RD/pymgrid).

Originally developed as a **Computer Engineering Final Degree Project (TFG)** comparing custom **DQN** and **PPO** implementations against PyMgrid's industrial **Rule-Based Controller (RBC)** on discrete priority list environments, the project was subsequently extended to **continuous control (`ContinuousMicrogridEnv`)**. By combining a **state dependent $\text{Beta}(\alpha, \beta)$ policy**, **physics based Gymnasium wrappers**, **differential reward shaping**, and **13 core simulator optimizations**, the continuous PPO agent decisively **outperforms the industrial RBC baseline** on Scenario 22.

### Highlights at a Glance

| Metric | Result | Context |
| :--- | :--- | :--- |
| **Annual Cost Savings vs. RBC** | **`+145,913.82 €/year`** | `43.997M €` (`Test 63`) vs. `44.143M €` (RBC) on Scenario 22 (`8,759` hourly steps) |
| **Proximity to Global Optimum** | **`95.62%` of LP Oracle** | Evaluated against the global 8,759-hour Perfect Foresight Linear Programming Oracle |
| **Simulator Throughput Gain** | **`5.05×` faster (`-80.2%`)** | `19.603 s → 3.881 s` per 10,000 continuous steps across 13 `cProfile` phases |
| **Systematic Ablations** | **`64` documented runs** | Full hyperparameter and architecture progression logged in [`Experiments.md`](Experiments.md) |
| **RL Codebase** | **Pure PyTorch (No SB3)** | Modular DQN & Discrete/Continuous PPO with FP16 AMP, `torch.compile`, and JIT GAE |

---

## :chart_with_upwards_trend: Key Results (Scenario 22) <a id="key-results"></a>

### Learned Time-of-Use & CO₂ Arbitrage: Continuous Beta-PPO vs. RBC

Unlike the myopic RBC, which discharges stored battery energy as soon as solar generation falls short of demand, **Continuous Beta-PPO (`Test 63`)** holds its battery state of charge flat through cheap off-peak afternoon tariffs (`0.08 €/kWh`), preserves a pre-solar overnight reserve, and strategically discharges during expensive evening and high CO₂ morning peak hours:

<p align="center">
  <img src="images/continuous_ppo_vs_rbc_arbitrage.png" alt="Continuous Beta-PPO vs RBC 48-hour Time-of-Use and CO2 battery arbitrage on Scenario 22" width="100%">
</p>

### Hourly Energy Supply Mix by Source

Across the same 48-hour equal SoC window, both controllers meet the exact same **`2,534 MWh` demand** using identical total energy per source (`1,099 MWh` direct solar PV, `341 MWh` battery discharge, `1,094 MWh` grid import, `0 MWh` diesel genset, and `415 MWh` solar surplus stored in the battery). The difference lies entirely in **dispatch timing**: **Beta-PPO (`Test 63`)** shifts battery discharge blocks out of the cheap `14:00–16:00` afternoon valley into the expensive `05:00–08:00` morning peaks:

<p align="center">
  <img src="images/continuous_ppo_vs_rbc_energy_mix.png" alt="Hourly energy supply mix by source comparing Continuous Beta-PPO and RBC on Scenario 22" width="100%">
</p>

### Hourly Management Cost Breakdown by Module

Decomposing the exact hourly cost across the same 48-hour equal SoC window reveals how **Beta-PPO (`Test 63`)** achieves **`+3,440 €` in savings** (`146,782 €` vs. `150,222 €` for RBC) with **identical battery wear (`15,060 €`)** and **zero diesel usage (`0 €`)**: shaving the RBC's `05:00–08:00` morning spikes cuts both **grid electricity tariff costs (`+1,825 €`)** and **CO₂ emissions penalties (`+1,615 €`)**:

<p align="center">
  <img src="images/continuous_ppo_vs_rbc_hourly_cost.png" alt="Hourly management cost breakdown by module comparing Continuous Beta-PPO and RBC on Scenario 22" width="100%">
</p>

### Engineering Progression Across Continuous PPO Milestones

Moving from a raw 4-action continuous formulation (`-26.53M €/year` due to unforced grid imbalance penalties) to physics based 2D control and differential rewards calibrated per scenario yielded steady, verifiable gains across 64 ablation runs:

<p align="center">
  <img src="images/continuous_ppo_ablation.png" alt="Continuous Beta-PPO engineering progression versus RBC baseline on Scenario 22" width="100%">
</p>

### Summary Comparison (Full Year Evaluation, 8,759 Hourly Steps)

| Controller | Action Space | Annual Cost (€) | Mean Hourly Cost (€/h) | Savings vs. RBC (€/year) |
| :--- | :---: | :---: | :---: | :---: |
| **Rule-Based Controller (RBC)** | Heuristic Priority List | `44,142,821.01 €` | `5,039.71 €/h` | `0.00 €` (Baseline) |
| **Discrete DQN** (Original TFG) | Discrete (12 priority lists) | `44,142,821.01 €` | `5,039.71 €/h` | `≈ 0.00 €` |
| **Discrete PPO** (Original TFG) | Discrete (12 priority lists) | `44,142,821.01 €` | `5,039.71 €/h` | `0.00 €` |
| **Continuous Beta-PPO (`Test 64`, No Reserve)** | Continuous 2D (`Beta`) | `44,050,405.34 €` | `5,029.16 €/h` | **`+92,415.67 €`** |
| **Continuous Beta-PPO (`Test 63`, Best Model)** | **Continuous 2D (`Beta`)** | **`43,996,907.19 €`** | **`5,023.05 €/h`** | **`+145,913.82 €`** |

<details>
<summary><strong>View full milestone progression table (Tests 48–64 from <code>Experiments.md</code>)</strong></summary>

<br>

| Model / Milestone | Total Annual Cost (€) | Mean Hourly Cost (€/h) | Cost Savings vs. RBC (€/year) |
| :--- | :---: | :---: | :---: |
| **`Test 48`** — Raw 4-Action Continuous PPO | `70,673,246.05 €` | `8,068.64 €/h` | `-26,530,425.04 €` |
| **`Test 53`** — Initial 4-Action `SlackBusWrapper` | `45,267,613.12 €` | `5,168.13 €/h` | `-1,124,792.11 €` |
| **`Test 55`** — 2-Action `SlackBusWrapper` (Grid Only) | `44,937,047.28 €` | `5,130.39 €/h` | `-794,226.27 €` |
| **`Test 57`** — `BatteryModule.reset()` Fix + Mode Inference | `44,203,866.24 €` | `5,046.68 €/h` | `-61,045.23 €` |
| **Rule-Based Controller (RBC Baseline)** | **`44,142,821.01 €`** | **`5,039.71 €/h`** | **`0.00 €` (Baseline)** |
| **`Test 59`** — Solar Surplus Capture + TOU Arbitrage | `44,101,514.07 €` | `5,034.99 €/h` | **`+41,306.94 €`** |
| **`Test 60`** — + Control Variate `subtract_baseline` | `44,051,334.62 €` | `5,029.27 €/h` | **`+91,486.39 €`** |
| **`Test 61`** — + `StretchedBoundaryActionWrapper` ($\varepsilon = 0.05$) | `44,047,522.83 €` | `5,028.83 €/h` | **`+95,298.18 €`** |
| **`Test 62`** — + Pre-Solar Reserve & Opportunity Cost | `44,000,013.75 €` | `5,023.41 €/h` | **`+142,807.26 €`** |
| **`Test 63`** — + Dynamic Scenario Calibration (**Best Model**) | **`43,996,907.19 €`** | **`5,023.05 €/h`** | **`+145,913.82 €`** |
| **`Test 64`** — Ablation: Without 58% Pre-Solar Reserve | `44,050,405.34 €` | `5,029.16 €/h` | **`+92,415.67 €`** |

</details>

---

## :zap: Domain Background: Microgrid & PyMgrid <a id="microgrid-pymgrid"></a>

A **microgrid** is a small-scale, localized energy system combining distributed renewable generation, energy storage, dispatchable generators, and loads, capable of operating in **grid-connected** or **island** mode. This project simulates microgrids using **PyMgrid**, an open-source Python simulator inheriting from **Gymnasium** designed for AI energy management research.

<details>
<summary><strong>Read full Microgrid &amp; PyMgrid overview (modes, modules, RL environments &amp; reward function)</strong></summary>

<br>

### :zap: Microgrid

A microgrid is a small-scale, localized energy system designed to provide reliable power to a specific area, such as a university campus or an industrial complex. Its primary goal is to enhance efficiency, reliability, and reduce operational costs.

A key feature of a microgrid is its ability to operate in two modes:

* **Grid-Connected Mode:** It functions while connected to the main electrical grid, allowing it to import or export power as needed.
* **Island Mode:** It can operate independently and disconnected from the main grid, which is crucial for maintaining power during outages.

A microgrid consists of distributed generation sources (like renewable energy and/or generators), energy storage systems (such as batteries), the energy demand it needs to meet, and a control system that manages energy flow. The complexity of managing these components makes it a challenging optimization problem. It also includes the main utility grid (the general electrical network), with the capability to connect to or disconnect from it when required and working in the two modes established.

---

### :test_tube: Pymgrid

**Pymgrid** is the main library used in this project to simulate the behavior of microgrids.
It is an open-source simulator developed in Python, specifically designed for research in **Artificial Intelligence** applied to microgrid management.

One of its key features is that it inherits from **Gymnasium (OpenAI)**, meaning it provides standardized environments that are directly compatible with **Reinforcement Learning (RL)** algorithms.

#### Microgrid Modules

Pymgrid allows modeling a microgrid by combining different modules, each representing a component of the system:

* **RenewableModule** → Simulates uncontrollable renewable energy sources, such as photovoltaic production.
* **BatteryModule** → Simulates batteries, a controllable module that can store (charge) or supply (discharge) energy.
* **GensetModule** → Represents a diesel generator, a controllable energy source with associated production costs.
* **GridModule** → Models the connection to the main power grid, allowing energy imports and exports at specific costs.
* **LoadModule** → Simulates the energy demand that the microgrid must satisfy at each time step.

#### Environments for RL Agents

Pymgrid provides two types of environments to interact with RL agents, depending on the action space:

* **DiscreteMicrogridEnv**
  * The action space is **discrete**.
  * Actions are represented as **priority lists** that define the order in which controllable modules (battery, grid, generator) are used to meet demand.
* **ContinuousMicrogridEnv**
  * The action space is **continuous**.
  * Actions represent **percentages of charging or discharging** for each controllable module.

#### Reward Function

Reward calculation, a crucial element in RL, is based on the **economic costs of management**.
At each time step, the reward is the **negative sum** of all incurred costs:

* Energy import costs
* CO₂ penalty costs
* Costs of unmet demand
* Costs of overgeneration
* Cost of supply failure

➡️ The goal of the RL agent is to **maximize the reward**, which is equivalent to **minimizing the total operational cost** of the microgrid.

</details>

---

## :brain: Architecture & Methodology <a id="architecture"></a>

```mermaid
flowchart LR
    S["Microgrid State<br/>(SoC, Net Load, 5h Forecast,<br/>Grid Tariff & CO2)"]
    A["Continuous Beta-PPO<br/>LayerNorm + SiLU + Skip Connections<br/>Beta(alpha, beta) in [1, 31]"]
    B["StretchedBoundaryActionWrapper<br/>Maps [0.05, 0.95] to [0.0, 1.0]"]
    C["SlackBusWrapper (4D to 2D)<br/>Battery + Genset Control,<br/>Solar Capture & Analytical Grid Slack"]
    E["ContinuousMicrogridEnv<br/>PyMgrid Scenario 22"]
    R["SafeScaleReward<br/>Grid-Only Control Variate<br/>+ Opportunity Cost (lambda)"]

    S --> A
    A -- "2D Action [a_batt, a_gen]" --> B
    B --> C
    C -- "4D Physically Balanced Action" --> E
    E -- "Next State" --> S
    E -- "Raw Cost Reward" --> R
    R -- "Shaped Reward (Training)" --> A
```

### 1. Continuous Actor-Critic Architecture & Training Improvements

To handle continuous bounded actions in $[0, 1]^d$ and the nonstationary economic scale of microgrid returns, the PPO implementation ([`ppo/`](ppo)) was redesigned across 64 systematic ablation experiments (documented in [`Experiments.md`](Experiments.md)):

* **State Dependent Beta Policy Distribution ($\text{Beta}(\alpha, \beta)$):**
  * Instead of an unbounded Gaussian distribution (which suffers from boundary clipping bias when actions are clamped to $[0, 1]$), the Actor parameterizes a state dependent **Beta distribution** natively supported on $[0, 1]$.
  * Both concentration heads ($\alpha$ and $\beta$) are bounded to $[1.0, 31.0]$ via Sigmoid scaling ($\alpha, \beta = 30.0 \cdot \sigma(x) + 1.0$), preventing U-shaped bimodal singularities ($\alpha, \beta < 1$) while allowing sharp unimodal or J-shaped densities at the boundaries.
  * During deterministic test evaluation (`predict_test`), the agent selects the **mode** of the Beta distribution (`action_dist.mode`) rather than the mean, eliminating the inward bias toward the mean of asymmetric Beta distributions near `0.0` and `1.0`.
* **Modernized Network Architecture (`LayerNorm` + `SiLU` + Input Skip Connections):**
  * Replaced standard `Tanh` activations and orthogonal hidden initialization with **Kaiming Normal initialization**, **`LayerNorm`**, and **`SiLU` (Swish)** activations to prevent activation saturation.
  * Added **normalized input skip connections** (`LayerNorm(x)` concatenated directly with the deep latent features before the output linear heads in both Actor and Critic), allowing the networks to preserve sharp linear decision thresholds on raw observations (such as grid tariffs, $\text{SoC}$, and net load) alongside nonlinear temporal features.
* **PPO Training Pipeline Enhancements:**
  * **Value Function Normalization (VFN) with EMA:** Implemented `RunningMeanStd` using an Exponential Moving Average (`momentum = 0.05`) to normalize Critic target returns to zero mean and unit variance during gradient updates, while denormalizing Critic predictions back to the real monetary scale when computing Generalized Advantage Estimation (GAE).
  * **GAE Recalculation per Epoch (JIT Compiled):** Recomputes GAE advantages at the beginning of each optimization epoch using the updated Critic values via a `@torch.jit.script` compiled kernel (`compiled_compute_gae`), preventing stale advantage estimates across epochs.
  * **Full Batch Advantage Normalization & Pure MSE Value Loss:** Normalizes advantages across the entire rollout batch (`2,048` steps) rather than per minibatch to reduce gradient variance, removes PPO value loss clipping in favor of pure MSE, uses **`torch.compile(agent, mode="reduce-overhead")`** with FP16 mixed precision, and applies **KL divergence early stopping** (`target_kl_earlystop = 0.05`).

---

### 2. Physics Based Environment Wrappers & Differential Reward Shaping

In `ContinuousMicrogridEnv`, the raw 4D action vector `[battery, genset_status, genset_power, grid]` forces the agent to guess the exact grid import/export power at every step; any mismatch against net demand triggers severe artificial `loss_of_load` (`10 €/kWh`) or `overgeneration` (`2 €/kWh`) penalties (`-70.67M €` in `Test 48`). Three specialized, scenario agnostic Gymnasium wrappers were implemented in [`ppo/envs_utils.py`](ppo/envs_utils.py):

* **`SlackBusWrapper` (Action Space Reduction & Physical Coherence):**
  * **Reduces the agent's action space from 4 to 2 active actions** $[a_{\text{batt}}, a_{\text{gen}}] \in [0, 1]^2$: eliminates the redundant grid action (which polluted PPO's joint `log_prob`) and unifies diesel generator status and power into a single continuous control variable (off for $a_{\text{gen}} < 0.50$, and linearly mapped to $[P_{\text{gen,min}}, P_{\text{gen,max}}]$ for $a_{\text{gen}} \in [0.50, 1.0]$).
  * **Analytical Grid Slack Bus:** The main utility grid automatically absorbs or supplies the exact residual power balance ($P_{\text{grid}} = P_{\text{net-load}} - P_{\text{gen}} - P_{\text{batt}}$), completely eliminating unforced loss of load and overgeneration penalties.
  * **PyMgrid `BatteryModule.reset()` Bug Fix:** Fixes a bug in PyMgrid where `BatteryModule.reset()` did not restore `_current_charge` and `_soc` to `init_charge` / `init_soc` at the start of new episodes.
  * **Deterministic Solar Surplus Capture & Dynamic Pre-Solar Reserve Envelope:** When there is free solar surplus (`net_load < 0`), the battery automatically absorbs 100% of it (since grid export pays `0.00 €/kWh`). When demand exceeds solar (`net_load >= 0`), the agent controls battery discharge while optionally keeping a 58% SoC physical reserve until upcoming PV generation enters the 4–5h forecast horizon ($P_{\text{pv,horizon}} > 0.135 \cdot P_{\text{pv,max}}$, i.e., `15,081.81 kW` in Scenario 22), unlocking full discharge during high tariff, high CO₂ morning peak periods.
* **`StretchedBoundaryActionWrapper`:**
  * Linearly maps the interval $[\varepsilon, 1 - \varepsilon]$ ($\varepsilon = 0.05$) of the Beta distribution to $[0.0, 1.0]$, allowing the Actor to output exact `0.0` (100% battery hold during off-peak periods) and exact `1.0` (maximum discharge during peak periods) without suffering from the asymptotic tail of Sigmoid/Beta outputs.
* **`SafeScaleReward` (Baseline Subtraction & Dynamic Opportunity Cost):**
  * Removes the unavoidable *"Grid Only"* baseline cost $C_{\text{grid-only}}(t)$ from each step reward and charges a dynamically calibrated opportunity cost ($\lambda = 0.08582$ €/kWh in Scenario 22, derived automatically from the scenario's off-peak grid import tariffs, CO₂ intensity, battery efficiency, and cycle wear cost) per internal kWh discharged from the battery, then scales by `10,000`:

$$r_{\text{shaped}}(t) = \frac{r_{\text{env}}(t) + C_{\text{grid-only}}(t) - \lambda \cdot \Delta E_{\text{dis,int}}(t)}{10\,000}$$

  * This eliminates exogenous demand variance for the Critic and gives the agent a clear immediate signal: discharging during cheap off-peak periods yields a strictly negative reward (`< 0`), whereas discharging during expensive peak periods yields a strictly positive reward (`> 0`).

---

## :rocket: PyMgrid Simulator Profiling & Optimization <a id="simulator-optimization"></a>

To make 1,000,000-step continuous PPO runs fast enough for rapid ablation studies (~25 minutes per 1M steps), `pymgrid`'s core execution loop was profiled with `cProfile` over 10,000 continuous steps and systematically optimized across **13 phases**, cutting simulator overhead by **80.2% (`5.05×` speedup)**:

<p align="center">
  <img src="images/pymgrid_optimization_benchmark.png" alt="PyMgrid 13-phase optimization benchmark reducing 10,000 steps from 19.603s to 3.881s" width="100%">
</p>

<details>
<summary><strong>View full 13-phase optimization breakdown and <code>cProfile</code> benchmark script</strong></summary>

<br>

| Optimization Phase | Technical Change Description | Profiler Time | Improvement vs. Original |
| :--- | :--- | :---: | :---: |
| **0. Original Execution** | Default `pymgrid` with pandas, dynamic collection, and recursion. | `19.603 s` | Baseline (`0%`) |
| **1. Pandas Bypass** | Rewrite `_get_obs` without `pd.Series`/`MultiIndex`, replace `is_list_like` with `hasattr`, disable loggers. | `9.248 s` | `-52.8%` |
| **2. Dictionary Caching** | Inject `_cached_dict` in `__init__` to avoid dynamically grouping modules in `step` and `state_dict`. | `8.418 s` | `-57.1%` |
| **3. List Caching** | Use native C generators and cached lists for `compute_net_load`. | `7.448 s` | `-62.0%` |
| **4. Global Dynamic Purge** | Remove `iterdict` and `iterlist` calls throughout normalization, horizons, and logs. | `7.229 s` | `-63.1%` |
| **5. Recursion Blocking** | Refactor `state_dict` and `state` in `base_module.py` to avoid triple sensor reads per step. | `7.174 s` | `-63.4%` |
| **6. Closure Suppression** | Eliminate nested closure `as_run_output_f` reinstantiated 10,000× in `microgrid.py`. | `6.993 s` | `-64.3%` |
| **7. Direct State Access** | Call `_state_dict` directly in `base_module.py` `step` to skip redundant wrappers. | `6.961 s` | `-64.5%` |
| **8. Analytical Slicing** | Replace Gymnasium's recursive `unflatten` with O(1) `_precompute_action_slices_analytically`. | `6.050 s` | `-69.1%` |
| **9. Scalar Math Validation** | Replace `np.isclose` with Python native C `math.isclose` in the energy balance loop. | `5.553 s` | `-71.7%` |
| **10. Silent RL Mode** | Add architectural `activate_logs` flag to bypass string formatting and dict logging during RL steps. | `4.870 s` | `-75.1%` |
| **11. Observation Bypass** | Propagate `compute_obs=False` across module hierarchy to avoid redundant normalization/packing. | `4.362 s` | `-77.7%` |
| **12. Direct Array Extraction** | Bypass `Microgrid.state_dict()` via `get_normalized_obs_array()` for direct NumPy state extraction. | `4.255 s` | `-78.3%` |
| **13. Space Architecture Bypass** | Move clip validation to `__init__` (fail fast) and precache action bounds & normalization ratios. | **`3.881 s`** | **`-80.2%`** |

```python
import cProfile
import pstats
from pymgrid.envs import ContinuousMicrogridEnv

env = ContinuousMicrogridEnv.from_scenario(microgrid_number=22)

# Disable internal loggers to isolate core simulator overhead
for module_list in env.modules.iterlist():
    module_list._logger.log = lambda *args, **kwargs: None
env._balance_logger.log = lambda *args, **kwargs: None
env._microgrid_logger.log = lambda *args, **kwargs: None

profiler = cProfile.Profile()
profiler.enable()
obs, info = env.reset()
for _ in range(10_000):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, info = env.reset()
profiler.disable()

pstats.Stats(profiler).sort_stats("cumtime").print_stats(40)
```

</details>

---

## :file_folder: Quickstart & Repository Structure <a id="quickstart"></a>

### 1. Clone and Set Up the Environment

```bash
git clone https://github.com/AngelS017/TFG_RL_MicroGrid.git
cd TFG_RL_MicroGrid

# Create and activate the Conda environment (Linux + CUDA)
conda env create -f Microgrid_RL.yml
conda activate Microgrid_test
```

> [!NOTE]
> The continuous PPO cells in [`TFG_RL_MicroGrid.ipynb`](TFG_RL_MicroGrid.ipynb) run against the custom optimized `pymgrid` build (`Microgrid_optimizado` kernel), which adds `activate_logs=False` (see [Simulator Optimization](#simulator-optimization)) and configures `forecast_horizon = 5` on Scenario 22's `load`, `pv`, and `grid` modules (`43`-dim state space). If running against upstream `pymgrid==1.2.2` (`Microgrid_RL.yml`), remove `activate_logs=False` and set `forecast_horizon = 5` on those modules.

### 2. Run Training & Evaluation

Launch Jupyter and open [`TFG_RL_MicroGrid.ipynb`](TFG_RL_MicroGrid.ipynb) to run:
* **RBC baselines** across all 25 PyMgrid scenarios (`rbc_results/`).
* **Hyperparameter tuning** with Ray Tune + Optuna (`ASHAScheduler`) for DQN and PPO.
* **Best Continuous Beta-PPO (`Test 63`)** training (`1,000,000` timesteps) and deterministic evaluation (`action_dist.mode`) on Scenario 22.

### Repository Structure

```text
TFG_RL_MicroGrid/
├── dqn/                        # Custom PyTorch DQN + GPU Replay Buffer (FP16 AMP)
│   ├── __init__.py
│   ├── dqn.py
│   └── replay_memory.py
├── ppo/                        # Custom PyTorch Discrete & Continuous Beta-PPO
│   ├── __init__.py
│   ├── ppo.py                  # Training loop, JIT GAE, EMA VFN, torch.compile, test export
│   ├── ppo_agents.py           # DiscreteAgent (Categorical) & ContinuousAgent (Beta + Skip)
│   ├── ppo_buffer.py           # Vectorized rollout buffer
│   └── envs_utils.py           # SlackBusWrapper, StretchedBoundaryActionWrapper, SafeScaleReward
├── TFG_RL_MicroGrid.ipynb      # Complete experiments notebook (RBC, Ray Tune, DQN, PPO)
├── utils.py                    # Microgrid helpers, validation, and energy/action plots
├── Experiments.md              # Detailed log of all 64 continuous PPO ablation runs
├── TFG_AngelSanz.pdf           # Original Computer Engineering Thesis (Spanish, PDF)
├── TFG.docx                    # Original Thesis editable manuscript (Spanish, DOCX)
├── images/                     # Arbitrage & benchmark figures, discrete TFG plots, logo
├── rbc_results/                # Precomputed RBC trajectories for PyMgrid scenarios 0–24 (25 CSVs)
├── test_actions/               # Exported continuous Beta-PPO evaluation actions (v55–v64, 10 CSVs)
├── train_logs/                 # Exported discrete DQN & PPO training reward/loss CSVs (8 CSVs)
├── logs_tensorflow/            # TensorBoard logs (dqn/ scenarios 0 & 22; ppo/ 64 continuous runs)
├── Microgrid_RL.yml            # Conda environment specification
├── CITATION.cff                # Citation metadata
├── LICENSE                     # MIT License
└── README.md                   # Project documentation
```

---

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

---

## :mag_right: Original Discrete TFG Study (Scenarios 0 & 22) <a id="discrete-tfg-study"></a>

Out of the **25 benchmark scenarios** provided by PyMgrid, the original thesis ([`TFG_AngelSanz.pdf`](TFG_AngelSanz.pdf)) focused on **Scenario 0** (small scale, no genset) and **Scenario 22** (industrial scale with genset, battery, PV, and grid):

| Scenario ID | Avg Load (kW) | Avg PV (kW) | Battery Capacity (kWh) | Genset Range (kW) | Grid Import / Export Limit (kW) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `483.87` | `160.37` | `290.40 – 1,452.00` | — | `1,920.00 / 1,920.00` |
| **22** | `58,584.64` | `18,478.25` | `58,584.80 – 292,924.00` | `4,465.15 – 80,372.70` | `160,744.00 / 160,744.00` |

### Discrete Priority List Results (DQN & PPO vs. RBC)

| Scenario | RBC Total Cost (€) | Discrete DQN (€) | DQN vs. RBC | Discrete PPO (€) | PPO vs. RBC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `956,059.66 €` (`109.15 €/h`) | `956,130.50 €` | `-70.88 €` (`-0.007%`) | `956,060.00 €` | `-0.34 €` (`≈ 0%`) |
| **22** | `44,142,821.01 €` (`5,039.71 €/h`) | `44,142,821.01 €` | `≈ 0 €` (`≈ 0%`) | `44,142,821.01 €` | `0 €` (`0%`) |

**Key Finding from the Discrete Phase:** In `DiscreteMicrogridEnv`, actions are fixed priority lists that mirror the RBC's dispatch order. Both DQN and PPO reliably converged to the exact same static priority list as the RBC, confirming implementation correctness while revealing that beating the RBC requires **continuous partial dispatch control**, **physical balance enforcement**, and **arbitrage reward shaping** (the exact breakthroughs later validated in the continuous Beta-PPO phase).

<details>
<summary><strong>View original discrete Scenario 22 dispatch plots (Discrete PPO vs. RBC)</strong></summary>

<br>

Both controllers produce identical energy dispatch flows in `DiscreteMicrogridEnv` because discrete PPO converges to the RBC priority list (`Action 6`):

| Discrete PPO (Scenario 22) | Rule-Based Controller (Scenario 22) |
| :---: | :---: |
| ![Discrete PPO Energy Flow](images/PPO_Energy_Escenario_22.png) | ![RBC Energy Flow](images/RBC_Energy_Escenario_22.png) |

</details>

---

## :compass: Limitations & Future Work <a id="future-work"></a>

* **Multiple Seeds & Cross Scenario Generalization:** Continuous Beta-PPO results are currently reported on Scenario 22 with a fixed seed (`seed = 1234`). Next steps include evaluation across multiple seeds (mean ± std across 5+ seeds) and benchmarking across additional PyMgrid scenarios.
* **Standalone Packaging & Patched Simulator Release:** Extracting the 13 `pymgrid` core optimizations into a clean installable fork/patch and adding CLI entrypoints (`train.py` / `evaluate.py`) with automated unit tests.
* **Richer Physical & Temporal Modeling:** Incorporating recurrent policies (GRU/LSTM or Temporal Transformers), stochastic PV/load forecast uncertainty, battery degradation curves, and hybrid DRL + optimization / decision tree approaches.

---

## :bulb: Conclusion <a id="conclusion"></a>

This project demonstrates the complete arc from **fundamental RL reproduction to outperforming an industrial energy controller**:
1. In the **discrete priority list setting**, custom GPU accelerated PyTorch DQN and PPO successfully matched the industrial RBC baseline on Scenarios 0 and 22, exposing the structural ceiling of discrete priority list formulations.
2. In the **continuous control setting**, combining a bounded **$\text{Beta}(\alpha, \beta)$ policy**, **physics based Slack Bus & boundary wrappers**, **control variate reward shaping**, and a **5.05× faster `pymgrid` simulator** unlocked genuine Time-of-Use and CO₂ battery arbitrage, saving **`+145,913.82 €/year`** over the RBC on Scenario 22 (`95.62%` of the Perfect Foresight LP Oracle).

---

## :link: Citation & References <a id="citation"></a>

If you use this repository, wrappers, or benchmarks in your research, please cite it via GitHub's **"Cite this repository"** button or the BibTeX entry below:

```bibtex
@misc{sanzgutierrez2026tfgrlmicrogrid,
  author       = {Sanz Guti{\'e}rrez, {\'A}ngel},
  title        = {Microgrid Energy Management with Deep Reinforcement Learning: DQN and Continuous Beta-PPO vs. Rule-Based Control},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/AngelS017/TFG_RL_MicroGrid}}
}
```

### References

1. Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. (2013). *Playing Atari with Deep Reinforcement Learning*. arXiv:1312.5602. https://doi.org/10.48550/arXiv.1312.5602
2. Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). *Human-level control through deep reinforcement learning*. Nature, 518(7540), 529–533. https://doi.org/10.1038/nature14236
3. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347. https://doi.org/10.48550/arXiv.1707.06347
4. Huang, S., Dossa, R. F. J., Raffin, A., Kanervisto, A., & Wang, W. (2022). *The 37 Implementation Details of Proximal Policy Optimization*. ICLR Blog Track. https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
5. Henri, G., Levent, T., Halev, A., Alami, R., & Cordier, P. (2020). *pymgrid: An Open-Source Python Microgrid Simulator for Applied Artificial Intelligence Research*. arXiv:2011.08004. https://arxiv.org/abs/2011.08004

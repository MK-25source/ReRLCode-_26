# 🌡️ Reinforcement Learning: Continuous Control for Smart Thermostats
**A Comparative Analysis of Value-Based, Policy-Based, and Hybrid Architectures**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/182I5OMwI-GR52A2iISRQ3omLMUPnDYbc?usp=sharing))
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Stable Baselines3](https://img.shields.io/badge/Stable%20Baselines3-2.0+-green.svg)](https://stable-baselines3.readthedocs.io/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.28+-orange.svg)](https://gymnasium.farama.org/)

---

## 📖 1. Project Overview & Problem Statement
Modern HVAC systems require continuous power adjustments to maintain optimal temperatures while minimizing energy consumption. Traditional control heuristics often waste energy or cause hardware wear via jerky, discrete power states. 

This project evaluates the efficacy of different Reinforcement Learning (RL) architectures in solving a **continuous control problem**. We compare pure Value-based (DQN) and pure Policy-based (A2C) algorithms against a Hybrid Actor-Critic model (DDPG) to determine the optimal approach for stable, energy-efficient temperature management.

---

## 🌍 2. The Training Environment
A custom `ThermostatEnv` was built using `Gymnasium` to simulate the thermal dynamics of a room experiencing constant heat leak.

* **Target Temperature:** 20.0°C
* **Starting Temperature:** 30.0°C
* **Observation Space:** 1D Continuous Array `[Current Temperature]`
* **Action Space:** * *Discrete Mode (DQN):* 3 Actions (0%, 50%, 100% Power)
  * *Continuous Mode (A2C, DDPG):* Float from `0.0` (0%) to `1.0` (100% Power)
* **Reward Function:** Penalizes deviation from the target temperature and applies a negative weight to energy consumption.

---

## 🔬 3. Algorithms Evaluated

### I. The Discrete Baseline: DQN (Deep Q-Network)
* **Mechanism:** Value-based. It evaluates the exact "score" of an action using memory buffers.
* **Limitation:** Can only output discrete actions. It forces the continuous AC dial into rigid "buttons" (Off, Medium, High), leading to highly inefficient power cycling.

### II. The Continuous Baseline: A2C (Advantage Actor-Critic)
* **Mechanism:** Policy-based. Calculates the mathematical probability of the best continuous action.
* **Limitation:** Deep neural networks struggle to stabilize purely mathematical policy gradients without robust value-based memory tricks, often leading to total collapse during training in continuous spaces.

### III. The Hybrid Solution: DDPG (Deep Deterministic Policy Gradient)
* **Mechanism:** Actor-Critic Hybrid. It combines the continuous action output of Policy models with the stable Experience Replay buffers of DQN. 
* **Optimization Applied:** Required heavy tuning using **Ornstein-Uhlenbeck Action Noise** (momentum-based exploration) and a warmup period to force exploration and prevent early deterministic collapse.

---

## 📊 4. Key Findings & Results

The models were evaluated over 100 test steps after training. 

| Evaluation Metric | A2C (Policy Base) | DQN (Value Base) | DDPG (Hybrid Solution) |
| :--- | :--- | :--- | :--- |
| **Total Reward** (Higher is better) | -1000.00 | -68.05 | **-41.36** |
| **Action Jerkiness** (Lower is better) | N/A (Failed) | 45.50 | **0.86** |
| **Average Temp Error** | 10.00°C | 0.54°C | **0.27°C** |

### 🏆 Conclusion
The evaluation conclusively proves the necessity of the hybrid architecture for this environment:
1. **A2C** failed to learn a stable policy without robust value-estimation, never turning the AC on.
2. **DQN** successfully controlled the temperature but achieved an unacceptable "Jerkiness" score of `45.50`, meaning it constantly slammed the AC power from 0% to 100%. In a real-world scenario, this would destroy the HVAC hardware.
3. **The DDPG Hybrid** dominated all metrics. It smoothly turned the continuous dial to the exact resting percentage needed to combat heat leak, resulting in the lowest energy usage, the tightest temperature precision (`0.27°C` error), and near-zero hardware strain.

---

## 🚀 5. How to Run Locally

### Prerequisites
Ensure you have Python installed, then install the required libraries:
`pip install gymnasium stable-baselines3 matplotlib numpy`

### Execution
Run the algorithms individually from your terminal to train the models and view the matplotlib visualizations:
* `python dqn_baseline.py`
* `python a2c_baseline.py`
* `python ddpg_hybrid.py`

---

## 📁 6. Repository Structure
```text
📦 rl-thermostat-project
 ┣ 📜 environment.py       # Custom Gymnasium environment with thermal physics
 ┣ 📜 dqn_baseline.py      # Discrete value-based baseline model
 ┣ 📜 a2c_baseline.py      # Continuous policy-based baseline model
 ┣ 📜 ddpg_hybrid.py       # Continuous actor-critic hybrid model (Optimized)
 ┣ 📜 README.md            # Project documentation and findings
 ┗ 📂 reports              # Contains PDF project reports

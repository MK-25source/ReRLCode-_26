# 🚦 Adaptive Traffic Signal Control using Reinforcement Learning

An intelligent traffic signal controller that dynamically adjusts signal timings based on real-time traffic conditions using Reinforcement Learning.

## 🎯 Overview

Traditional traffic signals use fixed timers that don't adapt to traffic flow. This project implements RL agents (Q-Learning and DQN) that **learn** optimal signal switching policies through interaction with a simulated 4-way intersection, reducing congestion and waiting time.

## 📁 Project Structure

```
traffic_signal_rl/
├── traffic_env.py          # Custom Gymnasium environment
├── q_learning_agent.py     # Tabular Q-Learning agent
├── dqn_agent.py            # Deep Q-Network (PyTorch) agent
├── fixed_time_controller.py # Fixed-time baseline
├── train.py                # Training script (CLI)
├── evaluate.py             # Evaluation & plot generation
├── visualize.py            # Pygame real-time visualisation
├── report.md               # Full project report
├── requirements.txt        # Python dependencies
└── results/                # Models, metrics, and plots (generated)
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train an Agent

```bash
# Train DQN (default, recommended)
python train.py --agent dqn --episodes 500 --traffic medium

# Train Q-Learning
python train.py --agent qlearning --episodes 500 --traffic medium

# Train on high traffic
python train.py --agent dqn --episodes 500 --traffic high
```

### 3. Evaluate & Generate Plots

```bash
python evaluate.py --agent dqn --traffic medium
```

This generates:
- Training curves (reward, waiting time, queue length)
- RL vs Fixed-Time comparison bar chart
- Multi-traffic-level comparison

Plots are saved to `results/plots/`.

### 4. Real-Time Visualisation

```bash
# Watch trained DQN agent
python visualize.py --agent dqn --traffic medium

# Compare with fixed-time controller
python visualize.py --agent fixed --traffic medium
```

**Controls:** `R` = restart episode, `ESC` = quit.

## ⚙️ Environment Design

| Component | Description |
|-----------|-------------|
| **Intersection** | 4-way (N, S, E, W) |
| **State** | `[N_queue, S_queue, E_queue, W_queue, phase, time_in_phase]` |
| **Actions** | `0 = Keep signal`, `1 = Switch signal` |
| **Reward** | `-(queue + α × waiting_time) - β × switch_penalty` |
| **Traffic profiles** | `low`, `medium`, `high` (Poisson arrivals) |

## 🤖 Agents

- **Q-Learning** — Tabular with state discretisation & ε-greedy exploration
- **DQN** — 3-layer MLP, experience replay, target network, gradient clipping

## 📊 Expected Results

After training, the RL agent typically reduces average waiting time by **20–40%** compared to fixed-time control, with smoother traffic flow and adaptive behaviour under varying congestion levels.

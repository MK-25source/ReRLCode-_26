<div align="center">

# 🕹️ CartPole Balancing — Deep Q-Network (DQN)

**Reinforcement Learning project using Deep Q-Networks to solve the classic CartPole-v1 control problem.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v1-4CAF50)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Solved%20✓-brightgreen)

### 👥 Team

| Name | Registration Number |
|---|---|
| **Harsh Kumar** | 23BAI10509 |
| **Abhishek Singh** | 23BAI10571 |
| **Shashwat Pratap Singh** | 23BAI11174 |

</div>

---

## 📌 Overview

This project implements a **Deep Q-Network (DQN)** agent to solve the **CartPole-v1** environment from [Gymnasium](https://gymnasium.farama.org/). The goal is to teach an agent to balance a pole on a moving cart by applying left or right forces — using only raw observations and reward signals.

The agent is considered to have **solved** the environment when it achieves an average reward of **≥ 475 over 100 consecutive episodes** (out of a maximum of 500 per episode).

---

## 🧠 What is Reinforcement Learning?

Reinforcement Learning (RL) is a type of machine learning where an **agent** learns to make decisions by interacting with an **environment**. The agent:

- Observes the **state** of the environment
- Takes an **action**
- Receives a **reward**
- Learns to maximize total reward over time

```
  Agent ──action──▶ Environment
    ▲                    │
    └──── reward, state ─┘
```

---

## 🎯 The CartPole Problem

| Property | Value |
|---|---|
| **Environment** | `CartPole-v1` (Gymnasium) |
| **State space** | 4 continuous values (cart pos, cart vel, pole angle, pole angular vel) |
| **Action space** | 2 discrete actions (push left `0`, push right `1`) |
| **Reward** | +1 for every timestep the pole stays upright |
| **Episode end** | Pole angle > ±12°, Cart position > ±2.4, or 500 steps reached |
| **Solved when** | Avg reward ≥ 475 over 100 consecutive episodes |

---

## 🏗️ Algorithm: Deep Q-Network (DQN)

DQN combines **Q-Learning** (a classic RL algorithm) with **Deep Neural Networks** to handle continuous state spaces. Key innovations:

### 1. Q-Learning
The agent learns a **Q-function** Q(s, a) — the expected total reward for taking action `a` in state `s`, using the Bellman equation:

```
Q(s, a) = r + γ · max Q(s', a')
```

### 2. Experience Replay
Instead of learning from consecutive steps (which are correlated), transitions `(s, a, r, s', done)` are stored in a **Replay Buffer** and randomly sampled for training — breaking correlation and improving stability.

### 3. Target Network
A separate **Target Network** (a copy of the policy network) is used to compute stable Q-targets. It is updated every `N` episodes, preventing oscillations.

### 4. ε-Greedy Exploration
The agent balances **exploration vs exploitation**:
- With probability `ε` → pick a random action (explore)
- With probability `1-ε` → pick the best known action (exploit)
- `ε` decays from `1.0` → `0.01` over training

---

## 🧩 Project Structure

```
CartPole/
│
├── cartpole_dqn.py       # ← Complete self-contained implementation
├── requirements.txt      # Python dependencies
├── README.md             # This file
│
├── cartpole_dqn.pth      # Saved model (generated after training)
└── training_results.png  # Training plots (generated after training)
```

### Inside `cartpole_dqn.py`

| Section | Description |
|---|---|
| `QNetwork` | 3-layer MLP neural network (PyTorch) mapping state → Q-values |
| `ReplayBuffer` | Experience replay memory using `collections.deque` |
| `DQNAgent` | Full DQN agent: action selection, learning, target update, epsilon decay |
| `train()` | Main training loop — runs episodes, logs metrics, saves model |
| `plot_results()` | Generates 4 dark-mode matplotlib charts after training |
| `evaluate()` | Loads saved model and renders CartPole balancing visually |

---

## ⚙️ Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| `MAX_EPISODES` | 600 | Maximum training episodes |
| `MAX_STEPS` | 500 | Max steps per episode |
| `GAMMA` | 0.99 | Discount factor |
| `LR` | 1e-3 | Adam optimizer learning rate |
| `BATCH_SIZE` | 64 | Mini-batch size for training |
| `BUFFER_SIZE` | 50,000 | Replay buffer capacity |
| `TARGET_UPDATE` | 10 | Hard-update target net every N episodes |
| `EPSILON_START` | 1.0 | Initial exploration rate |
| `EPSILON_END` | 0.01 | Minimum exploration rate |
| `EPSILON_DECAY` | 0.995 | Epsilon multiplied each episode |
| `SOLVE_SCORE` | 475 | Avg reward threshold to call it solved |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10 or higher
- pip or uv package manager

### 1. Clone the repository
```bash
git clone https://github.com/your-username/CartPole-DQN.git
cd CartPole-DQN
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
Or with `uv`:
```bash
uv pip install -r requirements.txt
```

### 3. Train the agent
```bash
python cartpole_dqn.py
```
- Training prints live episode stats to the terminal
- Saves `cartpole_dqn.pth` when solved
- Pops up a **4-panel training chart** at the end

### 4. Watch the trained agent balance the pole
```bash
python cartpole_dqn.py --eval
```
- Opens a **live CartPole render window**
- Runs 5 evaluation episodes by default

```bash
python cartpole_dqn.py --eval --episodes 10
```

---

## 📊 Training Output

### Terminal logs during training:
```
==================================================
  CartPole-v1  |  DQN  |  Device: cpu
==================================================

  Ep   10 | Reward:    9.0 | Avg(100):  10.2 | ε: 0.951 | Loss: 0.0040
  Ep   20 | Reward:   13.0 | Avg(100):  11.5 | ε: 0.904 | Loss: 0.0082
  ...
  Ep  300 | Reward:  487.0 | Avg(100): 421.3 | ε: 0.013 | Loss: 0.0011
  Ep  350 | Reward:  500.0 | Avg(100): 478.1 | ε: 0.010 | Loss: 0.0008  ✅ SOLVED!

  🎉 SOLVED at episode 350!  Avg reward = 478.1
  ✓ Model saved → cartpole_dqn.pth
```

### Training charts (auto-generated):
The script produces a **dark-mode 4-panel chart** (`training_results.png`) showing:

| Chart | Description |
|---|---|
| **Episode Rewards** | Raw reward per episode + 100-ep rolling average |
| **Rolling Average** | Smoothed reward trend over training |
| **Epsilon Decay** | Exploration rate decreasing from 1.0 → 0.01 |
| **Training Loss** | MSE loss per episode during Q-network updates |

---

## 🔬 Neural Network Architecture

```
Input (4)          Hidden (128)        Hidden (128)        Output (2)
─────────          ────────────        ────────────        ──────────
cart_pos    ──┐                                         ┌── Q(s, left)
cart_vel    ──┤──▶  ReLU ──▶ 128 ──▶  ReLU ──▶ 128 ──▶ │
pole_angle  ──┤                                         └── Q(s, right)
pole_vel    ──┘
```

- **Optimizer:** Adam (lr = 0.001)
- **Loss:** Mean Squared Error (MSE)
- **Gradient Clipping:** max norm = 1.0

---

## 📦 Dependencies

```
gymnasium      # CartPole-v1 environment
torch          # Neural network & autograd
numpy          # Numerical operations
matplotlib     # Training plots
```

---

## 📁 Files Generated After Training

| File | Description |
|---|---|
| `cartpole_dqn.pth` | Saved PyTorch model weights |
| `training_results.png` | 4-panel training chart |

---

## 👥 Team

This project was developed as part of a coursework submission.

| Name | Registration Number |
|---|---|
| **Harsh Kumar** | 23BAI10509 |
| **Abhishek Singh** | 23BAI10571 |
| **Shashwat Pratap Singh** | 23BAI11174 |

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🔗 References

- [Playing Atari with Deep Reinforcement Learning — Mnih et al. (2013)](https://arxiv.org/abs/1312.5602)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Human-level control through deep reinforcement learning — Nature (2015)](https://www.nature.com/articles/nature14236)

---

<div align="center">
Made with ❤️ using PyTorch & Gymnasium
</div>

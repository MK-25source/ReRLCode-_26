# 🤖 Deep Q-Network (DQN) on CartPole-v1

Team Members- Dhanush Bobbisetti 23BAI11212
              Sai Siddardha 23BAI11068
              Harsh Prasad 23BAI11071

> **Course:** Reinforcement Learning Lab — VIT Bhopal  
> **Algorithm:** DQN with Experience Replay + Target Network  
> **Environment:** CartPole-v1 (OpenAI Gymnasium)

---

## 📋 Overview

This project implements a **Deep Q-Network (DQN)** agent that learns to balance a pole on a cart using reinforcement learning. DQN combines Q-learning with a deep neural network function approximator, experience replay, and a frozen target network to stabilise training.

The agent is trained entirely from scratch on the `CartPole-v1` environment and achieves a **peak 100-episode rolling average reward of 196.7** out of a maximum of 500.

---

## 📊 Training Results

![Training Dashboard](dqn_cartpole_results.png)

| Metric | Value |
|---|---|
| Training Episodes | 500 |
| Peak 100-ep Avg Reward | **196.7** |
| Evaluation Mean Reward (20 eps, greedy) | **236.0** |
| Evaluation Max Reward | 236.0 |
| Final Epsilon (ε) | ~0.08 |

---

## 🧠 Algorithm

DQN extends classic Q-learning by approximating the Q-function with a neural network. Two key stabilisation tricks are used:

**1. Experience Replay**  
Transitions `(s, a, r, s', done)` are stored in a circular replay buffer. Mini-batches are sampled randomly during training, breaking temporal correlations between consecutive experiences.

**2. Target Network**  
A frozen copy of the online Q-network is used to compute Bellman targets. It is synchronised with the online network every `TARGET_UPDATE` episodes, preventing oscillating or diverging Q-value estimates.

**Bellman Update (loss):**
```
L = MSE( Q_online(s, a),  r + γ · max_a' Q_target(s', a') )
```

**Exploration:** ε-greedy with multiplicative decay (`ε × 0.995` per episode), from 1.0 down to a minimum of 0.01.

---

## 🏗️ Architecture

### Q-Network (MLP)
```
Input (4)  →  Linear(128)  →  ReLU  →  Linear(128)  →  ReLU  →  Output (2)
```

- **Input:** 4 CartPole state features (cart position, cart velocity, pole angle, pole angular velocity)
- **Output:** Q-values for 2 actions (push left, push right)
- **Optimizer:** Adam
- **Loss:** Mean Squared Error (MSE)
- **Gradient clipping:** max norm = 10.0

---

## ⚙️ Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| `EPISODES` | 500 | Total training episodes |
| `MAX_STEPS` | 500 | Max steps per episode (env horizon) |
| `GAMMA` | 0.99 | Discount factor |
| `LR` | 1e-3 | Adam learning rate |
| `BATCH_SIZE` | 64 | Mini-batch size from replay buffer |
| `BUFFER_SIZE` | 10,000 | Replay buffer capacity |
| `TARGET_UPDATE` | 10 | Target network sync frequency (episodes) |
| `MIN_BUFFER` | 500 | Transitions before learning starts |
| `EPS_START` | 1.0 | Initial exploration rate |
| `EPS_END` | 0.01 | Minimum exploration rate |
| `EPS_DECAY` | 0.995 | Multiplicative decay per episode |
| `EVAL_EPISODES` | 20 | Episodes for post-training greedy evaluation |
| `SEED` | 42 | Random seed for reproducibility |

---

## 📁 Project Structure

```
.
├── code.py                     # Full DQN implementation (single file)
├── dqn_cartpole.pth            # Saved model weights (online Q-network)
├── dqn_cartpole_results.png    # Training dashboard (reward / loss / epsilon)
└── README.md                   # This file
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch numpy matplotlib gymnasium
```

> The code automatically falls back to legacy `gym` if `gymnasium` is not installed.

### Run Training

```bash
python code.py
```

This will:
1. **Train** the DQN agent for 500 episodes
2. **Evaluate** the greedy policy over 20 episodes
3. **Save** model weights to `dqn_cartpole.pth`
4. **Generate** the training dashboard plot as `dqn_cartpole_results.png`

### Load a Pre-trained Model

```python
from code import DQNAgent, make_env

env = make_env("CartPole-v1")
agent = DQNAgent(state_dim=4, action_dim=2)
agent.load("dqn_cartpole.pth")
agent.epsilon = 0.0   # greedy policy
```

---

## 📈 Training Dynamics

- **Episodes 0–200:** The agent is mostly exploring (high ε). Rewards are low and noisy, but the rolling average climbs steadily.
- **Episodes 200–380:** Exploitation increases. Loss rises as the Q-network begins fitting more complex value targets.
- **Episodes 380–460:** The agent reaches peak performance (~200 avg reward). Loss peaks then decreases as the policy stabilises.
- **Episodes 460–500:** Minor regression — a known characteristic of DQN on CartPole due to the lack of prioritised replay or gradient normalisation.

---

## 🔧 Key Implementation Details

- **Dual gym/gymnasium compatibility:** `env_reset()` and `env_step()` wrappers handle both API versions transparently.
- **Headless plotting:** `matplotlib.use("Agg")` ensures the script runs safely on servers without a display.
- **Gradient clipping:** `clip_grad_norm_(..., max_norm=10.0)` prevents training instability from exploding gradients.
- **Seeding:** NumPy, Python `random`, and PyTorch are all seeded with `SEED=42` for reproducibility.

---

## 📚 References

- Mnih et al. (2015). *Human-level control through deep reinforcement learning.* Nature, 518, 529–533.
- [OpenAI Gymnasium — CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [PyTorch Documentation](https://pytorch.org/docs/)

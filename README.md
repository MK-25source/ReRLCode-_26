# ⬡ Neural Pathfinder — Q-Learning Maze Solver

A Python desktop application that trains a **Q-Learning** reinforcement learning agent to solve a maze — entirely in real time, with a dark neon GUI built on `tkinter`.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![Tkinter](https://img.shields.io/badge/GUI-tkinter-informational?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-required-orange?style=flat-square&logo=numpy)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## Preview

```
┌─────────────────────────────────────────────────────┐
│  ⬡ NEURAL PATHFINDER       Q-Learning Maze Solver   │
│  ┌──────────────────────┐  ┌──────────────────────┐ │
│  │  S  ░░  .  .  .  .   │  │ STATISTICS           │ │
│  │  .  ░░  .  ░  ░  .   │  │ Episode    800        │ │
│  │  .  .   .  ░  .  .   │  │ Epsilon    0.0100     │ │
│  │  ░  ░   .  ░  .  ░   │  │ Best Path  22         │ │
│  │  .  .   .  .  .  ░   │  │ Reward     87.4       │ │
│  │  .  ░   ░  ░  .  .   │  │ Status     DONE ✓     │ │
│  │  .  .   ●→ .  .  .   │  │                      │ │
│  │  .  ░   .  ░  ░  .   │  │ ▓▓▓▓▓▓▓▓▓▓ 100%      │ │
│  │  .  .   .  .  .  .   │  │ ~~~reward curve~~~    │ │
│  │  ░  ░   ░  ░  .  G   │  └──────────────────────┘ │
│  └──────────────────────┘                            │
│   [ ▶ TRAIN ]  [ ⚡ SHOW BEST PATH ]  [ ↺ RESET ]   │
└─────────────────────────────────────────────────────┘
```

> `●` = Agent · `S` = Start (0,0) · `G` = Goal (9,9) · `░` = Wall

---

## Features

- **Q-Learning from scratch** — no ML framework needed; pure NumPy tabular RL
- **Live training visualization** — episode paths flash on the maze every 10 steps
- **Q-value heat map** — cell brightness reflects learned state values after training
- **Animated best-path playback** — gold sweep previews the route, then the agent navigates step-by-step leaving a purple trail
- **Reward curve chart** — live mini-graph of total reward per episode
- **Full reset** — wipe the Q-table and retrain from scratch at any time
- **Dark neon theme** — fully styled with CSS-like color variables; no external UI library

---

## How It Works

### Q-Learning

The agent learns a policy by iteratively updating a Q-table `Q[row][col][action]` using the Bellman equation:

```
Q(s, a) ← Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

| Parameter | Value | Description |
|-----------|-------|-------------|
| `ALPHA`   | 0.3   | Learning rate |
| `GAMMA`   | 0.95  | Discount factor |
| `EPSILON` | 1.0 → 0.01 | ε-greedy exploration, decays × 0.997 per episode |
| `EPISODES`| 800   | Total training episodes |
| `MAX_STEPS`| 300  | Max steps per episode |

### Reward Shaping

| Event | Reward |
|-------|--------|
| Hit a wall | −5 |
| Reach goal | +100 |
| Move closer to goal (Manhattan) | +0.5 |
| Move away from goal | −0.3 |
| Revisit a cell | −1 (additional) |

### Maze

A hardcoded 10 × 10 binary grid (`0` = open, `1` = wall).  
Start: `(0, 0)` · Goal: `(9, 9)`  
The maze is easy to swap out — just edit the `MAZE` list at the top of the file.

---

## Installation

### Requirements

- Python 3.8 or higher
- `numpy`
- `tkinter` *(bundled with Python on Windows & macOS; see below for Linux)*

### Clone & Install

```bash
git clone https://github.com/your-username/neural-pathfinder.git
cd neural-pathfinder
pip install numpy
```

**Linux — install tkinter if missing:**

```bash
# Debian / Ubuntu
sudo apt-get install python3-tk

# Fedora
sudo dnf install python3-tkinter

# Arch
sudo pacman -S tk
```

---

## Usage

```bash
python maze_qlearning.py
```

### Controls

| Button | Action |
|--------|--------|
| **▶ TRAIN** | Run 800 training episodes; updates live every 10 steps |
| **⚡ SHOW BEST PATH** | Animate the greedy path learned by the agent (enabled after training) |
| **↺ RESET** | Clear Q-table, reset stats, and start fresh |

### Workflow

1. Launch the app — the maze renders immediately with the agent at **S**.
2. Click **▶ TRAIN** and watch the agent explore. The reward curve and stats update in real time.
3. When training completes (`DONE ✓`), cell brightness shows the Q-value heat map.
4. Click **⚡ SHOW BEST PATH** to watch the trained agent navigate from `S` → `G`.
5. Click **↺ RESET** to experiment with different parameters or just retrain.

---

## Project Structure

```
neural-pathfinder/
│
├── maze_qlearning.py   # Single-file application — all logic + GUI
└── README.md
```

The project is intentionally self-contained in a single file for readability and portability.

---

## Customization

All key parameters live at the top of `maze_qlearning.py`:

```python
# Change the maze layout (0 = open, 1 = wall)
MAZE = [ ... ]

# Tune Q-learning
ALPHA    = 0.3     # learning rate
GAMMA    = 0.95    # discount factor
EPISODES = 800     # training episodes
EPS_DECAY= 0.997   # epsilon decay per episode

# Change start / goal
START = (0, 0)
GOAL  = (9, 9)

# Resize cells
CELL = 58   # pixels per cell
```

---

## Concepts Demonstrated

- **Reinforcement Learning** — agent, environment, reward, policy
- **Temporal Difference Learning** — Q-Learning (off-policy TD control)
- **Exploration vs. Exploitation** — ε-greedy with decay schedule
- **Reward Shaping** — potential-based heuristics to speed convergence
- **Multithreading in GUIs** — `threading.Thread` + `tk.after()` to keep the UI responsive during training
- **State-value visualization** — mapping Q-table magnitudes to a color heat map

---

## License

MIT License — free to use, modify, and distribute.

---

## Acknowledgements

- Sutton & Barto — *Reinforcement Learning: An Introduction* (the Q-Learning bible)
- Python `tkinter` docs — surprisingly powerful for desktop visualization

# Reinforcement Learning GridWorld: Q-Learning vs SARSA

This project implements and compares **Q-Learning (off-policy)** and **SARSA (on-policy)** for optimal path planning in a GridWorld environment.

## Features
- Custom GridWorld with:
  - Start, goal, obstacles, traps, step penalty
  - Optional stochastic transitions (`slip_prob`) for noisy dynamics
- Algorithms:
  - Q-Learning
  - SARSA
- Training:
  - Epsilon-greedy exploration
  - Epsilon decay
  - 800 episodes by default
- Metrics:
  - Total reward per episode
  - Steps per episode
  - Q-value convergence proxy (`max |delta Q|` per episode)
  - Greedy policy path and success rate
- Visual outputs:
  - `results/learning_curves.png`
  - `results/q_convergence.png`
  - `results/final_paths.png`
  - `results/hyperparameter_impact.png`
- Auto-generated concise report:
  - `report/report.md`

## Project Structure
- `main.py`: entry point
- `src/gridworld.py`: environment implementation
- `src/training.py`: Q-Learning/SARSA training loops and evaluation
- `src/experiments.py`: experiment orchestration, plotting, report generation
- `results/`: generated figures and JSON summary
- `report/report.md`: concise assessment-ready report

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python main.py
```

## Notes on Analysis
The project includes hyperparameter sweeps to study the effect of:
- Learning rate $\alpha$
- Discount factor $\gamma$
- Exploration rate $\epsilon$

Use `results/summary.json` and the generated plots for your class discussion on convergence, optimality, and stability.

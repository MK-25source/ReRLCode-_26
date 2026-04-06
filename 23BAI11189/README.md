# Smart Traffic Signal Control using Reinforcement Learning

This beginner-friendly project demonstrates how to control a 4-way traffic signal using **Q-learning** with a custom **Gymnasium** environment.

## Team Members

1. Diksha Damahe - 23BAI11342
2. Rudra Parmar - 23BAI11189

## Project Structure

- `environment.py` - custom Gymnasium traffic intersection environment
- `agent.py` - tabular Q-learning agent with epsilon-greedy exploration
- `main.py` - training loop, policy evaluation, and plots
- `requirements.txt` - Python dependencies

## Environment Design

- **State**: queue lengths of lanes `[North, South, East, West]`
- **Actions**:
  - `0`: North-South green, East-West red
  - `1`: East-West green, North-South red
- **Reward**:
  - positive for throughput (cars that pass)
  - negative for remaining queue lengths (waiting)
- **Episode End**: fixed number of time steps (`max_steps`)

## RL Method

- Tabular Q-learning
- Epsilon-greedy policy for exploration/exploitation
- Bellman equation for Q-value updates

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Output

Training prints progress every 100 episodes and generates:

- `training_rewards.png`: reward vs episodes (including moving average)
- `waiting_time_comparison.png`: random policy vs trained policy waiting time

## Notes

- The simulation uses random (Poisson) car arrivals.
- This is a simplified model intended for learning RL basics.
- You can tune reward coefficients and environment parameters to see different behavior.

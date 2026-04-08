# Snake Game AI using Deep Q-Learning (DQN)

## Overview
This project trains an AI agent to play the classic Snake game using Deep Q-Learning (DQN) with a PyTorch neural network and a Pygame GUI. The agent learns to maximize its score by eating food and avoiding collisions.

---

## Installation

1. **Clone or Download the Project**
2. **Install Dependencies**

```bash
pip install -r requirements.txt
```

3. **Run the Project**

```bash
python main.py
```

---

## Controls & Features
- **Start Training**: Begin training the AI agent.
- **Pause/Resume**: Pause or resume training/demo.
- **Run Trained Model**: Watch the AI play using the saved model.
- **Reset Game**: Reset all progress and scores.
- **Speed Toggle**: Switch between slow and fast game speeds.

---

## Files
- `main.py`: Runs the GUI and training loop.
- `game.py`: Snake game environment and logic.
- `agent.py`: DQN agent and training logic.
- `model.py`: Neural network and trainer.
- `utils.py`: Helper functions (plotting, etc).
- `requirements.txt`: Dependencies.

---

## How it Works

### What is DQN?
Deep Q-Learning (DQN) is a reinforcement learning algorithm that uses a neural network to approximate the Q-value function, which estimates the expected reward for taking an action in a given state. The agent learns by interacting with the environment, storing experiences, and updating its policy to maximize future rewards.

### State, Action, Reward in This Project
- **State**: Encodes the snake's environment (danger ahead/left/right, direction, food location relative to head) as a numerical vector.
- **Action**: The agent can move straight, turn left, or turn right.
- **Reward**: +10 for eating food, -10 for dying, small negative reward for each step to encourage efficiency.

### How the Agent Improves
The agent starts with random actions (exploration). Over time, it learns from experience replay and updates its neural network to make better decisions, gradually improving its score and survival.

---

## Visualization
- Training progress is plotted (score vs. episodes, average score).
- Plots are saved in the `plots/` directory.

---

## Presentation Tips
- Clean, beginner-friendly UI
- Smooth gameplay and clear controls
- Console shows training progress
- Demo mode to showcase learned behavior

---

## Extra Features
- Adjustable game speed
- Toggle between training and demo mode
- Display best score and FPS

---

Enjoy experimenting with Reinforcement Learning and DQN!
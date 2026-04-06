Author - Hitesh Sai B  23BAI11135
# 🐍 Snake AI — Double Dueling DQN with Lidar-Style Vision

This project implements an AI agent that learns to play Snake using Double Dueling Deep Q-Learning, built with PyTorch and Pygame.

## Features
- Lidar-style raycasting vision (8 directions)
- Double DQN with Dueling architecture
- Reward shaping for stable learning
- Cyberpunk-style visualization

## Tech Stack
- Python
- PyTorch
- Pygame
- NumPy
- Matplotlib

## How to Run
```bash
pip install pygame torch numpy matplotlib
python agent.py
```

## Project Structure
- game.py — Snake environment + visualization
- agent.py — RL agent logic
- model.py — Dueling DQN + Trainer
- helper.py — Training plots

## Author
Hitesh Sai

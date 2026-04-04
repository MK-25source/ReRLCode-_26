 🚀 Asynchronous Advantage Actor-Critic (A3C) for CartPole-v1

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1C_idQzeI_wy3-wBLWNXME4N4SQtYnaPT?usp=sharing)

**Author:** Rajpurohit Kritiraj Hukumsingh  
**Registration Number:** [23BAI10859]  
**Topic:** Continuous Balancing using Deep Reinforcement Learning  
 
📌 Problem Statement

The objective of this project is to solve the **CartPole-v1** environment using Deep Reinforcement Learning. 

In this environment, an un-actuated pole is attached by a joint to a cart, which moves along a frictionless horizontal track. The pendulum starts upright, and the goal is to prevent it from falling over. 
* **State Space:** Continuous (Cart Position, Cart Velocity, Pole Angle, Pole Angular Velocity).
* **Action Space:** Discrete (Apply force of +1 to push right, or -1 to push left).
* **Reward:** +1 for every timestep that the pole remains upright.
* **Termination:** The episode ends if the pole falls more than 15 degrees from vertical, or if the cart moves more than 2.4 units from the center.

The goal is to train an AI agent to achieve the maximum possible score of **500 consecutive timesteps**.

🧠 Architecture Overview: A3C

Standard Q-learning methods (like DQN or SARSA) struggle with environments requiring rapid, continuous-feeling micro-adjustments. This project implements the **Asynchronous Advantage Actor-Critic (A3C)** algorithm to solve this.

The architecture consists of:
1. **The Actor:** A neural network head that decides *which* action to take by outputting a probability distribution.
2. **The Critic:** A neural network head that evaluates the current state and predicts the expected total future reward (Value).
3. **Asynchronous Workers:** Multiple independent agents (threads) interact with their own copies of the environment simultaneously. They calculate gradients locally and push them asynchronously to a Global Brain.
4. **Advantage Function:** Updates are based on how much better an action was compared to the baseline expected value ($A = R - V(s)$), reducing high variance in training.
5. **Entropy Bonus:** Prevents premature policy collapse by mathematically penalizing the AI if it becomes too certain of an action too early.

---

⚙️ Environment Setup

This codebase is heavily optimized to run safely inside **Google Colab** and Jupyter Notebooks by utilizing Python's `threading` module instead of `multiprocessing` to prevent kernel crashes.
Prerequisites
* Python 3.8+
* Google Colab (Highly Recommended)
 Dependencies
Install the required libraries using pip:
```bash
pip install gymnasium[classic_control] torch numpy matplotlib ipython

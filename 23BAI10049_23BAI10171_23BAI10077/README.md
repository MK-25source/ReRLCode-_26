🚀 Autonomous Lunar Landing using Reinforcement Learning (DQN)

📌 Overview

This project implements a Reinforcement Learning (RL) agent that learns to autonomously land a spacecraft in a simulated lunar environment using the Deep Q-Network (DQN).

The agent is trained in the Gymnasium environment (*LunarLander-v3*) and learns optimal actions through interaction and reward maximization.

---

🎯 Problem Statement

The goal is to train an agent to:

* Control the descent of a spacecraft
* Maintain balance and orientation
* Achieve a safe and smooth landing

This is a **sequential decision-making problem** where the agent must act optimally at each step.

---

## 🧠 Reinforcement Learning Approach

Reinforcement Learning involves:

* Learning from **trial and error**
* Receiving **rewards and penalties**
* Improving decisions over time

Key Components:

* **Agent:** Lunar lander

* **Environment:** LunarLander-v3

* **State Space (8 values):**

  * Position (x, y)
  * Velocity (x, y)
  * Angle
  * Angular velocity
  * Leg contact (2 values)

* **Action Space (4 discrete actions):**

  * Do nothing
  * Fire left engine
  * Fire main engine
  * Fire right engine

* **Reward Function:**

  * Positive reward for successful landing
  * Negative reward for crashing
  * Penalty for excessive fuel usage

---

⚙️ Algorithm Used: DQN

DQN is a value-based reinforcement learning algorithm that uses a neural network to approximate the Q-function.

Key Idea:

It learns a function:

$$
Q(s, a)
$$

Which estimates the **expected future reward** of taking action *a* in state *s*.

---

🔍 How DQN Works

Core Concepts:

* **Q-Network:** Predicts Q-values for each action
* **Experience Replay:** Stores past experiences and samples randomly
* **Target Network:** Stabilizes learning by reducing oscillations

Learning Process:

1. Observe current state
2. Choose action (ε-greedy policy)
3. Receive reward and next state
4. Store experience in replay buffer
5. Update neural network

---

🏗️ Project Structure

```
lunar-lander-rl/
│
├── train.py
├── test.py
├── models/
├── results/
├── plots/
└── README.md
```

---
🚀 Installation & Setup

Install Dependencies

```bash
pip install gymnasium[box2d] stable-baselines3 torch matplotlib imageio
```

 Train the Model

```bash
python train.py
```

 Test the Model

```bash
python test.py
```

---
🧪 Training Details

* **Algorithm:** DQN
* **Policy:** MLP (Multi-Layer Perceptron)
* **Timesteps:** 300,000 – 500,000
* **Learning Rate:** 0.0005
* **Gamma (γ):** 0.99
* **Batch Size:** 64
* **Replay Buffer Size:** 100,000

---

📊 Evaluation Metrics

Performance is measured using **mean reward**:

| Reward Range | Performance        |
| ------------ | ------------------ |
| < 100        | Poor               |
| 100–200      | Moderate           |
| > 200        | Successful Landing |
| > 250        | Highly Stable      |

---

Observations:

* Initially random actions
* Gradual improvement in:

  * Stability
  * Thrust control
  * Landing precision

The trained model learns to land successfully in most episodes.

---


🌍 Real-World Applications

* Autonomous spacecraft landing (e.g., NASA missions)
* Robotics control systems
* Drone navigation
* Game AI and simulations

---

 🏁 Conclusion

This project demonstrates how Deep Q-Networks can be used to solve complex control problems like lunar landing. The agent learns optimal strategies through interaction, highlighting the power of reinforcement learning in autonomous decision-making systems.

---

📌 References

* Gymnasium Documentation
* Stable-Baselines3 Documentation
* DQN Research Paper (DeepMind)

---



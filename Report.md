# Deep Q-Learning for Traffic Signal Control - Project Report

## 1. Project Aim & Overview

The aim of this project is to build an intelligent traffic light controller that adapts to real-time traffic conditions to minimize vehicle waiting times and avoid congestion.

Instead of using traditional fixed-time traffic lights (which stay green for X seconds regardless of whether cars are there), this project uses **Reinforcement Learning (RL)**. An Artificial Intelligence "Agent" observes the intersection like a video game and learns by trial and error how to toggle the traffic lights to maximize traffic flow.

## 2. When & Where Was it Trained?

- **When:** The model was trained seamlessly in the background. Automated the execution of `uv run tlcs train --out-path model` once SUMO was successfully installed on machine.
- **Where:** The trained neural network weights were saved as a PyTorch file located at `model/trained_model.pt`. The graphs documenting its learning progress over time are saved as `.png` files in the same `model/` directory.

## 3. What Type of Model & Techniques Were Used?

This project uses **Deep Q-Learning (DQL)**, a modern branch of Reinforcement Learning.

- **The Core Network:** The model is a **Multilayer Perceptron (MLP)** (a standard fully connected artificial neural network) built using **PyTorch**.
- **Epsilon-Greedy Exploration:** Initially, the agent acted completely randomly to "explore" what happens when it pushes different buttons. Slowly, an epsilon ($\epsilon$) value decayed over time, shifting the agent from "exploring randomly" to "exploiting its learned knowledge" to make the best decisions.
- **Experience Replay Memory:** Every time the agent made a decision, the resulting state and reward were saved inside a memory buffer. During training, the agent would pull random batches of these past experiences to update its neural network weights. This prevents the AI from forgetting past lessons.

## 4. Was the Testing an 80/20 Split?

**No**, and this is a crucial distinction! The standard "80% training / 20% testing split" applies to **Supervised Learning** (like training an AI to recognize dogs in a static dataset of photos).

Reinforcement Learning does not use fixed datasets. Instead, it interacts dynamically with an **Environment** (the SUMO simulation).

- For **training**, the script generated 100 _entirely random and unique_ traffic episodes on the fly.
- For **testing**, instead of holding back a dataset, we simply booted up a brand new, unseen traffic simulation episode (with a specific defined traffic seed in `testing_settings.yaml` to ensure reproducibility) and asked the fully trained model to control it without doing any further learning.

## 5. Training Metrics: Start vs. End

The AI achieved a massive increase in efficiency over the 100 training episodes!

| Metric                   | First 5 Episodes (Untrained / Random) | Last 5 Episodes (Fully Trained) | Improvement                        |
| :----------------------- | :------------------------------------ | :------------------------------ | :--------------------------------- |
| **Cumulative Delay**     | ~35,000 to 46,600                     | ~12,400 to 14,200               | **~65% Reduction in Waiting Time** |
| **Average Queue Length** | ~6.5 to 8.6 cars                      | ~2.3 to 2.6 cars                | **~70% Shorter Traffic Jams**      |

By the end of the training loop, the agent had learned how to clear cars nearly three times more efficiently than when it started.

## 6. Complete Methodology & Procedure Details

### Step A: The Environment (SUMO)

We used **SUMO (Simulation of Urban MObility)**, an open-source traffic simulation suite. TraCI (Traffic Control Interface) was used as the Python bridge to talk to SUMO, allowing Python to hit "pause", extract data, change the traffic lights, and hit "play" again continuously.

### Step B: The "State" (What the Agent Sees)

The AI cannot "see" 3D graphics. Instead, the intersection was mapped into a grid.

- The 4 approaching roads are separated into 8 lane groups (left turns vs straight/right).
- Each group is chopped into 10 distance brackets.
- The state therefore is an **80-cell binary array**. If a car is in cell 5, it is marked as `1`, otherwise `0`. The AI reads this 80-number array to understand where the traffic currently is.

### Step C: The "Actions" (What the Agent can do)

Based on that 80-cell state, the AI neural network outputs 4 Q-values, corresponding to the 4 possible traffic phases:

1. North-South straight/right
2. North-South left turn
3. East-West straight/right
4. East-West left turn
   The AI simply selects the index with the highest predicted future reward. The script then inserts an automatic Yellow light phase before applying the requested Green light.

### Step D: The "Reward" (How the Agent Learns)

After making a decision, the simulator ticks forward. We then calculate:
`Reward = (Total waiting time previously) - (Total waiting time now)`
If the AI let traffic build up, the new waiting time is higher, yielding a negative penalty. If it cleared the intersection, the wait time drops, yielding a positive reward. The Deep Q-Network uses Mean Squared Error (MSE) loss via the Adam optimizer to adjust its neural synapses to pursue higher rewards.

## 7. Why These Components?

- **Why Deep Q-Learning instead of fixed timers?** Fixed timers create unnecessary delays (e.g. sitting at a red light for a minute when no cross-traffic is coming). DQL allows dynamic, instantaneous reactions.
- **Why not standard Q-Learning?** Standard Q-learning uses a table (Q-Table) to map states to actions. With 80 cells that can be 0 or 1, there are $2^{80}$ possible states. That table would be trillions of gigabytes in size! Deep Q-learning solves this by substituting the table with a Neural Network, which can generalize patterns without memorizing every literal combination.
- **Why SUMO?** SUMO is the industry standard for microscopic traffic flow simulation, featuring highly realistic car-following and lane-changing physics.

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Hyperparameters
# =========================
STATE_DIM = 8
ACTION_DIM = 4

LR = 5e-4
GAMMA = 0.99
BATCH_SIZE = 64
BUFFER_SIZE = 100000
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.999
TARGET_UPDATE = 10

EPISODES = 1500

# =========================
# Replay Buffer
# =========================
class ReplayBuffer:
    def __init__(self):
        self.buffer = deque(maxlen=BUFFER_SIZE)

    def add(self, s, a, r, ns, d):
        self.buffer.append((s, a, r, ns, d))

    def sample(self):
        batch = random.sample(self.buffer, BATCH_SIZE)
        s, a, r, ns, d = zip(*batch)

        return (
            torch.FloatTensor(s).to(device),
            torch.LongTensor(a).unsqueeze(1).to(device),
            torch.FloatTensor(r).unsqueeze(1).to(device),
            torch.FloatTensor(ns).to(device),
            torch.FloatTensor(d).unsqueeze(1).to(device)
        )

    def size(self):
        return len(self.buffer)

# =========================
# DQN Network
# =========================
class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, ACTION_DIM)
        )

    def forward(self, x):
        return self.net(x)

# =========================
# Agent
# =========================
class Agent:
    def __init__(self):
        self.q_net = DQN().to(device)
        self.target_net = DQN().to(device)

        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=LR)
        self.buffer = ReplayBuffer()

        self.epsilon = EPS_START

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, ACTION_DIM - 1)

        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            return self.q_net(state).argmax().item()

    def train(self):
        if self.buffer.size() < BATCH_SIZE:
            return

        s, a, r, ns, d = self.buffer.sample()

        q_values = self.q_net(s).gather(1, a)

        with torch.no_grad():
            max_next_q = self.target_net(ns).max(1, keepdim=True)[0]
            target_q = r + GAMMA * (1 - d) * max_next_q

        loss = nn.MSELoss()(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

# =========================
# Training Loop
# =========================
def train():
    env = gym.make("LunarLander-v3")

    agent = Agent()
    best_reward = -float("inf")

    os.makedirs("models", exist_ok=True)

    for ep in range(EPISODES):
        state, _ = env.reset()
        total_reward = 0

        for t in range(1000):
            action = agent.select_action(state)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            reward = np.clip(reward, -1, 1)
            agent.buffer.add(state, action, reward, next_state, done)
            agent.train()

            state = next_state
            total_reward += reward

            if done:
                break

        # Decay epsilon
        agent.epsilon = max(EPS_END, agent.epsilon * EPS_DECAY)

        # Update target network
        if ep % TARGET_UPDATE == 0:
            agent.update_target()

        print(f"Episode {ep} | Reward: {total_reward:.2f} | Epsilon: {agent.epsilon:.3f}")

        # Save best model
        if total_reward > best_reward:
            best_reward = total_reward
            torch.save(agent.q_net.state_dict(), "models/best_model.pth")

    # Final save
    torch.save(agent.q_net.state_dict(), "models/final_model.pth")

    env.close()

if __name__ == "__main__":
    train()
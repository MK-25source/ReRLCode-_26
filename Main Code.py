import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

# 1. Neural Network Setup (Dimaag)
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# 2. Environment aur Settings
env = gym.make("CartPole-v1")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

model = DQN(state_dim, action_dim)
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()
memory = deque(maxlen=2000) # Past experiences yaad rakhne ke liye

gamma = 0.99
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
batch_size = 32
episodes = 500

print("Training shuru ho rahi hai...")

# 3. Main Training Loop
for episode in range(episodes):
    state, _ = env.reset()
    state = torch.tensor(state, dtype=torch.float32)
    total_reward = 0
    done = False

    while not done:
        # Explore vs Exploit
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = torch.argmax(model(state)).item()

        # Action lo
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        next_state = torch.tensor(next_state, dtype=torch.float32)

        # Memory mein save karo
        memory.append((state, action, reward, next_state, done))
        state = next_state
        total_reward += reward

        # AI ko train karo (Experience Replay)
        if len(memory) >= batch_size:
            batch = random.sample(memory, batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)

            states = torch.stack(states)
            actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
            rewards = torch.tensor(rewards, dtype=torch.float32)
            next_states = torch.stack(next_states)
            dones = torch.tensor(dones, dtype=torch.float32)

            current_q = model(states).gather(1, actions).squeeze()

            with torch.no_grad():
                max_next_q = model(next_states).max(1)[0]
                target_q = rewards + gamma * max_next_q * (1 - dones)

            loss = loss_fn(current_q, target_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Epsilon kam karo taaki AI ab khud khele
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # Har 50 episode baad update do
    if (episode + 1) % 50 == 0:
        print(f"Episode: {episode+1}, Score (Reward): {total_reward}, Epsilon: {epsilon:.2f}")

print("Training khatam! AI khelna seekh gaya.")
env.close()
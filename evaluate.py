import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Environment Specs
# =========================
STATE_DIM = 8
ACTION_DIM = 4

# =========================
# DQN Model (same as training)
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
# Load Model
# =========================
def load_model(path="models/best_model.pth"):
    model = DQN().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

# =========================
# Evaluation Loop
# =========================
def evaluate(episodes=20):
    env = gym.make("LunarLander-v3", render_mode=None)

    model = load_model()

    total_rewards = []

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

            with torch.no_grad():
                action = model(state_tensor).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state = next_state
            total_reward += reward

        total_rewards.append(total_reward)
        print(f"Episode {ep+1} | Reward: {total_reward:.2f}")

    avg_reward = np.mean(total_rewards)
    print("\n==========================")
    print(f"Average Reward: {avg_reward:.2f}")
    print("==========================")

    env.close()

if __name__ == "__main__":
    evaluate()
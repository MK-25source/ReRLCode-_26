"""
CartPole-v1 — Deep Q-Network (DQN)
====================================
A clean, self-contained DQN implementation.

Run:
    python cartpole_dqn.py            # train + plot
    python cartpole_dqn.py --eval     # watch saved model balance pole
"""

import argparse
import random
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────
#  Hyperparameters
# ─────────────────────────────────────────────
SEED         = 42
MAX_EPISODES = 600
MAX_STEPS    = 500          # CartPole-v1 max steps per episode
GAMMA        = 0.99         # discount factor
LR           = 1e-3         # learning rate
BATCH_SIZE   = 64
BUFFER_SIZE  = 50_000       # replay buffer capacity
TARGET_UPDATE= 10           # hard-update target net every N episodes
EPSILON_START= 1.0
EPSILON_END  = 0.01
EPSILON_DECAY= 0.995
SOLVE_SCORE  = 475          # avg reward over 100 eps to be "solved"
MODEL_PATH   = "cartpole_dqn.pth"

# ─────────────────────────────────────────────
#  Q-Network
# ─────────────────────────────────────────────
class QNetwork(nn.Module):
    """Simple 3-layer MLP: state(4) → Q-values(2)."""
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# ─────────────────────────────────────────────
#  Replay Buffer
# ─────────────────────────────────────────────
class ReplayBuffer:
    """Stores (s, a, r, s', done) transitions and samples mini-batches."""
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)

# ─────────────────────────────────────────────
#  DQN Agent
# ─────────────────────────────────────────────
class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, device: torch.device):
        self.action_dim = action_dim
        self.device     = device
        self.epsilon    = EPSILON_START

        self.policy_net = QNetwork(state_dim, action_dim).to(device)
        self.target_net = QNetwork(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.buffer    = ReplayBuffer(BUFFER_SIZE)
        self.loss_fn   = nn.MSELoss()

    # ── Action selection ──────────────────────
    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)   # explore
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.policy_net(state_t).argmax().item()  # exploit

    # ── Learning step ─────────────────────────
    def learn(self) -> float | None:
        if len(self.buffer) < BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(BATCH_SIZE)

        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Current Q-values for taken actions
        current_q = self.policy_net(states_t).gather(1, actions_t)

        # Target Q-values (Bellman equation)
        with torch.no_grad():
            next_q  = self.target_net(next_states_t).max(1, keepdim=True)[0]
            target_q = rewards_t + GAMMA * next_q * (1 - dones_t)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    # ── Target network update ─────────────────
    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    # ── Epsilon decay ─────────────────────────
    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    def save(self, path: str):
        torch.save(self.policy_net.state_dict(), path)
        print(f"  ✓ Model saved → {path}")

    def load(self, path: str):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.policy_net.eval()

# ─────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────
def train():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*50}")
    print(f"  CartPole-v1  |  DQN  |  Device: {device}")
    print(f"{'='*50}\n")

    env = gym.make("CartPole-v1")
    state_dim  = env.observation_space.shape[0]   # 4
    action_dim = env.action_space.n               # 2

    agent   = DQNAgent(state_dim, action_dim, device)
    rewards = []
    losses  = []
    epsilons= []
    rolling = []

    solved_episode = None

    for ep in range(1, MAX_EPISODES + 1):
        state, _ = env.reset(seed=SEED + ep)
        total_reward = 0
        ep_loss = []

        for _ in range(MAX_STEPS):
            action      = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done        = terminated or truncated

            agent.buffer.push(state, action, reward, next_state, done)
            loss = agent.learn()
            if loss is not None:
                ep_loss.append(loss)

            state        = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        if ep % TARGET_UPDATE == 0:
            agent.update_target()

        rewards.append(total_reward)
        mean_loss = float(np.mean(ep_loss)) if ep_loss else 0.0
        losses.append(mean_loss)
        epsilons.append(agent.epsilon)

        avg = float(np.mean(rewards[-100:]))
        rolling.append(avg)

        # Console output every 10 episodes
        if ep % 10 == 0:
            status = "✅ SOLVED!" if avg >= SOLVE_SCORE else ""
            print(f"  Ep {ep:4d} | Reward: {total_reward:6.1f} | "
                  f"Avg(100): {avg:6.1f} | ε: {agent.epsilon:.3f} | "
                  f"Loss: {mean_loss:.4f}  {status}")

        # Solved?
        if avg >= SOLVE_SCORE and solved_episode is None:
            solved_episode = ep
            print(f"\n  🎉 SOLVED at episode {ep}!  Avg reward = {avg:.1f}\n")
            agent.save(MODEL_PATH)

    env.close()

    if solved_episode is None:
        print("\n  Training finished (not fully solved — try more episodes).")
        agent.save(MODEL_PATH)

    plot_results(rewards, rolling, losses, epsilons, solved_episode)

# ─────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────
def plot_results(rewards, rolling, losses, epsilons, solved_ep):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("CartPole-v1 — DQN Training Results", fontsize=16,
                 fontweight="bold", color="white", y=1.01)

    episodes = range(1, len(rewards) + 1)
    NEON_BLUE  = "#4FC3F7"
    NEON_GREEN = "#69F0AE"
    NEON_ORANGE= "#FFB74D"
    NEON_PINK  = "#F48FB1"
    GRID_COLOR = "#2a2a3e"

    # ── 1. Episode Rewards ──────────────────
    ax = axes[0, 0]
    ax.fill_between(episodes, rewards, alpha=0.15, color=NEON_BLUE)
    ax.plot(episodes, rewards, color=NEON_BLUE, linewidth=0.8, alpha=0.7, label="Episode Reward")
    ax.plot(episodes, rolling, color=NEON_GREEN, linewidth=2.0, label="Avg (100 eps)")
    ax.axhline(SOLVE_SCORE, color=NEON_ORANGE, linestyle="--", linewidth=1.2, label=f"Solve threshold ({SOLVE_SCORE})")
    if solved_ep:
        ax.axvline(solved_ep, color=NEON_PINK, linestyle=":", linewidth=1.5, label=f"Solved @ ep {solved_ep}")
    ax.set_title("Episode Rewards", color="white")
    ax.set_xlabel("Episode", color="#aaa")
    ax.set_ylabel("Reward", color="#aaa")
    ax.legend(fontsize=8)
    ax.grid(color=GRID_COLOR, linewidth=0.5)
    ax.set_facecolor("#0d0d1a")

    # ── 2. Rolling Average ──────────────────
    ax = axes[0, 1]
    ax.fill_between(episodes, rolling, alpha=0.2, color=NEON_GREEN)
    ax.plot(episodes, rolling, color=NEON_GREEN, linewidth=2)
    ax.axhline(SOLVE_SCORE, color=NEON_ORANGE, linestyle="--", linewidth=1.2)
    ax.set_title("100-Episode Rolling Average", color="white")
    ax.set_xlabel("Episode", color="#aaa")
    ax.set_ylabel("Avg Reward", color="#aaa")
    ax.grid(color=GRID_COLOR, linewidth=0.5)
    ax.set_facecolor("#0d0d1a")

    # ── 3. Epsilon Decay ────────────────────
    ax = axes[1, 0]
    ax.fill_between(episodes, epsilons, alpha=0.15, color=NEON_PINK)
    ax.plot(episodes, epsilons, color=NEON_PINK, linewidth=2)
    ax.set_title("Epsilon Decay (Exploration → Exploitation)", color="white")
    ax.set_xlabel("Episode", color="#aaa")
    ax.set_ylabel("Epsilon", color="#aaa")
    ax.grid(color=GRID_COLOR, linewidth=0.5)
    ax.set_facecolor("#0d0d1a")

    # ── 4. Training Loss ────────────────────
    ax = axes[1, 1]
    ax.fill_between(episodes, losses, alpha=0.15, color=NEON_ORANGE)
    ax.plot(episodes, losses, color=NEON_ORANGE, linewidth=0.8, alpha=0.8)
    ax.set_title("Training Loss (MSE)", color="white")
    ax.set_xlabel("Episode", color="#aaa")
    ax.set_ylabel("Loss", color="#aaa")
    ax.grid(color=GRID_COLOR, linewidth=0.5)
    ax.set_facecolor("#0d0d1a")

    fig.patch.set_facecolor("#0d0d1a")
    plt.tight_layout()

    out = "training_results.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n  📊 Plot saved → {out}")
    plt.show()

# ─────────────────────────────────────────────
#  Evaluation — watch the trained agent
# ─────────────────────────────────────────────
def evaluate(n_episodes: int = 5):
    if not os.path.exists(MODEL_PATH):
        print(f"  ✗ No saved model found at '{MODEL_PATH}'. Train first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env    = gym.make("CartPole-v1", render_mode="human")
    agent  = DQNAgent(env.observation_space.shape[0], env.action_space.n, device)
    agent.load(MODEL_PATH)
    agent.epsilon = 0.0   # pure exploitation

    print(f"\n  🎬 Evaluating saved model for {n_episodes} episodes...\n")
    for ep in range(1, n_episodes + 1):
        state, _ = env.reset()
        total    = 0
        for _ in range(MAX_STEPS):
            action              = agent.select_action(state)
            state, reward, term, trunc, _ = env.step(action)
            total              += reward
            if term or trunc:
                break
        print(f"  Episode {ep}: Reward = {total:.0f}")

    env.close()

# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CartPole DQN")
    parser.add_argument("--eval", action="store_true",
                        help="Load saved model and render evaluation")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of eval episodes (default: 5)")
    args = parser.parse_args()

    if args.eval:
        evaluate(args.episodes)
    else:
        train()

"""
=============================================================
  Deep Q-Network (DQN) on CartPole-v1
  Single-file, lab-submission ready, viva-proof.

  Author  : Generated for Sai Siddardha (23BAI11068)
  Course  : Reinforcement Learning Lab — VIT Bhopal
  Algo    : DQN  (Experience Replay + Target Network)
  Env     : CartPole-v1  (OpenAI Gymnasium)
=============================================================
"""

# ─────────────────────────────────────────────────────────────
# 1. IMPORTS
# ─────────────────────────────────────────────────────────────
import random
import collections
import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless backend — safe on all machines
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
import torch.optim as optim

# Try gymnasium first; fall back to legacy gym
try:
    import gymnasium as gym

    GYM_MAKE_KWARGS = {"render_mode": None}
except ImportError:
    import gym

    GYM_MAKE_KWARGS = {}

# ─────────────────────────────────────────────────────────────
# 2. REPRODUCIBILITY — set seeds everywhere
# ─────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ─────────────────────────────────────────────────────────────
# 3. HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────
ENV_NAME = "CartPole-v1"
EPISODES = 500  # total training episodes
MAX_STEPS = 500  # CartPole-v1 horizon

# DQN core
GAMMA = 0.99  # discount factor
LR = 1e-3  # Adam learning rate
BATCH_SIZE = 64  # mini-batch from replay buffer
BUFFER_SIZE = 10_000  # experience replay capacity
TARGET_UPDATE = 10  # sync target net every N episodes
MIN_BUFFER = 500  # start learning only after this many transitions

# Exploration — epsilon-greedy with linear decay
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.995  # multiplicative per episode

# Evaluation
EVAL_EPISODES = 20  # episodes for post-training evaluation

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")


# ─────────────────────────────────────────────────────────────
# 4. NEURAL NETWORK — Q-function approximator
#    Input  : state  (4 features for CartPole)
#    Output : Q(s,a) for every action (2 actions)
# ─────────────────────────────────────────────────────────────
class QNetwork(nn.Module):
    """
    3-layer MLP.
    Architecture: 4 → 128 → 128 → 2
    Activation  : ReLU (hidden layers only)
    """

    def __init__(self, state_dim: int, action_dim: int):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────
# 5. EXPERIENCE REPLAY BUFFER
#    Stores (s, a, r, s', done) transitions
#    Breaks temporal correlations → stabilises training
# ─────────────────────────────────────────────────────────────
Transition = collections.namedtuple(
    "Transition", ["state", "action", "reward", "next_state", "done"]
)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, *args):
        """Store one transition."""
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int):
        """Random mini-batch of transitions."""
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


# ─────────────────────────────────────────────────────────────
# 6. DQN AGENT
#    - Online network  : trained every step
#    - Target network  : frozen copy, updated every TARGET_UPDATE episodes
#    - Loss            : MSE( Q_online(s,a),  r + γ·max_a' Q_target(s',a') )
# ─────────────────────────────────────────────────────────────
class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int):
        self.action_dim = action_dim

        # Two identical networks
        self.q_online = QNetwork(state_dim, action_dim).to(DEVICE)
        self.q_target = QNetwork(state_dim, action_dim).to(DEVICE)
        self.q_target.load_state_dict(self.q_online.state_dict())
        self.q_target.eval()  # target never backpropagates

        self.optimizer = optim.Adam(self.q_online.parameters(), lr=LR)
        self.criterion = nn.MSELoss()
        self.buffer = ReplayBuffer(BUFFER_SIZE)
        self.epsilon = EPS_START

    # ── Action selection (ε-greedy) ──────────────────────────
    def select_action(self, state: np.ndarray) -> int:
        """
        With probability ε  → random action  (exploration)
        With probability 1-ε → argmax Q(s,·)  (exploitation)
        """
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            q_vals = self.q_online(state_t)
        return int(q_vals.argmax(dim=1).item())

    # ── Store experience ─────────────────────────────────────
    def store(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    # ── One gradient update ──────────────────────────────────
    def learn(self) -> float:
        """
        Sample a mini-batch and update Q_online via Bellman target.
        Returns the scalar loss for logging.
        """
        if len(self.buffer) < MIN_BUFFER:
            return 0.0

        batch = self.buffer.sample(BATCH_SIZE)

        # Unpack and convert to tensors
        states = torch.FloatTensor(np.array([t.state for t in batch])).to(DEVICE)
        actions = (
            torch.LongTensor(np.array([t.action for t in batch]))
            .unsqueeze(1)
            .to(DEVICE)
        )
        rewards = (
            torch.FloatTensor(np.array([t.reward for t in batch]))
            .unsqueeze(1)
            .to(DEVICE)
        )
        next_states = torch.FloatTensor(np.array([t.next_state for t in batch])).to(
            DEVICE
        )
        dones = (
            torch.FloatTensor(np.array([t.done for t in batch])).unsqueeze(1).to(DEVICE)
        )

        # Current Q-values for chosen actions
        current_q = self.q_online(states).gather(1, actions)

        # Target Q-values  (Bellman equation)
        with torch.no_grad():
            max_next_q = self.q_target(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + GAMMA * max_next_q * (1.0 - dones)

        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping — prevents exploding gradients
        nn.utils.clip_grad_norm_(self.q_online.parameters(), max_norm=10.0)
        self.optimizer.step()

        return loss.item()

    # ── Sync target network ──────────────────────────────────
    def update_target(self):
        self.q_target.load_state_dict(self.q_online.state_dict())

    # ── Decay epsilon ────────────────────────────────────────
    def decay_epsilon(self):
        self.epsilon = max(EPS_END, self.epsilon * EPS_DECAY)

    # ── Save model weights ───────────────────────────────────
    def save(self, path: str = "dqn_cartpole.pth"):
        torch.save(self.q_online.state_dict(), path)
        print(f"[INFO] Model saved → {path}")

    # ── Load model weights ───────────────────────────────────
    def load(self, path: str = "dqn_cartpole.pth"):
        self.q_online.load_state_dict(torch.load(path, map_location=DEVICE))
        self.q_target.load_state_dict(self.q_online.state_dict())
        print(f"[INFO] Model loaded ← {path}")


# ─────────────────────────────────────────────────────────────
# 7. ENVIRONMENT HELPER — handles both gym & gymnasium APIs
# ─────────────────────────────────────────────────────────────
def make_env(name: str):
    try:
        env = gym.make(name, render_mode=None)
    except TypeError:
        env = gym.make(name)
    env.action_space.seed(SEED)
    return env


def env_reset(env):
    """Returns only the state array regardless of gym version."""
    result = env.reset(seed=SEED) if hasattr(env, "reset") else env.reset()
    return result[0] if isinstance(result, tuple) else result


def env_step(env, action):
    """Returns (state, reward, done, info) regardless of gym version."""
    result = env.step(action)
    if len(result) == 5:  # gymnasium returns (s, r, terminated, truncated, info)
        s, r, terminated, truncated, info = result
        done = terminated or truncated
        return s, r, done, info
    else:  # legacy gym returns (s, r, done, info)
        return result


# ─────────────────────────────────────────────────────────────
# 8. TRAINING LOOP
# ─────────────────────────────────────────────────────────────
def train(agent: DQNAgent, env) -> tuple:
    """
    Runs EPISODES of training.
    Returns:
        episode_rewards  : list of total reward per episode
        episode_losses   : list of mean loss per episode
        epsilons         : epsilon value at each episode end
    """
    episode_rewards = []
    episode_losses = []
    epsilons = []

    for ep in range(1, EPISODES + 1):
        state = env_reset(env)
        ep_reward = 0.0
        ep_losses = []

        for _ in range(MAX_STEPS):
            # Choose action
            action = agent.select_action(state)

            # Step environment
            next_state, reward, done, _ = env_step(env, action)

            # Store transition
            agent.store(state, action, reward, next_state, float(done))

            # Gradient update
            loss = agent.learn()
            if loss > 0:
                ep_losses.append(loss)

            ep_reward += reward
            state = next_state

            if done:
                break

        # Decay exploration
        agent.decay_epsilon()

        # Sync target network
        if ep % TARGET_UPDATE == 0:
            agent.update_target()

        episode_rewards.append(ep_reward)
        episode_losses.append(np.mean(ep_losses) if ep_losses else 0.0)
        epsilons.append(agent.epsilon)

        # Console logging every 50 episodes
        if ep % 50 == 0:
            avg_100 = np.mean(episode_rewards[-100:])
            print(
                f"  Ep {ep:4d}/{EPISODES} | "
                f"Reward: {ep_reward:6.1f} | "
                f"Avg-100: {avg_100:6.2f} | "
                f"ε: {agent.epsilon:.4f} | "
                f"Loss: {episode_losses[-1]:.5f}"
            )

    return episode_rewards, episode_losses, epsilons


# ─────────────────────────────────────────────────────────────
# 9. EVALUATION PHASE
#    ε = 0  →  pure greedy policy
# ─────────────────────────────────────────────────────────────
def evaluate(agent: DQNAgent, env) -> list:
    """Run EVAL_EPISODES with greedy policy; return rewards."""
    saved_eps = agent.epsilon
    agent.epsilon = 0.0  # no exploration during eval
    eval_rewards = []

    for _ in range(EVAL_EPISODES):
        state = env_reset(env)
        ep_reward = 0.0
        for _ in range(MAX_STEPS):
            action = agent.select_action(state)
            state, reward, done, _ = env_step(env, action)
            ep_reward += reward
            if done:
                break
        eval_rewards.append(ep_reward)

    agent.epsilon = saved_eps  # restore
    return eval_rewards


# ─────────────────────────────────────────────────────────────
# 10. VISUALISATION — 3-panel plot
# ─────────────────────────────────────────────────────────────
def plot_results(
    episode_rewards: list,
    episode_losses: list,
    epsilons: list,
    eval_rewards: list,
    save_path: str = "dqn_cartpole_results.png",
):
    """
    Panel 1 : Episode reward  + 100-episode rolling mean
    Panel 2 : Training loss per episode
    Panel 3 : Epsilon decay curve
    """

    # ── smoothing helper ──
    def rolling_mean(arr, window=100):
        out = []
        for i in range(len(arr)):
            start = max(0, i - window + 1)
            out.append(np.mean(arr[start : i + 1]))
        return out

    episodes = range(1, EPISODES + 1)
    smoothed = rolling_mean(episode_rewards)

    fig, axes = plt.subplots(3, 1, figsize=(12, 14), facecolor="#0d1117")
    fig.suptitle(
        "DQN — CartPole-v1  |  Training Dashboard",
        fontsize=16,
        fontweight="bold",
        color="#e6edf3",
        y=0.98,
    )

    panel_bg = "#161b22"
    grid_col = "#21262d"
    raw_col = "#58a6ff"
    smooth_col = "#f78166"
    loss_col = "#3fb950"
    eps_col = "#d2a8ff"
    text_col = "#c9d1d9"

    # ── Panel 1: Rewards ─────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor(panel_bg)
    ax1.plot(
        episodes,
        episode_rewards,
        color=raw_col,
        alpha=0.35,
        linewidth=0.8,
        label="Episode reward",
    )
    ax1.plot(
        episodes, smoothed, color=smooth_col, linewidth=2.2, label="100-ep rolling mean"
    )
    ax1.axhline(
        y=np.max(smoothed), color=smooth_col, linestyle="--", alpha=0.5, linewidth=1
    )
    ax1.set_ylabel("Total Reward", color=text_col, fontsize=11)
    ax1.set_title("Episode Reward", color=text_col, fontsize=12, pad=8)
    ax1.tick_params(colors=text_col)
    ax1.spines[:].set_color(grid_col)
    ax1.grid(color=grid_col, linestyle="--", linewidth=0.6)
    legend = ax1.legend(
        facecolor=panel_bg, edgecolor=grid_col, labelcolor=text_col, fontsize=9
    )

    # Annotate peak performance
    peak_ep = int(np.argmax(smoothed)) + 1
    peak_val = np.max(smoothed)
    ax1.annotate(
        f"Peak avg: {peak_val:.1f}",
        xy=(peak_ep, peak_val),
        xytext=(peak_ep + 20, peak_val - 30),
        arrowprops=dict(arrowstyle="->", color=smooth_col, lw=1.2),
        color=smooth_col,
        fontsize=9,
    )

    # ── Panel 2: Loss ────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor(panel_bg)
    ax2.plot(episodes, episode_losses, color=loss_col, linewidth=1.0, alpha=0.75)
    ax2.set_ylabel("MSE Loss", color=text_col, fontsize=11)
    ax2.set_title("Training Loss (MSE)", color=text_col, fontsize=12, pad=8)
    ax2.tick_params(colors=text_col)
    ax2.spines[:].set_color(grid_col)
    ax2.grid(color=grid_col, linestyle="--", linewidth=0.6)

    # ── Panel 3: Epsilon ─────────────────────────────────────
    ax3 = axes[2]
    ax3.set_facecolor(panel_bg)
    ax3.plot(episodes, epsilons, color=eps_col, linewidth=1.8)
    ax3.fill_between(episodes, epsilons, alpha=0.15, color=eps_col)
    ax3.set_xlabel("Episode", color=text_col, fontsize=11)
    ax3.set_ylabel("Epsilon (ε)", color=text_col, fontsize=11)
    ax3.set_title("Exploration Rate Decay", color=text_col, fontsize=12, pad=8)
    ax3.tick_params(colors=text_col)
    ax3.spines[:].set_color(grid_col)
    ax3.grid(color=grid_col, linestyle="--", linewidth=0.6)

    # Eval summary box inside panel 3
    eval_mean = np.mean(eval_rewards)
    eval_max = np.max(eval_rewards)
    eval_min = np.min(eval_rewards)
    summary = (
        f"Evaluation ({EVAL_EPISODES} eps)\n"
        f"Mean: {eval_mean:.1f}   Max: {eval_max:.1f}   Min: {eval_min:.1f}"
    )
    ax3.text(
        0.98,
        0.95,
        summary,
        transform=ax3.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=text_col,
        bbox=dict(
            boxstyle="round,pad=0.4", facecolor="#1f2937", edgecolor=eps_col, alpha=0.9
        ),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"[INFO] Plot saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────
# 11. MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  DQN on CartPole-v1")
    print(f"  Episodes : {EPISODES}  |  γ={GAMMA}  |  LR={LR}")
    print(f"  Batch    : {BATCH_SIZE}  |  Buffer: {BUFFER_SIZE}")
    print("=" * 60)

    # ── Environment ──────────────────────────────────────────
    env = make_env(ENV_NAME)
    state_dim = env.observation_space.shape[0]  # 4 for CartPole
    action_dim = env.action_space.n  # 2 for CartPole
    print(
        f"[INFO] Env: {ENV_NAME}  |  State dim: {state_dim}  |  Actions: {action_dim}"
    )

    # ── Agent ────────────────────────────────────────────────
    agent = DQNAgent(state_dim, action_dim)

    # ── Training ─────────────────────────────────────────────
    print("\n[PHASE 1] Training ...")
    ep_rewards, ep_losses, epsilons = train(agent, env)

    # ── Summary stats ────────────────────────────────────────
    print("\n" + "─" * 60)
    print(f"  Training complete!")
    print(f"  Final 100-ep average reward : {np.mean(ep_rewards[-100:]):.2f}")
    print(
        f"  Best  100-ep average reward : {np.max([np.mean(ep_rewards[max(0, i - 99) : i + 1]) for i in range(EPISODES)]):.2f}"
    )
    print(f"  Final epsilon               : {agent.epsilon:.4f}")

    # ── Evaluation ───────────────────────────────────────────
    print("\n[PHASE 2] Evaluating greedy policy ...")
    eval_rewards = evaluate(agent, env)
    print(f"  Eval over {EVAL_EPISODES} episodes:")
    print(f"    Mean reward : {np.mean(eval_rewards):.2f}")
    print(f"    Max  reward : {np.max(eval_rewards):.2f}")
    print(f"    Min  reward : {np.min(eval_rewards):.2f}")
    print(f"    Std  reward : {np.std(eval_rewards):.2f}")

    # ── Save model ───────────────────────────────────────────
    agent.save("dqn_cartpole.pth")

    # ── Plot ─────────────────────────────────────────────────
    print("\n[PHASE 3] Generating plots ...")
    plot_results(ep_rewards, ep_losses, epsilons, eval_rewards)

    print("\n[DONE] All outputs saved.")
    print("=" * 60)

    env.close()


if __name__ == "__main__":
    main()

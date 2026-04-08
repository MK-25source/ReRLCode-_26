"""
Evaluation & comparison script.

Runs trained RL agent and fixed-time baseline over the same traffic scenario
and generates comparison plots.

Usage:
    python evaluate.py --agent dqn --traffic medium
    python evaluate.py --agent qlearning --traffic high
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

from traffic_env import TrafficEnv
from fixed_time_controller import FixedTimeController


# ── Colours & style ──────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#334155",
    "grid.alpha": 0.6,
    "legend.facecolor": "#1e293b",
    "legend.edgecolor": "#475569",
    "font.size": 11,
})

ACCENT  = "#38bdf8"   # sky-400
ACCENT2 = "#f472b6"   # pink-400
ACCENT3 = "#34d399"   # emerald-400
ACCENT4 = "#fbbf24"   # amber-400


def smooth(data, window=20):
    """Simple moving average."""
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


# ── Run one evaluation episode ───────────────────────────────────────
def run_episode(env, controller, training=False):
    state, _ = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        action = controller.select_action(state, training=training)
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
    return total_reward, info


# ── Plot helpers ─────────────────────────────────────────────────────
def plot_training_curves(metrics: dict, agent_name: str, plots_dir: Path):
    """Plot reward, waiting time, and queue length curves from training."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Reward
    axes[0].plot(metrics["rewards"], alpha=0.25, color=ACCENT)
    axes[0].plot(smooth(metrics["rewards"]), color=ACCENT, linewidth=2)
    axes[0].set_title("Total Reward per Episode", fontweight="bold")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")
    axes[0].grid(True)

    # Avg waiting time
    axes[1].plot(metrics["avg_wait"], alpha=0.25, color=ACCENT2)
    axes[1].plot(smooth(metrics["avg_wait"]), color=ACCENT2, linewidth=2)
    axes[1].set_title("Avg Waiting Time per Episode", fontweight="bold")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Waiting Time")
    axes[1].grid(True)

    # Avg queue length
    axes[2].plot(metrics["avg_queue"], alpha=0.25, color=ACCENT3)
    axes[2].plot(smooth(metrics["avg_queue"]), color=ACCENT3, linewidth=2)
    axes[2].set_title("Avg Queue Length per Episode", fontweight="bold")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Queue Length")
    axes[2].grid(True)

    fig.suptitle(f"{agent_name.upper()} Training Curves", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = plots_dir / f"{agent_name}_training_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved {path}")


def plot_comparison(rl_info: dict, fixed_info: dict, agent_name: str, plots_dir: Path):
    """Bar chart comparing RL vs fixed-time."""
    labels = ["Avg Waiting Time", "Avg Queue Length", "Throughput"]
    rl_vals = [rl_info["avg_wait"], rl_info["avg_queue"], rl_info["vehicles_cleared"]]
    fixed_vals = [fixed_info["avg_wait"], fixed_info["avg_queue"], fixed_info["vehicles_cleared"]]

    x = np.arange(len(labels))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, rl_vals, width, label=f"RL ({agent_name.upper()})",
                   color=ACCENT, edgecolor="#0ea5e9", linewidth=1.2)
    bars2 = ax.bar(x + width / 2, fixed_vals, width, label="Fixed-Time",
                   color=ACCENT2, edgecolor="#ec4899", linewidth=1.2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("RL Agent vs Fixed-Time Controller", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y")

    # Value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9, color=ACCENT)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9, color=ACCENT2)

    fig.tight_layout()
    path = plots_dir / f"{agent_name}_vs_fixed_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved {path}")


def plot_multi_traffic(agent_name: str, results_dir: Path, plots_dir: Path):
    """Run RL and fixed across low/medium/high traffic and compare."""
    profiles = ["low", "medium", "high"]
    rl_waits, fixed_waits = [], []
    rl_queues, fixed_queues = [], []
    rl_throughs, fixed_throughs = [], []

    for profile in profiles:
        env = TrafficEnv(traffic_profile=profile, seed=123)

        # Load RL agent
        agent = _load_agent(agent_name, results_dir)
        _, rl_info = run_episode(env, agent, training=False)

        # Fixed time
        env.reset(seed=123)
        ftc = FixedTimeController()
        _, ft_info = run_episode(env, ftc)

        rl_waits.append(rl_info["avg_wait"])
        fixed_waits.append(ft_info["avg_wait"])
        rl_queues.append(rl_info["avg_queue"])
        fixed_queues.append(ft_info["avg_queue"])
        rl_throughs.append(rl_info["vehicles_cleared"])
        fixed_throughs.append(ft_info["vehicles_cleared"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    x = np.arange(len(profiles))
    w = 0.32

    # Waiting time
    axes[0].bar(x - w / 2, rl_waits, w, label="RL", color=ACCENT)
    axes[0].bar(x + w / 2, fixed_waits, w, label="Fixed", color=ACCENT2)
    axes[0].set_xticks(x); axes[0].set_xticklabels(profiles)
    axes[0].set_title("Avg Waiting Time", fontweight="bold"); axes[0].legend(); axes[0].grid(True, axis="y")

    # Queue length
    axes[1].bar(x - w / 2, rl_queues, w, label="RL", color=ACCENT)
    axes[1].bar(x + w / 2, fixed_queues, w, label="Fixed", color=ACCENT2)
    axes[1].set_xticks(x); axes[1].set_xticklabels(profiles)
    axes[1].set_title("Avg Queue Length", fontweight="bold"); axes[1].legend(); axes[1].grid(True, axis="y")

    # Throughput
    axes[2].bar(x - w / 2, rl_throughs, w, label="RL", color=ACCENT3)
    axes[2].bar(x + w / 2, fixed_throughs, w, label="Fixed", color=ACCENT4)
    axes[2].set_xticks(x); axes[2].set_xticklabels(profiles)
    axes[2].set_title("Throughput", fontweight="bold"); axes[2].legend(); axes[2].grid(True, axis="y")

    fig.suptitle("Performance Across Traffic Levels", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = plots_dir / f"{agent_name}_multi_traffic.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved {path}")


def _load_agent(agent_name: str, results_dir: Path):
    """Load a trained agent."""
    if agent_name == "qlearning":
        from q_learning_agent import QLearningAgent
        agent = QLearningAgent()
        agent.load(results_dir / "qlearning_model.json")
        agent.epsilon = 0.0  # greedy at eval
        return agent
    else:
        from dqn_agent import DQNAgent
        agent = DQNAgent()
        agent.load(results_dir / "dqn_model.pt")
        agent.epsilon = 0.0
        return agent


def main():
    parser = argparse.ArgumentParser(description="Evaluate & compare traffic controllers")
    parser.add_argument("--agent", choices=["qlearning", "dqn"], default="dqn")
    parser.add_argument("--traffic", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results_dir = Path("results")
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1) Plot training curves from saved metrics
    metrics_path = results_dir / f"{args.agent}_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        print("\n📈  Generating training curves...")
        plot_training_curves(metrics, args.agent, plots_dir)
    else:
        print(f"⚠  No metrics file found at {metrics_path} — skip training curves.")

    # 2) Run single evaluation comparison
    print("\n🔄  Running evaluation episodes...")
    env = TrafficEnv(traffic_profile=args.traffic, seed=args.seed)

    agent = _load_agent(args.agent, results_dir)
    rl_reward, rl_info = run_episode(env, agent, training=False)

    env.reset(seed=args.seed)
    ftc = FixedTimeController()
    ft_reward, ft_info = run_episode(env, ftc)

    print(f"\n{'─'*55}")
    print(f"  {'Metric':<25} {'RL':>12} {'Fixed':>12}")
    print(f"{'─'*55}")
    print(f"  {'Avg Waiting Time':<25} {rl_info['avg_wait']:>12.2f} {ft_info['avg_wait']:>12.2f}")
    print(f"  {'Avg Queue Length':<25} {rl_info['avg_queue']:>12.2f} {ft_info['avg_queue']:>12.2f}")
    print(f"  {'Throughput':<25} {rl_info['vehicles_cleared']:>12.0f} {ft_info['vehicles_cleared']:>12.0f}")
    print(f"  {'Total Reward':<25} {rl_reward:>12.1f} {ft_reward:>12.1f}")
    print(f"{'─'*55}")

    # Improvement %
    if ft_info["avg_wait"] > 0:
        imp = (ft_info["avg_wait"] - rl_info["avg_wait"]) / ft_info["avg_wait"] * 100
        print(f"\n  🏆  RL reduces waiting time by {imp:.1f}% compared to fixed-time\n")

    plot_comparison(rl_info, ft_info, args.agent, plots_dir)

    # 3) Multi-traffic comparison
    print("\n📊  Generating multi-traffic comparison...")
    plot_multi_traffic(args.agent, results_dir, plots_dir)

    print(f"\n✅  All plots saved to {plots_dir}/")


if __name__ == "__main__":
    main()

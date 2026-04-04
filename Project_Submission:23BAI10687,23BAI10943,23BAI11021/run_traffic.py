"""
run_traffic.py — Full experiment: train DQN traffic agent, compare to baselines.

Usage:
    python run_traffic.py                 # full run, all comparisons
    python run_traffic.py --episodes 500  # fewer training episodes
    python run_traffic.py --no-plot       # skip matplotlib
    python run_traffic.py --rush-hour     # simulate rush-hour traffic pattern
"""

import argparse
import numpy as np
import json

from traffic_env import TrafficIntersectionEnv
from dqn_traffic import DQNTrafficAgent
from baselines import FixedTimeController, MaxPressureController, evaluate_controller


# ── Rush-hour arrival profile ─────────────────────────────────────────

NORMAL_RATES = {"N": 0.6, "S": 0.5, "E": 0.8, "W": 0.4}
RUSH_RATES   = {"N": 1.1, "S": 1.0, "E": 1.4, "W": 0.9}


def smooth(x, w=30):
    k = np.ones(w) / w
    return np.convolve(x, k, mode="valid") if len(x) >= w else np.array(x)


def print_banner(title):
    print("\n" + "━" * 62)
    print(f"  {title}")
    print("━" * 62)


# ── Training ──────────────────────────────────────────────────────────

def train_dqn(arrival_rates, n_episodes, seed=42):
    print_banner("Phase 1: Training DQN Traffic Controller")
    env = TrafficIntersectionEnv(arrival_rates=arrival_rates, max_steps=400, seed=seed)
    agent = DQNTrafficAgent(
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        hidden=[256, 256],
        lr=5e-4,
        gamma=0.97,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.997,
        batch_size=128,
        target_freq=200,
    )
    stats = agent.train(env, n_episodes=n_episodes, verbose=True, log_every=max(1, n_episodes // 8))
    return agent, stats


# ── Evaluation ────────────────────────────────────────────────────────

def compare_all(agent, arrival_rates, n_eval=50, seed=99):
    print_banner("Phase 2: Evaluation — DQN vs Baselines (50 episodes each)")
    env = TrafficIntersectionEnv(arrival_rates=arrival_rates, max_steps=400, seed=seed)

    results = {}
    results["DQN (ours)"]        = evaluate_controller(agent,                  env, n_eval, "DQN (ours)")
    results["Fixed-time (10s)"]  = evaluate_controller(FixedTimeController(10), env, n_eval, "Fixed-time (10s)")
    results["Fixed-time (5s)"]   = evaluate_controller(FixedTimeController(5),  env, n_eval, "Fixed-time (5s)")
    results["Max-pressure"]      = evaluate_controller(MaxPressureController(), env, n_eval, "Max-pressure")

    # Summary table
    print("\n  ┌─────────────────────────┬────────────┬─────────────┬──────────────┐")
    print("  │ Controller              │ Avg queue  │ Throughput  │ Improvement  │")
    print("  ├─────────────────────────┼────────────┼─────────────┼──────────────┤")
    baseline_q = results["Fixed-time (10s)"]["avg_queue"]
    for name, r in results.items():
        impr = (baseline_q - r["avg_queue"]) / baseline_q * 100
        print(f"  │ {name:23s} │ {r['avg_queue']:8.2f}   │ {r['avg_throughput']:9.0f}   │ {impr:+9.1f}%   │")
    print("  └─────────────────────────┴────────────┴─────────────┴──────────────┘")

    return results


# ── Live policy demo ──────────────────────────────────────────────────

def run_live_demo(agent, arrival_rates, n_steps=20):
    print_banner("Phase 3: Live Policy Demo (20 steps)")
    env = TrafficIntersectionEnv(arrival_rates=arrival_rates, max_steps=n_steps, seed=7)
    state = env.reset()
    agent.eps = 0.0   # pure greedy

    PHASE_LABEL = {0: "NS green  ", 1: "EW green  "}
    print(f"  {'Step':>4}  {'Phase':12}  {'N':>4}  {'S':>4}  {'E':>4}  {'W':>4}  {'TotalQ':>6}  {'Out':>4}  {'Reward':>8}")
    print("  " + "-" * 60)

    for t in range(1, n_steps + 1):
        action = agent.act(state, train=False)
        next_state, reward, done, info = env.step(action)
        q = info["queues"]
        print(
            f"  {t:4d}  {PHASE_LABEL[info['phase']]:12}  "
            f"{q[0]:4.0f}  {q[1]:4.0f}  {q[2]:4.0f}  {q[3]:4.0f}  "
            f"{info['total_queue']:6.0f}  {info['throughput']:4d}  {reward:+8.3f}"
        )
        state = next_state
        if done:
            break


# ── Plot ──────────────────────────────────────────────────────────────

def make_plots(stats, comparison):
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("  matplotlib not available — skipping plots")
        return

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("DQN Traffic Signal Controller — Training & Evaluation", fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    rewards = stats["rewards"]
    queues  = stats["avg_queues"]
    tps     = stats["throughputs"]
    losses  = stats.get("losses", [])

    def _plot(ax, data, label, color, ylabel, title):
        eps = np.arange(1, len(data) + 1)
        ax.plot(eps, data, alpha=0.2, color=color, lw=0.8)
        sm = smooth(data, 30)
        ax.plot(np.arange(len(data) - len(sm) + 1, len(data) + 1), sm, color=color, lw=2)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    _plot(fig.add_subplot(gs[0, 0]), rewards, "reward",    "#534AB7", "Total reward",   "Episode reward")
    _plot(fig.add_subplot(gs[0, 1]), queues,  "queue",     "#D85A30", "Avg total queue","Avg queue length")
    _plot(fig.add_subplot(gs[0, 2]), tps,     "throughput","#1D9E75", "Vehicles/ep",    "Throughput")

    # Comparison bar chart
    ax_cmp = fig.add_subplot(gs[1, 0:2])
    names  = list(comparison.keys())
    vals   = [comparison[n]["avg_queue"] for n in names]
    colors = ["#1D9E75" if "DQN" in n else "#B4B2A9" for n in names]
    bars = ax_cmp.bar(names, vals, color=colors, edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax_cmp.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax_cmp.set_title("Avg queue: DQN vs Baselines", fontsize=11)
    ax_cmp.set_ylabel("Avg total queue (vehicles)")
    ax_cmp.tick_params(axis='x', labelsize=8)
    ax_cmp.grid(True, alpha=0.3, axis="y")

    # Throughput comparison
    ax_tp = fig.add_subplot(gs[1, 2])
    tp_vals = [comparison[n]["avg_throughput"] for n in names]
    tp_colors = ["#534AB7" if "DQN" in n else "#B4B2A9" for n in names]
    ax_tp.bar(names, tp_vals, color=tp_colors, edgecolor="white", linewidth=0.5)
    ax_tp.set_title("Throughput: DQN vs Baselines", fontsize=11)
    ax_tp.set_ylabel("Vehicles discharged / ep")
    ax_tp.tick_params(axis='x', labelsize=8)
    ax_tp.grid(True, alpha=0.3, axis="y")

    plt.savefig("traffic_results.png", dpi=150, bbox_inches="tight")
    print("\n  Saved: traffic_results.png")
    plt.show()


# ── Entry point ───────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes",  type=int,  default=600)
    p.add_argument("--rush-hour", action="store_true")
    p.add_argument("--no-plot",   action="store_true")
    p.add_argument("--seed",      type=int,  default=42)
    args = p.parse_args()

    rates = RUSH_RATES if args.rush_hour else NORMAL_RATES
    label = "rush-hour" if args.rush_hour else "normal"
    print(f"\n  Traffic profile: {label}")
    print(f"  Arrival rates: { {k: f'{v:.1f} veh/step' for k, v in rates.items()} }")

    agent, stats   = train_dqn(rates, args.episodes, args.seed)
    comparison     = compare_all(agent, rates)
    run_live_demo(agent, rates)

    if not args.no_plot:
        make_plots(stats, comparison)

    # Save results
    with open("traffic_results.json", "w") as f:
        json.dump({
            "profile": label,
            "episodes": args.episodes,
            "comparison": comparison,
            "final_avg_queue":      float(np.mean(stats["avg_queues"][-50:])),
            "final_avg_throughput": float(np.mean(stats["throughputs"][-50:])),
        }, f, indent=2)
    print("\n  Saved: traffic_results.json")


if __name__ == "__main__":
    main()

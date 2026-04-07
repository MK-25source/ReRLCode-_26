from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .gridworld import GridWorld, GridWorldConfig
from .training import (
    TrainingConfig,
    evaluate_policy,
    train_q_learning,
    train_sarsa,
)


def moving_average(x: np.ndarray, window: int = 25) -> np.ndarray:
    if window <= 1:
        return x.copy()
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")


def convergence_episode(rewards: np.ndarray, threshold_ratio: float = 0.9, tail: int = 100) -> int:
    final_avg = np.mean(rewards[-tail:])
    threshold = threshold_ratio * final_avg
    smooth = moving_average(rewards, window=25)
    for i, v in enumerate(smooth):
        if v >= threshold:
            return i + 1
    return len(rewards)


def stability_metric(rewards: np.ndarray, tail: int = 100) -> float:
    return float(np.std(rewards[-tail:]))


def plot_learning_curves(results: Dict[str, Dict[str, np.ndarray]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for name, data in results.items():
        episodes = np.arange(1, len(data["rewards"]) + 1)
        axes[0].plot(episodes, moving_average(data["rewards"], 25), label=name)
        axes[1].plot(episodes, moving_average(data["steps"], 25), label=name)

    axes[0].set_title("Reward vs Episodes")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].legend()

    axes[1].set_title("Steps vs Episodes")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Steps to Termination")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_q_convergence(results: Dict[str, Dict[str, np.ndarray]], out_path: Path) -> None:
    plt.figure(figsize=(7, 4.5))
    for name, data in results.items():
        episodes = np.arange(1, len(data["q_deltas"]) + 1)
        plt.plot(episodes, moving_average(data["q_deltas"], 20), label=name)

    plt.title("Q-value Update Magnitude (Convergence Behavior)")
    plt.xlabel("Episode")
    plt.ylabel("Max |delta Q| per Episode")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_paths(env: GridWorld, q_path: List[Tuple[int, int]], s_path: List[Tuple[int, int]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    env.plot_grid(axes[0], path=q_path, title="Q-Learning Greedy Path")
    env.plot_grid(axes[1], path=s_path, title="SARSA Greedy Path")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def hyperparameter_sweep(
    algo_name: str,
    train_fn,
    base_env_cfg: GridWorldConfig,
    base_cfg: TrainingConfig,
) -> Dict[str, Dict[str, float]]:
    specs = {
        "alpha": [0.05, 0.2, 0.6],
        "gamma": [0.7, 0.9, 0.99],
        "epsilon_start": [0.2, 0.6, 1.0],
    }

    out: Dict[str, Dict[str, float]] = {}

    for param, values in specs.items():
        for value in values:
            env = GridWorld(base_env_cfg)
            cfg_dict = asdict(base_cfg)
            cfg_dict[param] = value
            cfg = TrainingConfig(**cfg_dict)

            result = train_fn(env, cfg)
            eval_stats = evaluate_policy(env, result.q_table, episodes=40, max_steps=cfg.max_steps)

            key = f"{param}={value}"
            out[key] = {
                "final_avg_reward": float(np.mean(result.rewards[-100:])),
                "convergence_episode": float(convergence_episode(result.rewards)),
                "stability_std_tail": float(stability_metric(result.rewards)),
                "eval_success_rate": eval_stats["success_rate"],
            }

    return {algo_name: out}


def plot_hyperparameter_impact(
    q_sweep: Dict[str, Dict[str, float]],
    s_sweep: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    groups = ["alpha", "gamma", "epsilon_start"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, group in zip(axes, groups):
        q_keys = sorted([k for k in q_sweep["Q-Learning"] if k.startswith(group)])
        s_keys = sorted([k for k in s_sweep["SARSA"] if k.startswith(group)])

        labels = [k.split("=")[1] for k in q_keys]
        q_vals = [q_sweep["Q-Learning"][k]["final_avg_reward"] for k in q_keys]
        s_vals = [s_sweep["SARSA"][k]["final_avg_reward"] for k in s_keys]

        x = np.arange(len(labels))
        width = 0.38
        ax.bar(x - width / 2, q_vals, width, label="Q-Learning")
        ax.bar(x + width / 2, s_vals, width, label="SARSA")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"Impact of {group}")
        ax.set_ylabel("Final Avg Reward")

    axes[0].legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_report_markdown(summary: Dict, out_path: Path) -> None:
    text = f"""# RL GridWorld Report: Q-Learning vs SARSA

## 1. Theory (Concise)
- **Q-Learning** is off-policy: it updates toward $\\max_a Q(s',a)$ regardless of behavior policy.
- **SARSA** is on-policy: it updates toward $Q(s', a')$ where $a'$ is chosen by the current epsilon-greedy policy.
- In risky environments, Q-Learning is often more optimistic/risk-seeking, while SARSA tends to learn safer policies under exploration.

## 2. Environment
- Grid size: {summary['environment']['rows']}x{summary['environment']['cols']}
- Start: {summary['environment']['start']}
- Goal: {summary['environment']['goal']}
- Obstacles: {summary['environment']['n_obstacles']}
- Traps: {summary['environment']['n_traps']}
- Step penalty: {summary['environment']['step_penalty']}
- Goal reward: {summary['environment']['goal_reward']}
- Trap terminal: {summary['environment']['trap_terminal']}
- Slip probability (stochastic bonus): {summary['environment']['slip_prob']}

## 3. Training Setup
- Episodes: {summary['training']['episodes']}
- Max steps/episode: {summary['training']['max_steps']}
- Baseline hyperparameters: $\\alpha={summary['training']['alpha']}$, $\\gamma={summary['training']['gamma']}$, $\\epsilon_0={summary['training']['epsilon_start']}$
- Epsilon decay: {summary['training']['epsilon_decay']} (min {summary['training']['epsilon_min']})

## 4. Baseline Results
### Q-Learning
- Convergence episode (reward threshold): {summary['baseline']['Q-Learning']['convergence_episode']}
- Stability (std of final rewards): {summary['baseline']['Q-Learning']['stability_std_tail']:.3f}
- Evaluation success rate: {summary['baseline']['Q-Learning']['eval']['success_rate']:.3f}
- Evaluation avg reward: {summary['baseline']['Q-Learning']['eval']['avg_reward']:.3f}
- Evaluation avg steps: {summary['baseline']['Q-Learning']['eval']['avg_steps']:.3f}
- Greedy path length: {summary['baseline']['Q-Learning']['greedy_path_length']}

### SARSA
- Convergence episode (reward threshold): {summary['baseline']['SARSA']['convergence_episode']}
- Stability (std of final rewards): {summary['baseline']['SARSA']['stability_std_tail']:.3f}
- Evaluation success rate: {summary['baseline']['SARSA']['eval']['success_rate']:.3f}
- Evaluation avg reward: {summary['baseline']['SARSA']['eval']['avg_reward']:.3f}
- Evaluation avg steps: {summary['baseline']['SARSA']['eval']['avg_steps']:.3f}
- Greedy path length: {summary['baseline']['SARSA']['greedy_path_length']}

## 5. Comparative Discussion
- **Off-policy vs on-policy**: Q-Learning generally converges to the greedy target faster, while SARSA reflects behavior-policy risk during learning.
- **Risk-taking vs safety**: under exploration/noise, SARSA can prefer safer routes because it updates with the actually selected action.
- **Convergence**: Q-value delta curves show whether updates settle smoothly; lower tail variance indicates better stability.

## 6. Hyperparameter Impact
- **High $\\alpha$**: faster learning but larger oscillations (instability).
- **Low $\\alpha$**: slower, often smoother convergence.
- **High $\\gamma$**: stronger long-term planning; may delay convergence.
- **Low $\\gamma$**: short-term focus, faster but potentially suboptimal behavior.
- **High $\\epsilon$**: broad exploration, slower exploitation.
- **Low $\\epsilon$**: quick exploitation, risk of local optima.

See generated plots in `results/`:
- `learning_curves.png`
- `q_convergence.png`
- `final_paths.png`
- `hyperparameter_impact.png`

## 7. Conclusion
Q-Learning and SARSA both learn effective policies in GridWorld, but their update targets create different learning dynamics. The best choice depends on whether aggressive optimality (Q-Learning) or policy-consistent safety during exploration (SARSA) is preferred.
"""
    out_path.write_text(text, encoding="utf-8")


def run_all_experiments(project_root: Path) -> Dict:
    results_dir = project_root / "results"
    report_dir = project_root / "report"
    results_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)

    env_cfg = GridWorldConfig(
        rows=6,
        cols=8,
        start=(5, 0),
        goal=(0, 7),
        step_penalty=-0.2,
        goal_reward=20.0,
        default_trap_reward=-10.0,
        trap_terminal=True,
        slip_prob=0.1,
        seed=7,
    )
    train_cfg = TrainingConfig(
        episodes=800,
        max_steps=200,
        alpha=0.2,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=7,
    )

    q_env = GridWorld(env_cfg)
    s_env = GridWorld(env_cfg)

    q_result = train_q_learning(q_env, train_cfg)
    s_result = train_sarsa(s_env, train_cfg)

    q_eval = evaluate_policy(GridWorld(env_cfg), q_result.q_table, episodes=60, max_steps=train_cfg.max_steps)
    s_eval = evaluate_policy(GridWorld(env_cfg), s_result.q_table, episodes=60, max_steps=train_cfg.max_steps)

    q_path = GridWorld(env_cfg).extract_greedy_path(q_result.q_table)
    s_path = GridWorld(env_cfg).extract_greedy_path(s_result.q_table)

    baseline = {
        "Q-Learning": {
            "convergence_episode": convergence_episode(q_result.rewards),
            "stability_std_tail": stability_metric(q_result.rewards),
            "eval": q_eval,
            "greedy_path_length": len(q_path) - 1,
        },
        "SARSA": {
            "convergence_episode": convergence_episode(s_result.rewards),
            "stability_std_tail": stability_metric(s_result.rewards),
            "eval": s_eval,
            "greedy_path_length": len(s_path) - 1,
        },
    }

    result_arrays = {
        "Q-Learning": {
            "rewards": q_result.rewards,
            "steps": q_result.steps,
            "q_deltas": q_result.q_deltas,
        },
        "SARSA": {
            "rewards": s_result.rewards,
            "steps": s_result.steps,
            "q_deltas": s_result.q_deltas,
        },
    }

    plot_learning_curves(result_arrays, results_dir / "learning_curves.png")
    plot_q_convergence(result_arrays, results_dir / "q_convergence.png")
    plot_paths(GridWorld(env_cfg), q_path, s_path, results_dir / "final_paths.png")

    q_sweep = hyperparameter_sweep("Q-Learning", train_q_learning, env_cfg, train_cfg)
    s_sweep = hyperparameter_sweep("SARSA", train_sarsa, env_cfg, train_cfg)
    plot_hyperparameter_impact(q_sweep, s_sweep, results_dir / "hyperparameter_impact.png")

    summary = {
        "environment": {
            "rows": env_cfg.rows,
            "cols": env_cfg.cols,
            "start": env_cfg.start,
            "goal": env_cfg.goal,
            "n_obstacles": len(GridWorld(env_cfg).obstacles),
            "n_traps": len(GridWorld(env_cfg).traps),
            "step_penalty": env_cfg.step_penalty,
            "goal_reward": env_cfg.goal_reward,
            "trap_terminal": env_cfg.trap_terminal,
            "slip_prob": env_cfg.slip_prob,
            "shortest_path_length_no_trap": GridWorld(env_cfg).shortest_path_length(),
        },
        "training": asdict(train_cfg),
        "baseline": baseline,
        "hyperparameter_sweep": {
            "Q-Learning": q_sweep["Q-Learning"],
            "SARSA": s_sweep["SARSA"],
        },
    }

    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    generate_report_markdown(summary, report_dir / "report.md")
    return summary

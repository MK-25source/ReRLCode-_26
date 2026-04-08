"""
Training script for the RL traffic signal controller.

Usage:
    python train.py --agent qlearning --episodes 500 --traffic medium
    python train.py --agent dqn --episodes 300 --traffic high
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from traffic_env import TrafficEnv


def make_env(traffic: str, seed: int | None = None):
    return TrafficEnv(traffic_profile=traffic, seed=seed)


def train_qlearning(env, episodes: int, results_dir: Path):
    from q_learning_agent import QLearningAgent

    agent = QLearningAgent()
    metrics = {"rewards": [], "avg_wait": [], "avg_queue": [], "throughput": []}

    print(f"\n{'='*60}")
    print(f"  Q-Learning Training  |  {episodes} episodes")
    print(f"{'='*60}\n")

    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

        agent.decay_epsilon()

        metrics["rewards"].append(total_reward)
        metrics["avg_wait"].append(info["avg_wait"])
        metrics["avg_queue"].append(info["avg_queue"])
        metrics["throughput"].append(info["vehicles_cleared"])

        if ep % 50 == 0 or ep == 1:
            print(
                f"Episode {ep:>4d}/{episodes}  |  "
                f"Reward: {total_reward:>8.1f}  |  "
                f"AvgWait: {info['avg_wait']:>6.1f}  |  "
                f"AvgQueue: {info['avg_queue']:>5.1f}  |  "
                f"Throughput: {info['vehicles_cleared']:>5.0f}  |  "
                f"ε: {agent.epsilon:.3f}"
            )

    # Save
    agent.save(results_dir / "qlearning_model.json")
    _save_metrics(metrics, results_dir / "qlearning_metrics.json")
    print(f"\n✓ Model saved to {results_dir / 'qlearning_model.json'}")
    return metrics


def train_dqn(env, episodes: int, results_dir: Path):
    from dqn_agent import DQNAgent

    agent = DQNAgent()
    metrics = {"rewards": [], "avg_wait": [], "avg_queue": [], "throughput": [], "loss": []}

    print(f"\n{'='*60}")
    print(f"  DQN Training  |  {episodes} episodes")
    print(f"{'='*60}\n")

    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0.0
        ep_losses = []
        done = False

        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                ep_losses.append(loss)

            state = next_state
            total_reward += reward

        agent.end_episode()

        metrics["rewards"].append(total_reward)
        metrics["avg_wait"].append(info["avg_wait"])
        metrics["avg_queue"].append(info["avg_queue"])
        metrics["throughput"].append(info["vehicles_cleared"])
        metrics["loss"].append(np.mean(ep_losses) if ep_losses else 0.0)

        if ep % 50 == 0 or ep == 1:
            print(
                f"Episode {ep:>4d}/{episodes}  |  "
                f"Reward: {total_reward:>8.1f}  |  "
                f"AvgWait: {info['avg_wait']:>6.1f}  |  "
                f"AvgQueue: {info['avg_queue']:>5.1f}  |  "
                f"Throughput: {info['vehicles_cleared']:>5.0f}  |  "
                f"ε: {agent.epsilon:.3f}  |  "
                f"Loss: {metrics['loss'][-1]:.4f}"
            )

    # Save
    agent.save(results_dir / "dqn_model.pt")
    _save_metrics(metrics, results_dir / "dqn_metrics.json")
    print(f"\n✓ Model saved to {results_dir / 'dqn_model.pt'}")
    return metrics


def _save_metrics(metrics: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Convert numpy types to plain Python for JSON serialisation
    clean = {}
    for k, v in metrics.items():
        clean[k] = [float(x) for x in v]
    path.write_text(json.dumps(clean, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Train RL traffic signal agent")
    parser.add_argument("--agent", choices=["qlearning", "dqn"], default="dqn",
                        help="Agent type (default: dqn)")
    parser.add_argument("--episodes", type=int, default=500,
                        help="Number of training episodes (default: 500)")
    parser.add_argument("--traffic", choices=["low", "medium", "high"], default="medium",
                        help="Traffic profile (default: medium)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    env = make_env(args.traffic, seed=args.seed)

    start = time.time()
    if args.agent == "qlearning":
        train_qlearning(env, args.episodes, results_dir)
    else:
        train_dqn(env, args.episodes, results_dir)
    elapsed = time.time() - start

    print(f"\n⏱  Training completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()

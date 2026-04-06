"""Train and evaluate Q-learning for smart traffic signal control."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from environment import TrafficIntersectionEnv
from agent import QLearningAgent


def moving_average(values: list[float], window: int = 50) -> np.ndarray:
    """Compute moving average for smoother reward visualization."""
    if len(values) < window:
        return np.array(values, dtype=float)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def evaluate_policy(env: TrafficIntersectionEnv, agent: QLearningAgent, episodes: int = 100):
    """Evaluate trained agent using greedy (no-exploration) actions."""
    rewards = []
    avg_waiting_times = []

    for _ in range(episodes):
        state, info = env.reset()
        done = False
        episode_reward = 0.0
        waiting_sum = 0.0
        steps = 0

        while not done:
            action = agent.greedy_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            state = next_state
            episode_reward += reward
            waiting_sum += info["waiting_time"]
            steps += 1

        rewards.append(episode_reward)
        avg_waiting_times.append(waiting_sum / max(1, steps))

    return float(np.mean(rewards)), float(np.mean(avg_waiting_times))


def evaluate_random_policy(env: TrafficIntersectionEnv, episodes: int = 100):
    """Baseline: evaluate random signal switching policy."""
    rewards = []
    avg_waiting_times = []

    for _ in range(episodes):
        state, info = env.reset()
        done = False
        episode_reward = 0.0
        waiting_sum = 0.0
        steps = 0

        while not done:
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            state = next_state
            episode_reward += reward
            waiting_sum += info["waiting_time"]
            steps += 1

        rewards.append(episode_reward)
        avg_waiting_times.append(waiting_sum / max(1, steps))

    return float(np.mean(rewards)), float(np.mean(avg_waiting_times))


def train(
    episodes: int = 1000,
    max_steps_per_episode: int = 100,
    render_last_episode: bool = False,
):
    """Main training loop."""
    env = TrafficIntersectionEnv(max_steps=max_steps_per_episode)
    agent = QLearningAgent(action_size=env.action_space.n)

    episode_rewards: list[float] = []
    average_waiting_times: list[float] = []

    for episode in range(1, episodes + 1):
        state, info = env.reset()
        done = False

        total_reward = 0.0
        waiting_sum = 0.0
        step_count = 0

        # Optional text rendering only for final episode to keep logs readable.
        if render_last_episode and episode == episodes:
            env.render_mode = "human"
        else:
            env.render_mode = None

        while not done:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Q-learning update step.
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            waiting_sum += info["waiting_time"]
            step_count += 1

        # Reduce exploration over time.
        agent.decay_exploration()

        episode_rewards.append(total_reward)
        average_waiting_times.append(waiting_sum / max(1, step_count))

        if episode % 100 == 0:
            recent_avg = np.mean(episode_rewards[-100:])
            recent_wait = np.mean(average_waiting_times[-100:])
            print(
                f"Episode {episode:4d} | "
                f"Avg Reward (last 100): {recent_avg:8.2f} | "
                f"Avg Wait (last 100): {recent_wait:6.2f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    # Bonus: compare random policy vs trained policy.
    random_reward, random_wait = evaluate_random_policy(env, episodes=100)
    trained_reward, trained_wait = evaluate_policy(env, agent, episodes=100)

    print("\nPolicy Comparison (100 evaluation episodes)")
    print(f"Random Policy  -> Avg Reward: {random_reward:.2f}, Avg Waiting Time: {random_wait:.2f}")
    print(f"Trained Policy -> Avg Reward: {trained_reward:.2f}, Avg Waiting Time: {trained_wait:.2f}")

    # Plot learning curve.
    plt.figure(figsize=(10, 5))
    plt.plot(episode_rewards, label="Episode Reward", alpha=0.35)
    ma = moving_average(episode_rewards, window=50)
    if len(ma) > 0:
        x_axis = np.arange(len(ma)) + (50 - 1)
        plt.plot(x_axis, ma, label="Moving Avg (50)", linewidth=2)

    plt.title("Q-learning for Smart Traffic Signal Control")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_rewards.png", dpi=150)

    # Plot random vs trained waiting time comparison.
    plt.figure(figsize=(7, 4))
    labels = ["Random", "Trained"]
    waits = [random_wait, trained_wait]
    rewards = [random_reward, trained_reward]

    bars = plt.bar(labels, waits)
    bars[0].set_alpha(0.75)
    bars[1].set_alpha(0.75)
    plt.title("Average Waiting Time Comparison")
    plt.ylabel("Average Waiting Time (lower is better)")
    plt.tight_layout()
    plt.savefig("waiting_time_comparison.png", dpi=150)

    print("\nSaved plots:")
    print("- training_rewards.png")
    print("- waiting_time_comparison.png")

    env.close()


if __name__ == "__main__":
    train(episodes=1000, max_steps_per_episode=100, render_last_episode=False)

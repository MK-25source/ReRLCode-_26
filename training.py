from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .gridworld import GridWorld


@dataclass
class TrainingConfig:
    episodes: int = 800
    max_steps: int = 200
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    seed: int = 42


@dataclass
class TrainingResult:
    q_table: np.ndarray
    rewards: np.ndarray
    steps: np.ndarray
    q_deltas: np.ndarray
    epsilons: np.ndarray


def epsilon_greedy_action(
    q_table: np.ndarray,
    state_idx: int,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, q_table.shape[1]))
    return int(np.argmax(q_table[state_idx]))


def train_q_learning(env: GridWorld, cfg: TrainingConfig) -> TrainingResult:
    rng = np.random.default_rng(cfg.seed)
    q_table = np.zeros((env.n_states, env.n_actions), dtype=np.float64)

    rewards: List[float] = []
    steps: List[int] = []
    q_deltas: List[float] = []
    epsilons: List[float] = []

    epsilon = cfg.epsilon_start

    for _ in range(cfg.episodes):
        state = env.reset()
        total_reward = 0.0
        max_q_change = 0.0
        step_count = 0

        for t in range(cfg.max_steps):
            s_idx = env.state_index(state)
            action = epsilon_greedy_action(q_table, s_idx, epsilon, rng)

            next_state, reward, done = env.step(action)
            ns_idx = env.state_index(next_state)

            old_q = q_table[s_idx, action]
            td_target = reward + (0.0 if done else cfg.gamma * np.max(q_table[ns_idx]))
            q_table[s_idx, action] += cfg.alpha * (td_target - old_q)

            max_q_change = max(max_q_change, abs(q_table[s_idx, action] - old_q))
            total_reward += reward
            step_count = t + 1
            state = next_state

            if done:
                break

        rewards.append(total_reward)
        steps.append(step_count)
        q_deltas.append(max_q_change)
        epsilons.append(epsilon)
        epsilon = max(cfg.epsilon_min, epsilon * cfg.epsilon_decay)

    return TrainingResult(
        q_table=q_table,
        rewards=np.array(rewards),
        steps=np.array(steps),
        q_deltas=np.array(q_deltas),
        epsilons=np.array(epsilons),
    )


def train_sarsa(env: GridWorld, cfg: TrainingConfig) -> TrainingResult:
    rng = np.random.default_rng(cfg.seed)
    q_table = np.zeros((env.n_states, env.n_actions), dtype=np.float64)

    rewards: List[float] = []
    steps: List[int] = []
    q_deltas: List[float] = []
    epsilons: List[float] = []

    epsilon = cfg.epsilon_start

    for _ in range(cfg.episodes):
        state = env.reset()
        s_idx = env.state_index(state)
        action = epsilon_greedy_action(q_table, s_idx, epsilon, rng)

        total_reward = 0.0
        max_q_change = 0.0
        step_count = 0

        for t in range(cfg.max_steps):
            next_state, reward, done = env.step(action)
            ns_idx = env.state_index(next_state)

            old_q = q_table[s_idx, action]

            if done:
                td_target = reward
                q_table[s_idx, action] += cfg.alpha * (td_target - old_q)
                max_q_change = max(max_q_change, abs(q_table[s_idx, action] - old_q))
                total_reward += reward
                step_count = t + 1
                break

            next_action = epsilon_greedy_action(q_table, ns_idx, epsilon, rng)
            td_target = reward + cfg.gamma * q_table[ns_idx, next_action]
            q_table[s_idx, action] += cfg.alpha * (td_target - old_q)

            max_q_change = max(max_q_change, abs(q_table[s_idx, action] - old_q))
            total_reward += reward
            step_count = t + 1

            state, s_idx, action = next_state, ns_idx, next_action

        rewards.append(total_reward)
        steps.append(step_count)
        q_deltas.append(max_q_change)
        epsilons.append(epsilon)
        epsilon = max(cfg.epsilon_min, epsilon * cfg.epsilon_decay)

    return TrainingResult(
        q_table=q_table,
        rewards=np.array(rewards),
        steps=np.array(steps),
        q_deltas=np.array(q_deltas),
        epsilons=np.array(epsilons),
    )


def evaluate_policy(
    env: GridWorld,
    q_table: np.ndarray,
    episodes: int = 50,
    max_steps: int = 200,
) -> Dict[str, float]:
    total_rewards = []
    total_steps = []
    successes = 0

    for _ in range(episodes):
        state = env.reset()
        episode_reward = 0.0

        for t in range(max_steps):
            s_idx = env.state_index(state)
            action = int(np.argmax(q_table[s_idx]))
            next_state, reward, done = env.step(action)
            episode_reward += reward
            state = next_state

            if done:
                if state == env.config.goal:
                    successes += 1
                total_steps.append(t + 1)
                break
        else:
            total_steps.append(max_steps)

        total_rewards.append(episode_reward)

    return {
        "avg_reward": float(np.mean(total_rewards)),
        "avg_steps": float(np.mean(total_steps)),
        "success_rate": float(successes / episodes),
    }

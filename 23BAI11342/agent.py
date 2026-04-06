"""Tabular Q-learning agent for traffic signal control."""

from __future__ import annotations

import numpy as np


class QLearningAgent:
    """
    Basic Q-learning with epsilon-greedy exploration.

    We discretize queue lengths into bins so tabular Q-learning remains small.
    """

    def __init__(
        self,
        action_size: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        bins: tuple[int, ...] = (0, 3, 6, 10, 15, 20, 30),
        random_seed: int = 42,
    ) -> None:
        self.action_size = action_size
        self.lr = learning_rate
        self.gamma = discount_factor

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.bins = bins
        self.rng = np.random.default_rng(random_seed)

        # Dictionary-based Q-table:
        # key: discretized state tuple
        # value: action values, shape=(action_size,)
        self.q_table: dict[tuple[int, ...], np.ndarray] = {}

    def _discretize_state(self, state: np.ndarray) -> tuple[int, ...]:
        """Convert continuous/integer queue sizes into coarse bins."""
        # np.digitize returns bin indices, making similar queue sizes share states.
        return tuple(int(np.digitize(value, self.bins, right=True)) for value in state)

    def _ensure_state(self, state_key: tuple[int, ...]) -> None:
        """Initialize Q-values lazily for unseen states."""
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size, dtype=np.float32)

    def choose_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy policy: explore randomly, else exploit best action."""
        state_key = self._discretize_state(state)
        self._ensure_state(state_key)

        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.action_size))

        return int(np.argmax(self.q_table[state_key]))

    def greedy_action(self, state: np.ndarray) -> int:
        """Choose the best known action without exploration."""
        state_key = self._discretize_state(state)
        self._ensure_state(state_key)
        return int(np.argmax(self.q_table[state_key]))

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Bellman update:
        Q(s,a) <- Q(s,a) + lr * [r + gamma * max_a' Q(s',a') - Q(s,a)]
        """
        state_key = self._discretize_state(state)
        next_state_key = self._discretize_state(next_state)

        self._ensure_state(state_key)
        self._ensure_state(next_state_key)

        current_q = self.q_table[state_key][action]
        next_max_q = float(np.max(self.q_table[next_state_key]))

        target_q = reward if done else reward + self.gamma * next_max_q
        self.q_table[state_key][action] = current_q + self.lr * (target_q - current_q)

    def decay_exploration(self) -> None:
        """Gradually reduce epsilon so the agent exploits more over time."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

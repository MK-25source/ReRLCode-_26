"""
Tabular Q-Learning agent for discrete traffic signal control.

Discretises the continuous state space into bins so that a standard
Q-table can be used.
"""

import json
import numpy as np
from pathlib import Path


class QLearningAgent:
    """Tabular Q-Learning with state discretisation."""

    def __init__(
        self,
        n_actions: int = 2,
        lr: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        queue_bins: int = 10,
        max_queue: float = 50.0,
        time_bins: int = 10,
        max_time: float = 100.0,
    ):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Discretisation parameters
        self.queue_bins = queue_bins
        self.max_queue = max_queue
        self.time_bins = time_bins
        self.max_time = max_time

        # Q-table stored as a dictionary: state_key -> np.array of Q-values
        self.q_table: dict[str, np.ndarray] = {}
        self._rng = np.random.default_rng()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Epsilon-greedy action selection."""
        if training and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        key = self._discretise(state)
        q_values = self.q_table.get(key, np.zeros(self.n_actions))
        return int(np.argmax(q_values))

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Standard Q-learning update."""
        key = self._discretise(state)
        next_key = self._discretise(next_state)

        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.n_actions)
        if next_key not in self.q_table:
            self.q_table[next_key] = np.zeros(self.n_actions)

        best_next = np.max(self.q_table[next_key]) if not done else 0.0
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q_table[key][action]
        self.q_table[key][action] += self.lr * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # State discretisation
    # ------------------------------------------------------------------
    def _discretise(self, state: np.ndarray) -> str:
        """Convert continuous state to a hashable string key."""
        n_q = self._bin(state[0], self.max_queue, self.queue_bins)
        s_q = self._bin(state[1], self.max_queue, self.queue_bins)
        e_q = self._bin(state[2], self.max_queue, self.queue_bins)
        w_q = self._bin(state[3], self.max_queue, self.queue_bins)
        phase = int(state[4])
        tip = self._bin(state[5], self.max_time, self.time_bins)
        return f"{n_q},{s_q},{e_q},{w_q},{phase},{tip}"

    @staticmethod
    def _bin(value: float, max_val: float, n_bins: int) -> int:
        """Bin a single value."""
        return int(np.clip(value / max_val * n_bins, 0, n_bins - 1))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "epsilon": self.epsilon,
            "q_table": {k: v.tolist() for k, v in self.q_table.items()},
        }
        path.write_text(json.dumps(data))

    def load(self, path: str | Path):
        data = json.loads(Path(path).read_text())
        self.epsilon = data["epsilon"]
        self.q_table = {k: np.array(v) for k, v in data["q_table"].items()}

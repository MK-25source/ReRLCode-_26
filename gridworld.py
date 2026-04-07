from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np


State = Tuple[int, int]


@dataclass
class GridWorldConfig:
    rows: int = 6
    cols: int = 8
    start: State = (5, 0)
    goal: State = (0, 7)
    obstacles: Optional[Set[State]] = None
    traps: Optional[Dict[State, float]] = None
    step_penalty: float = -0.2
    goal_reward: float = 20.0
    default_trap_reward: float = -10.0
    trap_terminal: bool = True
    slip_prob: float = 0.0
    seed: int = 42


class GridWorld:
    """Tabular GridWorld with optional transition noise (slip probability)."""

    ACTIONS = [0, 1, 2, 3]  # up, right, down, left
    ACTION_TO_DELTA = {
        0: (-1, 0),
        1: (0, 1),
        2: (1, 0),
        3: (0, -1),
    }
    ACTION_TO_CHAR = {
        0: "^",
        1: ">",
        2: "v",
        3: "<",
    }

    def __init__(self, config: GridWorldConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        self.obstacles = config.obstacles or {
            (1, 1),
            (1, 2),
            (2, 2),
            (3, 5),
            (4, 3),
        }
        self.traps = config.traps or {
            (2, 4): config.default_trap_reward,
            (3, 6): config.default_trap_reward,
            (4, 6): config.default_trap_reward,
        }

        self.state = config.start
        self.states = [(r, c) for r in range(config.rows) for c in range(config.cols)]
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}
        self.idx_to_state = {i: s for s, i in self.state_to_idx.items()}

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_actions(self) -> int:
        return len(self.ACTIONS)

    def reset(self) -> State:
        self.state = self.config.start
        return self.state

    def state_index(self, state: State) -> int:
        return self.state_to_idx[state]

    def _in_bounds(self, state: State) -> bool:
        r, c = state
        return 0 <= r < self.config.rows and 0 <= c < self.config.cols

    def _apply_action(self, state: State, action: int) -> State:
        dr, dc = self.ACTION_TO_DELTA[action]
        nxt = (state[0] + dr, state[1] + dc)
        if not self._in_bounds(nxt) or nxt in self.obstacles:
            return state
        return nxt

    def _stochastic_action(self, action: int) -> int:
        if self.config.slip_prob <= 0.0:
            return action
        if self.rng.random() >= self.config.slip_prob:
            return action

        if action in (0, 2):
            return int(self.rng.choice([1, 3]))
        return int(self.rng.choice([0, 2]))

    def step(self, action: int) -> Tuple[State, float, bool]:
        applied_action = self._stochastic_action(action)
        next_state = self._apply_action(self.state, applied_action)

        done = False
        reward = self.config.step_penalty

        if next_state == self.config.goal:
            reward = self.config.goal_reward
            done = True
        elif next_state in self.traps:
            reward = self.traps[next_state]
            done = self.config.trap_terminal

        self.state = next_state
        return next_state, reward, done

    def extract_greedy_path(self, q_table: np.ndarray, max_steps: int = 200) -> List[State]:
        path = [self.config.start]
        state = self.config.start
        visited = {state}

        for _ in range(max_steps):
            s_idx = self.state_index(state)
            action = int(np.argmax(q_table[s_idx]))
            next_state = self._apply_action(state, action)
            path.append(next_state)

            if next_state == self.config.goal or next_state in self.traps:
                break
            if next_state in visited:
                break

            visited.add(next_state)
            state = next_state

        return path

    def shortest_path_length(self) -> Optional[int]:
        from collections import deque

        queue = deque([(self.config.start, 0)])
        visited = {self.config.start}

        blocked = set(self.obstacles) | set(self.traps.keys())
        blocked.discard(self.config.goal)

        while queue:
            cur, dist = queue.popleft()
            if cur == self.config.goal:
                return dist

            for action in self.ACTIONS:
                nxt = self._apply_action(cur, action)
                if nxt in blocked or nxt in visited:
                    continue
                visited.add(nxt)
                queue.append((nxt, dist + 1))

        return None

    def plot_grid(
        self,
        ax: plt.Axes,
        path: Optional[List[State]] = None,
        title: str = "GridWorld",
    ) -> None:
        rows, cols = self.config.rows, self.config.cols
        grid = np.zeros((rows, cols), dtype=int)

        for r, c in self.obstacles:
            grid[r, c] = 1
        for r, c in self.traps:
            grid[r, c] = 2

        sr, sc = self.config.start
        gr, gc = self.config.goal
        grid[sr, sc] = 3
        grid[gr, gc] = 4

        cmap = plt.matplotlib.colors.ListedColormap(
            ["#f7f7f7", "#444444", "#d73027", "#4575b4", "#1a9850"]
        )

        ax.imshow(grid, cmap=cmap, vmin=0, vmax=4)
        ax.set_title(title)
        ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
        ax.grid(which="minor", color="#999999", linestyle="-", linewidth=0.5)
        ax.set_xticks([])
        ax.set_yticks([])

        if path and len(path) > 1:
            ys = [p[0] for p in path]
            xs = [p[1] for p in path]
            ax.plot(xs, ys, color="#ffb000", linewidth=2.5, marker="o", markersize=4)

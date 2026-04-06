"""Custom Gymnasium environment for a 4-way traffic intersection."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class TrafficIntersectionEnv(gym.Env):
    """
    A simple 4-way intersection environment.

    State:
        [north_queue, south_queue, east_queue, west_queue]

    Actions:
        0 -> Green for North-South, Red for East-West
        1 -> Green for East-West, Red for North-South

    Reward:
        Positive for moving cars through the intersection.
        Negative for long queues (proxy for waiting time).

    Episode:
        Ends after max_steps (truncated=True).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        max_steps: int = 100,
        max_queue: int = 30,
        arrival_rate: float = 2.0,
        departure_rate: int = 2,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        self.max_steps = max_steps
        self.max_queue = max_queue
        self.arrival_rate = arrival_rate
        self.departure_rate = departure_rate
        self.render_mode = render_mode

        # Four lanes: North, South, East, West
        self.observation_space = spaces.Box(
            low=0,
            high=self.max_queue,
            shape=(4,),
            dtype=np.int32,
        )

        # 0: NS green, 1: EW green
        self.action_space = spaces.Discrete(2)

        self.queues = np.zeros(4, dtype=np.int32)
        self.current_phase = 0
        self.step_count = 0

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Reset queues and timer at the start of each episode."""
        super().reset(seed=seed)

        # Start with a small random queue so episodes are not identical.
        self.queues = self.np_random.integers(low=0, high=4, size=4, dtype=np.int32)
        self.current_phase = 0
        self.step_count = 0

        observation = self.queues.copy()
        info = {
            "waiting_time": int(np.sum(self.queues)),
            "throughput": 0,
        }

        if self.render_mode == "human":
            self.render()

        return observation, info

    def step(self, action: int):
        """Advance one simulation step based on selected signal phase."""
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self.current_phase = action
        self.step_count += 1

        # Random arrivals (Poisson) for each lane.
        arrivals = self.np_random.poisson(lam=self.arrival_rate, size=4).astype(np.int32)
        self.queues = np.minimum(self.queues + arrivals, self.max_queue).astype(np.int32)

        # Cars depart only from lanes with green signal.
        green_lanes = [0, 1] if action == 0 else [2, 3]
        departures = np.zeros(4, dtype=np.int32)
        for lane in green_lanes:
            depart_count = min(self.departure_rate, int(self.queues[lane]))
            departures[lane] = depart_count
            self.queues[lane] -= depart_count

        # Waiting time proxy: total queued cars after movement.
        waiting_time = int(np.sum(self.queues))
        throughput = int(np.sum(departures))

        # Reward design:
        # +2 for each car moved, -0.5 for each queued car.
        reward = (2.0 * throughput) - (0.5 * waiting_time)

        observation = self.queues.copy()

        # We use truncation for fixed-length episodes.
        terminated = False
        truncated = self.step_count >= self.max_steps

        info = {
            "arrivals": arrivals,
            "departures": departures,
            "waiting_time": waiting_time,
            "throughput": throughput,
            "phase": "NS" if action == 0 else "EW",
        }

        if self.render_mode == "human":
            self.render()

        return observation, float(reward), terminated, truncated, info

    def render(self):
        """Text-based rendering of queues and active signal phase."""
        phase = "North-South GREEN" if self.current_phase == 0 else "East-West GREEN"
        print("=" * 52)
        print(f"Step: {self.step_count:3d} | Signal: {phase}")
        print(
            "Queues -> "
            f"North: {self.queues[0]:2d}, "
            f"South: {self.queues[1]:2d}, "
            f"East: {self.queues[2]:2d}, "
            f"West: {self.queues[3]:2d}"
        )

    def close(self):
        """No external resources to free in this simple environment."""
        return None

"""
Custom Gymnasium environment for a 4-way traffic intersection.

State:  [N_queue, S_queue, E_queue, W_queue, current_phase, time_in_phase]
Action: 0 = keep current signal, 1 = switch signal (NS <-> EW)
Reward: -(total_queue + alpha * total_waiting_per_step) - beta * switch_penalty
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


# Traffic profile presets: mean vehicles arriving per step per direction
TRAFFIC_PROFILES = {
    "low":    {"N": 0.10, "S": 0.10, "E": 0.08, "W": 0.08},
    "medium": {"N": 0.20, "S": 0.20, "E": 0.15, "W": 0.15},
    "high":   {"N": 0.35, "S": 0.30, "E": 0.28, "W": 0.25},
}

DIRECTIONS = ["N", "S", "E", "W"]

# Phase 0: North-South green,  East-West red
# Phase 1: East-West green,    North-South red
GREEN_DIRS = {0: ["N", "S"], 1: ["E", "W"]}
RED_DIRS   = {0: ["E", "W"], 1: ["N", "S"]}


class TrafficEnv(gym.Env):
    """4-way intersection traffic signal environment."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        traffic_profile: str = "medium",
        max_steps: int = 500,
        min_green: int = 5,
        green_capacity: float = 1.0,      # max vehicles cleared per green lane per step
        alpha: float = 0.5,               # weight for per-step waiting in reward
        beta: float = 1.0,                # penalty for switching
        seed: int | None = None,
    ):
        super().__init__()
        assert traffic_profile in TRAFFIC_PROFILES, (
            f"Unknown profile '{traffic_profile}'. Choose from {list(TRAFFIC_PROFILES)}"
        )

        self.traffic_profile = traffic_profile
        self.arrival_rates = TRAFFIC_PROFILES[traffic_profile]
        self.max_steps = max_steps
        self.min_green = min_green
        self.green_capacity = green_capacity
        self.alpha = alpha
        self.beta = beta

        # Observation: queue_N, queue_S, queue_E, queue_W, phase, time_in_phase
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([60, 60, 60, 60, 1, max_steps], dtype=np.float32),
        )
        # Actions: 0 = keep, 1 = switch
        self.action_space = spaces.Discrete(2)

        self._rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.queues = {d: 0.0 for d in DIRECTIONS}
        self.wait_counters = {d: 0.0 for d in DIRECTIONS}   # per-direction cumulative wait
        self.phase = 0           # start with NS green
        self.time_in_phase = 0
        self.step_count = 0
        self.total_vehicles_cleared = 0

        # Per-episode accumulators
        self._episode_total_wait_steps = 0.0    # sum of per-step waiting (vehicles × 1)
        self._episode_total_queue = 0.0

        return self._get_obs(), {}

    def step(self, action: int):
        assert self.action_space.contains(action)
        self.step_count += 1

        # --- Determine actual action ---
        # Can only switch if minimum green time is met
        did_switch = False
        if action == 1 and self.time_in_phase >= self.min_green:
            self.phase = 1 - self.phase
            self.time_in_phase = 0
            did_switch = True
        else:
            self.time_in_phase += 1

        # --- Vehicle arrivals (Poisson) ---
        for d in DIRECTIONS:
            arrivals = self._rng.poisson(self.arrival_rates[d])
            self.queues[d] += arrivals

        # --- Move vehicles on green lanes ---
        cleared_this_step = 0
        for d in GREEN_DIRS[self.phase]:
            can_clear = min(self.queues[d], self.green_capacity)
            self.queues[d] -= can_clear
            cleared_this_step += can_clear
            if self.queues[d] < 0.01:
                self.queues[d] = 0.0
                self.wait_counters[d] = 0.0
        self.total_vehicles_cleared += cleared_this_step

        # --- Update waiting: each vehicle in a red queue waits 1 step ---
        step_wait = 0.0
        for d in RED_DIRS[self.phase]:
            step_wait += self.queues[d]           # number of vehicles waiting this step
            self.wait_counters[d] += self.queues[d]

        self._episode_total_wait_steps += step_wait

        # --- Compute reward ---
        total_queue = sum(self.queues.values())
        self._episode_total_queue += total_queue

        reward = -(total_queue + self.alpha * step_wait)
        if did_switch:
            reward -= self.beta

        # --- Termination ---
        terminated = self.step_count >= self.max_steps
        truncated = False

        info = {
            "queues": dict(self.queues),
            "waiting_times": dict(self.wait_counters),
            "phase": self.phase,
            "vehicles_cleared": self.total_vehicles_cleared,
            "avg_wait": self._episode_total_wait_steps / self.step_count,
            "avg_queue": self._episode_total_queue / self.step_count,
            "step_wait": step_wait,
        }

        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _get_obs(self):
        return np.array([
            self.queues["N"], self.queues["S"],
            self.queues["E"], self.queues["W"],
            float(self.phase),
            float(min(self.time_in_phase, 50)),    # cap for observation stability
        ], dtype=np.float32)

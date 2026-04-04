"""
traffic_env.py — Smart Traffic Light Control Environment

Models a 4-way intersection with:
- 4 lanes: North, South, East, West
- Vehicles arriving randomly (Poisson process)
- Agent controls which phase (green direction) is active
- Goal: minimize total vehicle waiting time
"""

import numpy as np
from typing import Tuple, List, Dict


class TrafficIntersectionEnv:
    """
    State:  queue lengths for each of 4 lanes + current phase + phase timer
            shape: (6,) = [q_N, q_S, q_E, q_W, current_phase, phase_time_norm]

    Actions:
        0 = NS green (North-South gets green, EW red)
        1 = EW green (East-West gets green, NS red)
        2 = NS green extended (hold current if already NS)
        3 = EW green extended (hold current if already EW)

    Simplified to 2 effective phases, 4 actions allow "hold" semantics.

    Reward: -total_waiting_vehicles per step (minimize queue buildup)
            bonus for clearing queues, penalty for starvation (lane waiting > threshold)
    """

    MAX_QUEUE = 20          # max vehicles per lane (saturation)
    GREEN_DISCHARGE = 3     # vehicles discharged per green step per lane
    MIN_GREEN_STEPS = 3     # minimum steps before phase can change (avoids flicker)
    MAX_GREEN_STEPS = 15    # max steps before forced phase change
    STARVATION_THRESHOLD = 10  # waiting steps before starvation penalty kicks in

    # Arrival rates (vehicles/step) per lane — asymmetric to simulate real traffic
    DEFAULT_ARRIVAL_RATES = {
        "N": 0.6, "S": 0.5, "E": 0.8, "W": 0.4
    }

    def __init__(
        self,
        arrival_rates: Dict[str, float] = None,
        max_steps: int = 500,
        seed: int = None,
    ):
        self.arrival_rates = arrival_rates or self.DEFAULT_ARRIVAL_RATES
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        self.lanes = ["N", "S", "E", "W"]
        self.n_actions = 4
        self.state_dim = 6   # [q_N, q_S, q_E, q_W, phase, phase_time_norm]

        self.queues = np.zeros(4, dtype=np.float32)
        self.current_phase = 0       # 0=NS green, 1=EW green
        self.phase_timer = 0
        self.starvation_counters = np.zeros(4, dtype=np.float32)
        self.step_count = 0

        # Logging
        self.queue_history: List[np.ndarray] = []
        self.reward_history: List[float] = []
        self.phase_history: List[int] = []
        self.throughput_history: List[int] = []

    # ── API ─────────────────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        self.queues = self.rng.integers(0, 4, size=4).astype(np.float32)
        self.current_phase = 0
        self.phase_timer = 0
        self.starvation_counters = np.zeros(4, dtype=np.float32)
        self.step_count = 0
        self.queue_history.clear()
        self.reward_history.clear()
        self.phase_history.clear()
        self.throughput_history.clear()
        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        assert 0 <= action < self.n_actions

        # Map action to phase
        desired_phase = 0 if action in (0, 2) else 1

        # Enforce minimum green time (no flicker)
        if desired_phase != self.current_phase and self.phase_timer < self.MIN_GREEN_STEPS:
            desired_phase = self.current_phase   # override: hold current phase

        # Force phase change if max green exceeded
        if self.phase_timer >= self.MAX_GREEN_STEPS:
            desired_phase = 1 - self.current_phase

        phase_changed = desired_phase != self.current_phase
        if phase_changed:
            self.phase_timer = 0
        else:
            self.phase_timer += 1
        self.current_phase = desired_phase

        # ── Discharge vehicles on green lanes ──────────────────────────
        discharged = np.zeros(4, dtype=np.float32)
        if self.current_phase == 0:   # NS green
            green_lanes = [0, 1]
        else:                          # EW green
            green_lanes = [2, 3]

        for i in green_lanes:
            discharge = min(self.queues[i], self.GREEN_DISCHARGE)
            self.queues[i] -= discharge
            discharged[i] = discharge

        # ── New arrivals (Poisson) ──────────────────────────────────────
        for i, lane in enumerate(self.lanes):
            arrivals = self.rng.poisson(self.arrival_rates[lane])
            self.queues[i] = min(self.queues[i] + arrivals, self.MAX_QUEUE)

        # ── Starvation counters ─────────────────────────────────────────
        red_lanes = [2, 3] if self.current_phase == 0 else [0, 1]
        for i in red_lanes:
            if self.queues[i] > 0:
                self.starvation_counters[i] += 1
            else:
                self.starvation_counters[i] = 0
        for i in green_lanes:
            self.starvation_counters[i] = 0

        # ── Reward ──────────────────────────────────────────────────────
        total_queue = float(np.sum(self.queues))
        starvation_penalty = float(np.sum(
            np.maximum(0, self.starvation_counters - self.STARVATION_THRESHOLD)
        ))
        throughput_bonus = float(np.sum(discharged)) * 0.5

        reward = -total_queue * 0.1 - starvation_penalty * 0.3 + throughput_bonus

        # Log
        self.queue_history.append(self.queues.copy())
        self.reward_history.append(reward)
        self.phase_history.append(self.current_phase)
        self.throughput_history.append(int(np.sum(discharged)))

        self.step_count += 1
        done = self.step_count >= self.max_steps

        info = {
            "queues": self.queues.copy(),
            "phase": self.current_phase,
            "discharged": discharged,
            "total_queue": total_queue,
            "starvation": self.starvation_counters.copy(),
            "throughput": int(np.sum(discharged)),
        }
        return self._get_state(), reward, done, info

    def _get_state(self) -> np.ndarray:
        return np.array([
            self.queues[0] / self.MAX_QUEUE,
            self.queues[1] / self.MAX_QUEUE,
            self.queues[2] / self.MAX_QUEUE,
            self.queues[3] / self.MAX_QUEUE,
            float(self.current_phase),
            self.phase_timer / self.MAX_GREEN_STEPS,
        ], dtype=np.float32)

    def get_avg_queue(self) -> float:
        if not self.queue_history:
            return 0.0
        return float(np.mean([np.sum(q) for q in self.queue_history]))

    def get_total_throughput(self) -> int:
        return sum(self.throughput_history)

    def get_summary(self) -> Dict:
        if not self.queue_history:
            return {}
        all_q = np.array(self.queue_history)
        return {
            "avg_total_queue":    float(np.mean(np.sum(all_q, axis=1))),
            "max_total_queue":    float(np.max(np.sum(all_q, axis=1))),
            "avg_queue_per_lane": float(np.mean(all_q)),
            "total_throughput":   self.get_total_throughput(),
            "avg_reward":         float(np.mean(self.reward_history)),
        }

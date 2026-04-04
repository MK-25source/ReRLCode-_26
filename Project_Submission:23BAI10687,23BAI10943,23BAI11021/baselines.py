"""
baselines.py — Fixed-time and greedy baseline controllers for comparison.
"""

import numpy as np
from typing import Dict, List


# ── Fixed-time controller ─────────────────────────────────────────────

class FixedTimeController:
    """
    Classic fixed-cycle traffic light: alternates phases every N steps.
    This is what most real traffic lights use as a baseline.
    """

    def __init__(self, cycle_length: int = 10):
        self.cycle_length = cycle_length
        self.step = 0

    def act(self, state: np.ndarray, **_) -> int:
        phase = (self.step // self.cycle_length) % 2
        self.step += 1
        return phase   # 0=NS green, 1=EW green

    def reset(self):
        self.step = 0


# ── Max-pressure (greedy) controller ─────────────────────────────────

class MaxPressureController:
    """
    Greedy pressure-based controller (Webster's rule approximation).
    Always gives green to the direction with the larger total queue.
    A well-known heuristic used in adaptive traffic systems.
    """

    def act(self, state: np.ndarray, **_) -> int:
        q_N, q_S, q_E, q_W = state[0:4]
        ns_pressure = q_N + q_S
        ew_pressure = q_E + q_W
        return 0 if ns_pressure >= ew_pressure else 1   # 0=NS, 1=EW

    def reset(self):
        pass


# ── Evaluation runner ─────────────────────────────────────────────────

def evaluate_controller(
    controller,
    env,
    n_episodes: int = 50,
    label: str = "Controller",
) -> Dict:
    """
    Run a controller for n_episodes and return performance statistics.
    Works with any controller that has an .act(state) method.
    """
    all_queues: List[float] = []
    all_throughputs: List[int] = []
    all_rewards: List[float] = []

    is_dqn = hasattr(controller, "ep_rewards")

    for ep in range(n_episodes):
        state = env.reset()
        if hasattr(controller, "reset"):
            controller.reset()
        ep_reward = 0.0

        while True:
            if is_dqn:
                action = controller.act(state, train=False)
            else:
                action = controller.act(state)

            state, reward, done, _ = env.step(action)
            ep_reward += reward
            if done:
                break

        summary = env.get_summary()
        all_queues.append(summary.get("avg_total_queue", 0))
        all_throughputs.append(summary.get("total_throughput", 0))
        all_rewards.append(ep_reward)

    result = {
        "avg_queue":      float(np.mean(all_queues)),
        "std_queue":      float(np.std(all_queues)),
        "avg_throughput": float(np.mean(all_throughputs)),
        "avg_reward":     float(np.mean(all_rewards)),
    }

    print(
        f"  [{label:20s}]  avg queue: {result['avg_queue']:5.2f} ± {result['std_queue']:.2f}"
        f"  |  throughput: {result['avg_throughput']:6.0f}"
        f"  |  reward: {result['avg_reward']:+8.1f}"
    )
    return result

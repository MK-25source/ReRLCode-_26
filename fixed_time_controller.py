"""
Fixed-time traffic signal controller (baseline).

Switches the signal phase every `cycle_length` steps regardless of
traffic conditions.
"""


class FixedTimeController:
    """Deterministic fixed-cycle controller."""

    def __init__(self, cycle_length: int = 30):
        self.cycle_length = cycle_length
        self.counter = 0

    def select_action(self, state=None, training: bool = False) -> int:
        """Return 1 (switch) every cycle_length steps, else 0 (keep)."""
        self.counter += 1
        if self.counter >= self.cycle_length:
            self.counter = 0
            return 1
        return 0

    def reset(self):
        self.counter = 0

"""How fast is the world drifting? Turns surprise into an exploration dial."""

import math
from collections import deque

WARMUP = 30          # drift measurements needed before the Z-score is trusted
Z_START, Z_FULL = 2.0, 4.0


class VelocityTracker:
    """
    drift(t) = |m(t) - m(t - window)| / window, where m is a discounted mean of
    *standardized* rewards (reward minus that arm's estimate, in noise units).
    Using raw rewards would mistake switching arms for the world changing.

    The drift is scored against its own history. The result, `level`, is 0 when
    drift is ordinary and rises to 1 when it is extreme.
    """

    def __init__(self, window=20):
        self.window = window
        self.gamma = 1.0 - 1.0 / window
        self.reset()

    def reset(self):
        self.mean = 0.0
        self.past = deque(maxlen=self.window)
        self.n = 0
        self.avg = 0.0
        self.ss = 0.0
        self.level = 0.0

    def update(self, z):
        z = max(-5.0, min(5.0, z))
        self.mean = self.gamma * self.mean + (1 - self.gamma) * z
        if len(self.past) == self.window:
            drift = abs(self.mean - self.past[0]) / self.window
            if self.n >= WARMUP and self.ss > 0:
                score = (drift - self.avg) / math.sqrt(self.ss / self.n)
                self.level = min(1.0, max(0.0, (score - Z_START) / (Z_FULL - Z_START)))
            self.n += 1
            gap = drift - self.avg
            self.avg += gap / self.n
            self.ss += gap * (drift - self.avg)
        self.past.append(self.mean)

    def settle(self):
        """The change has been handled: measure from here, keep the history."""
        self.mean = 0.0
        self.past.clear()
        self.level = 0.0

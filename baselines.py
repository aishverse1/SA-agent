"""Standard methods for changing environments, to compare the agent against.

Neither detects changes: both simply forget old rewards. Their settings were
chosen on `tune` seeds.
"""

from collections import deque

import numpy as np

from agent_interface import BaseAgent


class _ForgettingUCB(BaseAgent):
    """UCB on weighted statistics. The reward scale is learned from the data, so
    the same settings work if rewards are multiplied or shifted."""

    c = 0.5

    def __init__(self, n_arms):
        super().__init__(n_arms)
        self.reset()

    def reset(self):
        self.count = np.zeros(self.n_arms)
        self.total = np.zeros(self.n_arms)
        self.square = np.zeros(self.n_arms)
        self.offset = None  # first reward, to keep the sums of squares small

    def act(self):
        empty = np.flatnonzero(self.count < 1e-3)
        if len(empty):
            return int(empty[0])
        mean = self.total / self.count
        n = self.count.sum()
        within = np.maximum(self.square - self.count * mean ** 2, 0).sum()
        noise = np.sqrt(within / max(n - self.n_arms, 1.0))
        bonus = self.c * noise * np.sqrt(2 * np.log(max(n, 2.0)) / self.count)
        return int(np.argmax(mean + bonus))

    def add(self, arm, reward, weight):
        x = reward - self.offset
        self.count[arm] += weight
        self.total[arm] += weight * x
        self.square[arm] += weight * x * x


class DiscountedUCB(_ForgettingUCB):
    """Every step, old observations lose a little weight."""

    gamma = 0.995

    def update(self, action, reward):
        if self.offset is None:
            self.offset = reward
        self.count *= self.gamma
        self.total *= self.gamma
        self.square *= self.gamma
        self.add(action, reward, 1.0)


class SlidingWindowUCB(_ForgettingUCB):
    """Only the last `window` observations count."""

    window = 100
    c = 0.25

    def reset(self):
        super().reset()
        self.recent = deque()

    def update(self, action, reward):
        if self.offset is None:
            self.offset = reward
        self.recent.append((action, reward))
        self.add(action, reward, 1.0)
        if len(self.recent) > self.window:
            self.add(*self.recent.popleft(), -1.0)
            self.count[np.abs(self.count) < 1e-9] = 0.0

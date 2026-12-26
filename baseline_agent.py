"""
A plain epsilon-greedy bandit agent with NO change detection. It keeps a
running average of reward per arm over the whole episode.

Run it against sandbox_env.py in debug mode and plot reward over time --
you'll see it performs fine until the first regime switch, then keeps
pulling the arm that USED to be best because old data still dominates its
running average. This is the failure mode PS1 asks you to fix.

This file is a reference/baseline, not something to submit as-is.
"""

import numpy as np
from agent_interface import BaseAgent


class EpsilonGreedyNoAdaptation(BaseAgent):
    def __init__(self, n_arms: int, epsilon: float = 0.1):
        super().__init__(n_arms)
        self.epsilon = epsilon
        self.counts = None
        self.value_estimates = None
        self.rng = np.random.default_rng()

    def reset(self) -> None:
        self.counts = np.zeros(self.n_arms)
        self.value_estimates = np.zeros(self.n_arms)

    def act(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        return int(np.argmax(self.value_estimates))

    def update(self, action: int, reward: float) -> None:
        self.counts[action] += 1
        n = self.counts[action]
        # incremental mean over ALL history -- this is the bug. Old, stale
        # data from a previous regime never gets down-weighted or forgotten.
        self.value_estimates[action] += (reward - self.value_estimates[action]) / n

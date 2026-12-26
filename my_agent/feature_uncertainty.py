"""Meta-uncertainty U(t): how spread out are the agent's own choices?"""

from collections import deque

import numpy as np

SETTLED, CONFUSED = 0.35, 0.7
PATIENCE = 15


class UncertaintyIndex:
    """
    U(t) is the entropy of recent actions divided by log(n_arms): 0 when one arm
    is pulled all the time, 1 when all are pulled equally.

    An agent that had settled and then stays confused for PATIENCE steps has
    probably lost track of the world, so that raises a secondary alarm. Confusion
    before ever settling is ordinary learning and is ignored.
    """

    def __init__(self, n_arms):
        self.n_arms = n_arms
        self.window = max(20, 4 * n_arms)
        self.reset()

    def reset(self):
        self.recent = deque()
        self.counts = np.zeros(self.n_arms)
        self.value = 1.0
        self.settled = False
        self.streak = 0

    def update(self, arm):
        """Return True when the secondary alarm fires."""
        if self.n_arms < 2:
            return False
        self.recent.append(arm)
        self.counts[arm] += 1
        if len(self.recent) > self.window:
            self.counts[self.recent.popleft()] -= 1
        if len(self.recent) < self.window:
            return False
        p = self.counts[self.counts > 0] / self.window
        self.value = float(-(p * np.log(p)).sum() / np.log(self.n_arms))
        self.settled = self.settled or self.value < SETTLED
        self.streak = self.streak + 1 if self.settled and self.value > CONFUSED else 0
        return self.streak >= PATIENCE

"""Per-arm CUSUM change detection on standardized rewards."""

import math

import numpy as np

# Shift sizes to look for, in units of the reward noise. Running several at once
# means we don't have to know in advance how big a change will be.
SHIFTS = np.array([0.5, 1.0, 2.0])


class CusumDetector:
    """
    For each arm, direction (down/up) and shift size d, accumulate the
    log-likelihood ratio of "the mean moved by d" against "nothing changed":

        S = max(0, S + d * z - d^2 / 2)

    where z is the standardized gap between a reward and the arm's estimate.
    An alarm is raised once any S exceeds log(#statistics * alarm_interval).
    alarm_interval is a target for how many pulls pass between false alarms; it
    does not depend on the number of arms or the scale of the rewards.
    """

    def __init__(self, n_arms, alarm_interval):
        self.n_arms = n_arms
        self.drift = np.stack([-SHIFTS, SHIFTS])
        self.threshold = math.log(self.drift.size * alarm_interval)
        self.reset()

    def reset(self):
        shape = (self.n_arms,) + self.drift.shape
        self.score = np.zeros(shape)
        # Rewards seen since each score last left zero: the CUSUM estimate of
        # what has happened since the change.
        self.count = np.zeros(shape)
        self.total = np.zeros(shape)

    def reset_arm(self, arm):
        self.score[arm] = self.count[arm] = self.total[arm] = 0.0

    def update(self, arm, z, reward):
        """Return None, or (mean, count) of the rewards since the change."""
        score, count, total = self.score[arm], self.count[arm], self.total[arm]
        score += self.drift * z - self.drift ** 2 / 2
        count += 1
        total += reward
        quiet = score <= 0
        score[quiet] = count[quiet] = total[quiet] = 0.0

        top = np.unravel_index(np.argmax(score), score.shape)
        if score[top] < self.threshold:
            return None
        return float(total[top] / count[top]), float(count[top])

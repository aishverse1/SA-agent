"""Per-arm Bayesian Online Changepoint Detection (BOCPD)."""

import numpy as np

MAX_RUNS = 150       # hypotheses kept per arm; the least likely is dropped first
CONFIDENCE = 0.8     # alarm once a change is this probable


class BocpdDetector:
    """
    For each arm, keep a probability for every possible answer to "when did the
    current reward level start?". Entry 0 is always "no change since the last
    reset"; every other entry is a change at some later pull. The change
    probability is therefore 1 - p[0].

    Unlike CUSUM this gives a probability, needs no list of shift sizes, and its
    "no change" estimate is not contaminated by rewards from after a change.
    """

    def __init__(self, n_arms, alarm_interval):
        self.n_arms = n_arms
        self.hazard = 1.0 / alarm_interval
        self.reset()

    def reset(self):
        self.prob = [np.ones(1) for _ in range(self.n_arms)]
        self.count = [np.zeros(1) for _ in range(self.n_arms)]
        self.total = [np.zeros(1) for _ in range(self.n_arms)]
        self.confidence = np.zeros(self.n_arms)

    def reset_arm(self, arm):
        self.prob[arm], self.count[arm], self.total[arm] = np.ones(1), np.zeros(1), np.zeros(1)
        self.confidence[arm] = 0.0

    def update(self, arm, reward, noise_std, center):
        """Return None, or (mean, count) of the rewards since the change.

        `center` is a typical reward level, worth one pseudo-observation as the
        prior for a new level.
        """
        if noise_std <= 0:
            return None
        # A new hypothesis: the level changed just before this reward.
        prob = np.append(self.prob[arm] * (1 - self.hazard), self.hazard)
        count = np.append(self.count[arm], 0.0)
        total = np.append(self.total[arm], 0.0)

        mean = (center + total) / (count + 1)
        var = noise_std ** 2 * (1 + 1 / (count + 1))
        log_like = -0.5 * ((reward - mean) ** 2 / var + np.log(var))
        prob = prob * np.exp(log_like - log_like.max())
        prob /= prob.sum()
        count += 1
        total += reward

        if len(prob) > MAX_RUNS:
            keep = np.ones(len(prob), bool)
            keep[1 + np.argmin(prob[1:])] = False
            prob, count, total = prob[keep], count[keep], total[keep]
            prob /= prob.sum()

        self.prob[arm], self.count[arm], self.total[arm] = prob, count, total
        self.confidence[arm] = 1.0 - prob[0]
        if self.confidence[arm] < CONFIDENCE:
            return None
        start = 1 + np.argmax(prob[1:])
        return float(total[start] / count[start]), float(count[start])

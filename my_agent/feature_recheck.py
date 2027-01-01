"""Has an arm we are not pulling changed behind our back?"""

import numpy as np

CONFIDENCE = 0.9    # declare a change on a rechecked arm at this probability
MIN_PULLS = 3       # and never from fewer rechecks than this
CLEARED = 0.02      # below this the suspicion is dropped
KNOWN = 3.0         # observations needed before an arm counts as known well


class RecheckTracker:
    """
    For each arm, `stale` is the probability that it changed since we last knew
    it well. It grows on every step the arm is not pulled, at the rate the world
    has been changing so far, and each recheck updates it with Bayes' rule.

    Thompson Sampling then draws a suspected arm from "what a changed arm might
    be worth" with that probability. So arms are rechecked more often in worlds
    that change often, and mostly when they could plausibly be the best.
    """

    def __init__(self, n_arms, prior_interval, rate=1.0):
        self.n_arms = n_arms
        self.prior_interval = prior_interval
        self.rate = rate
        self.steps = 0
        self.alarms = 0
        self.clear()

    def clear(self):
        """After an alarm every arm is retried anyway, so start from no suspicion."""
        self.stale = np.zeros(self.n_arms)
        self.count = np.zeros(self.n_arms)   # rechecks since suspicion began
        self.total = np.zeros(self.n_arms)

    def settle(self, arm):
        """This arm's change has been dealt with."""
        self.stale[arm] = self.count[arm] = self.total[arm] = 0.0

    def alarm(self):
        self.alarms += 1
        self.clear()

    @property
    def hazard(self):
        """Estimated chance of a change per step."""
        return self.rate * (1 + self.alarms) / (self.prior_interval + self.steps)

    def _changed(self, policy):
        """Mean and evidence of each arm if it did change."""
        noise = policy.noise_std
        spread = max(np.ptp(policy.mean), noise / 2)
        prior = (policy.arm_std() / spread) ** 2 if spread > 0 else 1.0
        prior = np.maximum(prior, 1e-6) * np.ones(self.n_arms)
        evidence = prior + self.count
        return (prior * policy.mean.mean() + self.total) / evidence, evidence

    def observe(self, arm, reward, policy):
        """Call before the policy learns from `reward`. Returns None or, if the arm
        has changed, (mean, count) of its rewards since suspicion began."""
        self.steps += 1
        change = None
        noise, known = policy.noise_std, policy.evidence[arm]
        if self.stale[arm] > 0 and noise > 0 and known > 0:
            noise = float(policy.arm_std(arm))
            mean, evidence = self._changed(policy)
            same = _likelihood(reward, policy.mean[arm], noise ** 2 * (1 + 1 / known))
            changed = _likelihood(reward, mean[arm], noise ** 2 * (1 + 1 / evidence[arm]))
            p = self.stale[arm]
            weight = p * changed + (1 - p) * same
            p = p * changed / weight if weight > 0 else 1.0
            self.count[arm] += 1
            self.total[arm] += reward
            if p < CLEARED:
                p = self.count[arm] = self.total[arm] = 0.0
            self.stale[arm] = p
            if p >= CONFIDENCE and self.count[arm] >= MIN_PULLS:
                change = float(self.total[arm] / self.count[arm]), float(self.count[arm])
        grown = self.stale + (1 - self.stale) * min(1.0, self.hazard)
        grown[arm] = self.stale[arm]
        # An arm we barely know is still being learned; it cannot be out of date.
        self.stale = np.where((policy.evidence >= KNOWN) | (self.stale > 0), grown, 0.0)
        return change

    def redraw(self, draws, policy, rng):
        """Raise the draws of arms that, this time, are assumed to have changed.
        Only a change for the better matters for an arm we are not relying on."""
        suspect = rng.random(self.n_arms) < self.stale
        if not suspect.any():
            return draws
        mean, evidence = self._changed(policy)
        changed = rng.normal(mean, policy.arm_std() / np.sqrt(evidence))
        return np.where(suspect, np.maximum(draws, changed), draws)


def _likelihood(x, mean, var):
    return np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(var)

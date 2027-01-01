"""Thompson Sampling with evidence that can fade or be reset."""

import math

import numpy as np

# Stop the noise estimate from becoming immovable, in case noise also changes.
MAX_NOISE_EVIDENCE = 500.0
# An arm's own noise estimate is blended with the shared one, which is worth
# this many observations.
NOISE_PRIOR = 5.0
# Repeat pulls needed before the noise estimate is used (fewer with fewer arms).
NOISE_WARMUP = 5


class ThompsonPolicy:
    """
    Normal rewards with an unknown mean and noise level per arm (a
    Normal-Inverse-Gamma model). Each arm's variance is pulled towards the
    variance pooled over all arms until it has enough data of its own.

    `evidence` is how many observations each arm's estimate is worth. A little
    known arm (untried, reset or stale) is judged by how arms usually pay, so
    with many arms the agent does not have to try every one again.
    """

    def __init__(self, n_arms, memory, carry_over):
        self.n_arms = n_arms
        self.fade = 1.0 - 1.0 / memory
        self.carry_over = carry_over
        self.mean = np.zeros(n_arms)
        self.evidence = np.zeros(n_arms)
        self.noise_ss = 0.0
        self.noise_dof = 0.0
        self.arm_ss = np.zeros(n_arms)
        self.arm_dof = np.zeros(n_arms)

    @property
    def noise_std(self):
        if self.noise_dof == 0:
            return 0.0
        return math.sqrt(self.noise_ss / self.noise_dof)

    def arm_std(self, arm=slice(None)):
        """Noise level of one arm, or of every arm."""
        pooled = self.noise_std ** 2
        return np.sqrt((self.arm_ss[arm] + NOISE_PRIOR * pooled)
                       / (self.arm_dof[arm] + NOISE_PRIOR))

    @property
    def noise_ready(self):
        return self.noise_dof >= min(self.n_arms, NOISE_WARMUP)

    def choose(self, rng, exploration=1.0, recheck=None):
        """`exploration` > 1 widens every arm's posterior for this choice. `recheck`
        may replace the draws of arms that could have changed unseen."""
        if not self.noise_ready or self.noise_ss == 0:
            # Pull an arm twice to learn the noise, then move to the next.
            once = np.flatnonzero((self.evidence > 0) & (self.evidence < 2))
            return int(once[0]) if len(once) else int(np.argmin(self.evidence))
        # Each arm's own scale, with the uncertainty of the pooled estimate: using
        # each arm's few observations for that too would add exploration.
        variance = self.arm_std() ** 2 * self.noise_dof / rng.chisquare(self.noise_dof)
        mean, evidence = self._with_prior(variance)
        draws = rng.normal(mean, exploration * np.sqrt(variance / evidence))
        if recheck is not None:
            draws = recheck.redraw(draws, self, rng)
        return int(np.argmax(draws))

    def _with_prior(self, variance):
        """Shrink each estimate towards the typical arm, by as much as it is
        uncertain. The spread between arms is estimated from the arms tried."""
        seen = self.evidence > 0
        means = self.mean[seen]
        centre = means.mean()
        error = np.mean(variance[seen] / np.maximum(self.evidence[seen], 1))
        spread = max(means.var() - error, self.noise_std ** 2 / 4)
        if spread == 0:
            return self.mean, np.maximum(self.evidence, 1)
        weight = variance / spread
        evidence = self.evidence + weight
        return (self.evidence * self.mean + weight * centre) / evidence, evidence

    def standardize(self, arm, reward):
        """Gap between reward and estimate in noise units, or None if unknown."""
        if not self.noise_ready or self.evidence[arm] <= 0:
            return None
        spread = float(self.arm_std(arm)) * math.sqrt(1.0 + 1.0 / self.evidence[arm])
        gap = reward - self.mean[arm]
        if spread == 0:
            return 0.0 if gap == 0 else math.copysign(math.inf, gap)
        return gap / spread

    def update(self, arm, reward):
        n = self.evidence[arm]
        gap = reward - self.mean[arm]
        if n >= 1:
            self.arm_ss[arm] += gap * gap * n / (n + 1)
            self.arm_dof[arm] += 1
            if self.arm_dof[arm] > MAX_NOISE_EVIDENCE:
                self.arm_ss[arm] *= MAX_NOISE_EVIDENCE / self.arm_dof[arm]
                self.arm_dof[arm] = MAX_NOISE_EVIDENCE
            self.noise_ss += gap * gap * n / (n + 1)
            self.noise_dof += 1
            if self.noise_dof > MAX_NOISE_EVIDENCE:
                self.noise_ss *= MAX_NOISE_EVIDENCE / self.noise_dof
                self.noise_dof = MAX_NOISE_EVIDENCE
        # What we know about arms we are not pulling slowly goes out of date.
        self.evidence *= self.fade
        self.evidence[arm] = n + 1
        self.mean[arm] += gap / (n + 1)

    def soften(self, arm, mean, count):
        """
        Soft reset after a change was detected on `arm`. That arm restarts from
        its post-change rewards. The others keep their estimates as a weak hint
        worth `carry_over` observations, so each is re-tried straight away.
        """
        self.recheck_all()
        self.mean[arm] = mean
        self.evidence[arm] = count

    def replace(self, arm, mean, count):
        """Only `arm` changed: restart it and leave the others alone."""
        self.mean[arm] = mean
        self.evidence[arm] = count

    def recheck_all(self):
        self.evidence = np.minimum(self.evidence, self.carry_over)

    def snapshot_before(self, arm, mean, count):
        """Estimates with `arm`'s post-change rewards taken back out."""
        old_mean, old_evidence = self.mean.copy(), self.evidence.copy()
        left = old_evidence[arm] - count
        if left >= 1:
            old_mean[arm] = (old_mean[arm] * old_evidence[arm] - mean * count) / left
            old_evidence[arm] = left
        else:
            old_evidence[arm] = 0.0
        return old_mean, old_evidence

    def warm_start(self, mean, evidence):
        """Adopt a remembered regime wherever it knows more than we do."""
        better = evidence > self.evidence
        self.mean[better] = mean[better]
        self.evidence[better] = evidence[better]

"""Thompson Sampling with evidence that can fade or be reset."""

import math

import numpy as np

# Stop the noise estimate from becoming immovable, in case noise also changes.
MAX_NOISE_EVIDENCE = 500.0
# An arm's own noise estimate is blended with the shared one, which is worth
# this many observations.
NOISE_PRIOR = 5.0


class ThompsonPolicy:
    """
    Normal rewards with an unknown mean and noise level per arm (a
    Normal-Inverse-Gamma model). Each arm's variance is pulled towards the
    variance pooled over all arms until it has enough data of its own.

    `evidence` is how many observations each arm's estimate is worth. An arm with
    less than one observation's worth is always pulled next, so every arm gets
    tried at the start, after a reset, and once its estimate has gone stale.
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

    def choose(self, rng, exploration=1.0, recheck=None):
        """`exploration` > 1 widens every arm's posterior for this choice. `recheck`
        may replace the draws of arms that could have changed unseen."""
        # Until there is a noise estimate, a second look at each arm is needed.
        needed = 1.0 if self.noise_dof >= self.n_arms else 2.0
        starved = np.flatnonzero(self.evidence < needed)
        if len(starved):
            return int(starved[np.argmin(self.evidence[starved])])
        # Each arm's own scale, with the uncertainty of the pooled estimate: using
        # each arm's few observations for that too would add exploration.
        variance = self.arm_std() ** 2 * self.noise_dof / rng.chisquare(self.noise_dof)
        std = exploration * np.sqrt(variance / self.evidence)
        draws = rng.normal(self.mean, std)
        if recheck is not None:
            draws = recheck.redraw(draws, self, rng)
        return int(np.argmax(draws))

    def standardize(self, arm, reward):
        """Gap between reward and estimate in noise units, or None if unknown."""
        if self.noise_dof < self.n_arms or self.evidence[arm] <= 0:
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

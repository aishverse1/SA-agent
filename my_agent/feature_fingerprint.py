"""Remember past regimes and recognize them when they come back."""

import numpy as np

MAX_REGIMES = 12
MATCH_CONFIDENCE = 0.9
MAX_WARM_EVIDENCE = 20.0   # so a wrong match can still be unlearned


class FingerprintLibrary:
    """
    A fingerprint is the per-arm reward estimates of a regime plus how many
    observations back each one. After an alarm, every new reward updates the
    probability of each stored regime against "this is a new regime".

    Comparing likelihoods, rather than cosine similarity of softmaxed means, takes
    uncertainty into account and does not depend on the scale of the rewards.
    """

    def __init__(self, n_arms):
        self.n_arms = n_arms
        self.means = []
        self.evidence = []
        self.tracking = False
        self.matched = None

    def remember(self, mean, evidence):
        """Store the regime that just ended, or refresh it if it was a known one."""
        if evidence.sum() < 5 * self.n_arms or np.any(evidence <= 0):
            return
        if self.tracking:
            best = int(np.argmax(self.probabilities()))
            if best > 0:
                k = best - 1
                better = evidence > self.evidence[k]
                self.means[k][better] = mean[better]
                self.evidence[k][better] = evidence[better]
                return
        self.means.append(mean.copy())
        self.evidence.append(evidence.copy())
        if len(self.means) > MAX_REGIMES:
            del self.means[0], self.evidence[0]

    def start(self, center):
        """Begin matching a new segment against everything stored."""
        self.matched = None
        self.tracking = len(self.means) > 0
        if not self.tracking:
            return
        # Row 0 is "a new regime": only a vague prior around a typical reward.
        prior_ev = np.vstack([np.zeros(self.n_arms)] + self.evidence)
        prior_mean = np.vstack([np.zeros(self.n_arms)] + self.means)
        self.ev = prior_ev + 1.0
        self.mu = (prior_ev * prior_mean + center) / self.ev
        self.log_like = np.zeros(len(self.ev))

    def observe(self, arm, mean, count, noise_std):
        """Add `count` rewards averaging `mean` from `arm`."""
        if not self.tracking or noise_std <= 0:
            return
        ev, mu = self.ev[:, arm], self.mu[:, arm]
        var = noise_std ** 2 * (1 / ev + 1 / count)
        self.log_like -= 0.5 * ((mean - mu) ** 2 / var + np.log(var))
        self.mu[:, arm] = (ev * mu + count * mean) / (ev + count)
        self.ev[:, arm] = ev + count

    def probabilities(self):
        p = np.exp(self.log_like - self.log_like.max())
        return p / p.sum()

    def match(self):
        """Return (regime index, probability, mean, evidence) once, or None."""
        if not self.tracking or self.matched is not None:
            return None
        p = self.probabilities()
        best = int(np.argmax(p))
        if best == 0 or p[best] < MATCH_CONFIDENCE:
            return None
        self.matched = best - 1
        return (self.matched, float(p[best]), self.mu[best].copy(),
                np.minimum(self.ev[best], MAX_WARM_EVIDENCE))

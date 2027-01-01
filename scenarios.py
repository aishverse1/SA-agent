"""Environments that differ from the sandbox, for checking generalization."""

import numpy as np

from env.hidden_markov_bandit import HiddenMarkovBanditEnv, Regime, RegimeChain
from sandbox_env import EPISODE_LENGTH, make_sandbox_env


def stationary(seed):
    """Sandbox regimes, but the starting regime never changes."""
    regimes = make_sandbox_env().chain.regimes
    chain = RegimeChain(regimes=regimes, transition_matrix=np.eye(len(regimes)))
    return HiddenMarkovBanditEnv(chain, episode_length=EPISODE_LENGTH, seed=seed)


def random_env(n_arms=5, gap=0.6, std=1.0, duration=333, n_regimes=3, scale=1.0,
               shift=0.0):
    """Regimes are drawn fresh for every seed. The best arm leads by `gap` and the
    others are spread over a further `gap` below; consecutive regimes always have
    different best arms."""
    def make(seed):
        rng = np.random.default_rng([seed, 2])
        k = min(n_regimes, n_arms)
        best_arms = rng.permutation(n_arms)[:k]
        regimes = []
        for i, best in enumerate(best_arms):
            means = rng.uniform(0, gap, n_arms)
            means[best] = 2 * gap
            regimes.append(Regime(str(i), list(shift + scale * means), std * scale))
        return _env(regimes, duration, seed)
    return make


def quiet_riser(seed):
    """Arm 0 never changes; in half the regimes another arm overtakes it."""
    base = [1.0, 0.2, 0.3, 0.1, 0.4]
    risen = [1.0, 0.2, 1.8, 0.1, 0.4]
    return _env([Regime("base", base), Regime("risen", risen)], 333, seed)


def random_riser(seed):
    """Like quiet_riser, but the arms and the size of the rise differ per seed."""
    rng = np.random.default_rng([seed, 3])
    base = rng.uniform(0, 0.5, 5)
    best, riser = rng.permutation(5)[:2]
    base[best] = 1.0
    risen = base.copy()
    risen[riser] = 1.0 + rng.uniform(0.5, 1.2)
    return _env([Regime("base", list(base)), Regime("risen", list(risen))], 333, seed)


class CustomRewardEnv(HiddenMarkovBanditEnv):
    """The provided environment with a different way of drawing rewards. Regime
    switches still come from the parent class."""

    def __init__(self, chain, draw, **kwargs):
        super().__init__(chain, **kwargs)
        self.draw = draw
        self.reward_rng = np.random.default_rng([kwargs["seed"], 4])

    def step(self, action):
        obs, _, done, info = super().step(action)
        means = self.chain.regimes[self._regime_id].means
        return obs, float(self.draw(self.reward_rng, means[action], action)), done, info


def uneven_noise(seed):
    """Two arms are fifteen times noisier than the other three."""
    stds = [0.2, 0.2, 3.0, 3.0, 0.2]
    regimes = [Regime(str(best), [1.5 if arm == best else 0.5 for arm in range(5)])
               for best in (0, 1, 3)]
    return _env(regimes, 333, seed,
                draw=lambda rng, mean, arm: rng.normal(mean, stds[arm]))


def win_lose(seed):
    """Rewards are 0 or 1; an arm's mean is its chance of winning."""
    regimes = [Regime(str(best), [0.7 if arm == best else 0.3 for arm in range(5)])
               for best in (0, 1, 3)]
    return _env(regimes, 333, seed,
                draw=lambda rng, mean, arm: rng.random() < mean)


def _env(regimes, duration, seed, draw=None):
    k = len(regimes)
    matrix = np.full((k, k), 1 / duration / (k - 1))
    np.fill_diagonal(matrix, 1 - 1 / duration)
    chain = RegimeChain(regimes, matrix)
    if draw is not None:
        return CustomRewardEnv(chain, draw, episode_length=EPISODE_LENGTH, seed=seed)
    return HiddenMarkovBanditEnv(chain, episode_length=EPISODE_LENGTH, seed=seed)


CORE = {"sandbox": make_sandbox_env, "stationary": stationary}
GENERAL = {
    "3 arms": random_env(n_arms=3),
    "10 arms": random_env(n_arms=10),
    "small gaps": random_env(gap=0.25),
    "large gaps": random_env(gap=1.5),
    "frequent switches": random_env(duration=100),
    "rewards x100 + 500": random_env(scale=100, shift=500),
    "quiet riser": quiet_riser,
    "random riser": random_riser,
    "uneven noise": uneven_noise,
    "win/lose": win_lose,
    "50 arms": random_env(n_arms=50),
}
ALL = {**CORE, **GENERAL}

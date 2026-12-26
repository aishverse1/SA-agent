"""
SANDBOX environment. This is yours to build and test against as much as you
want -- unlimited episodes, no scoring, and an optional debug mode that
reveals ground truth so you can sanity-check your own detection logic.

IMPORTANT: this sandbox's specific regimes, transition matrix, arm count and
switch frequency are illustrative examples, NOT the exact configuration used
for final evaluation. The real eval:
  - may use a different number of arms
  - may use different reward gaps between arms (easier or harder to tell apart)
  - may switch more or less often, and more or fewer times per episode
  - will NEVER expose regime_id / regime_name / switched_this_step in info

Build an agent that generalizes -- detect distributional change from the
reward stream itself, don't hardcode thresholds tuned to this exact sandbox.

Usage:
    from sandbox_env import make_sandbox_env
    env = make_sandbox_env(seed=0, debug=True)
    obs = env.reset()
    obs, reward, done, info = env.step(action=2)
"""

import numpy as np
from env.hidden_markov_bandit import Regime, RegimeChain, HiddenMarkovBanditEnv

N_ARMS = 5
EPISODE_LENGTH = 1500

# Three example "worlds". In each, one arm is clearly best -- which arm that
# is changes across regimes, which is what your agent has to notice.
_REGIMES = [
    Regime(name="A", means=[1.0, 0.2, 0.3, 0.1, 0.4], std=1.0),
    Regime(name="B", means=[0.2, 0.3, 1.0, 0.1, 0.4], std=1.0),
    Regime(name="C", means=[0.3, 1.0, 0.2, 0.4, 0.1], std=1.0),
]

# Sticky self-transitions (~0.997) => expected regime duration ~333 steps,
# so a 1500-step episode sees roughly 3-5 switches. Off-diagonal mass split
# evenly among the other regimes.
_STICKY = 0.997
_OFFDIAG = (1 - _STICKY) / (len(_REGIMES) - 1)
_TRANSITION_MATRIX = np.full((len(_REGIMES), len(_REGIMES)), _OFFDIAG)
np.fill_diagonal(_TRANSITION_MATRIX, _STICKY)


def make_sandbox_env(seed: int = None, debug: bool = False) -> HiddenMarkovBanditEnv:
    """
    debug=True exposes info['regime_id'], info['regime_name'] and
    info['switched_this_step'] so you can plot/verify your detector against
    ground truth. Train and tune your final agent with debug=False so you're
    not accidentally relying on signal you won't have during evaluation.
    """
    chain = RegimeChain(regimes=_REGIMES, transition_matrix=_TRANSITION_MATRIX)
    return HiddenMarkovBanditEnv(
        chain=chain, episode_length=EPISODE_LENGTH, seed=seed, expose_regime=debug
    )

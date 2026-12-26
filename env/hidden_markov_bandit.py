"""
Core environment engine for PS1: "Detect silent environment change and adapt."

Framing: a multi-armed bandit whose underlying REGIME (which arm distribution
is active) evolves as a hidden Markov chain. The agent only ever sees
(action -> reward). It never observes the regime id. Reward means/std per
regime and the regime transition matrix define the "physics" of the world.

This same class is used by both:
  - sandbox_env.py   (participant-facing, regime switches visible in debug mode)
  - eval_harness.py  (organizer-only, regime switches and true means hidden)

Do not hand participants a version of this file with expose_regime hardcoded
True, or with a fixed seed/regime set matching the real eval — see sandbox_env.py
for how the participant-facing wrapper deliberately differs from eval.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class Regime:
    """One 'world state': a reward mean (and std) per arm."""
    name: str
    means: List[float]
    std: float = 1.0


@dataclass
class RegimeChain:
    """
    A hidden Markov chain over regimes. transition_matrix[i][j] = P(next
    regime = j | current regime = i). Rows must sum to 1. High self-transition
    probabilities (e.g. 0.995) give 'sticky' regimes that persist for a while
    before switching -- this is what makes switches feel like discrete
    'environment changed' events rather than constant noise.
    """
    regimes: List[Regime]
    transition_matrix: np.ndarray  # shape (n_regimes, n_regimes)

    def __post_init__(self):
        assert self.transition_matrix.shape == (len(self.regimes), len(self.regimes))
        row_sums = self.transition_matrix.sum(axis=1)
        assert np.allclose(row_sums, 1.0), "transition_matrix rows must sum to 1"


class HiddenMarkovBanditEnv:
    """
    Non-contextual bandit with n_arms arms. At every step, the hidden regime
    may transition according to RegimeChain. Reward for the chosen arm is
    drawn from that regime's Normal(mean, std).

    obs returned to the agent is always None (there is no state to observe --
    the whole point is that the agent must infer change from the reward
    stream, not from an observation).

    info dict contains only 'step' and 'switched_this_step' (bool) UNLESS
    expose_regime=True, in which case it also contains 'regime_id' and
    'regime_name'. Sandbox mode may set this True for teams to sanity-check
    their detection logic offline; the real eval harness always runs with
    expose_regime=False.
    """

    def __init__(
        self,
        chain: RegimeChain,
        episode_length: int = 1000,
        seed: Optional[int] = None,
        expose_regime: bool = False,
    ):
        self.chain = chain
        self.n_arms = len(chain.regimes[0].means)
        for r in chain.regimes:
            assert len(r.means) == self.n_arms, "all regimes must have same n_arms"
        self.episode_length = episode_length
        self.expose_regime = expose_regime
        self.rng = np.random.default_rng(seed)

        self._t = 0
        self._regime_id = 0
        # bookkeeping the eval harness reads via get_episode_log(); not passed to agent
        self._switch_steps: List[int] = []
        self._regime_history: List[int] = []

    def reset(self) -> None:
        self._t = 0
        self._regime_id = int(self.rng.integers(len(self.chain.regimes)))
        self._switch_steps = []
        self._regime_history = [self._regime_id]
        return None  # obs

    def step(self, action: int) -> Tuple[None, float, bool, dict]:
        assert 0 <= action < self.n_arms, f"action {action} out of range"
        assert self._t < self.episode_length, "step() called after episode end; call reset()"

        prev_regime = self._regime_id
        probs = self.chain.transition_matrix[self._regime_id]
        self._regime_id = int(self.rng.choice(len(self.chain.regimes), p=probs))
        switched = self._regime_id != prev_regime
        if switched:
            self._switch_steps.append(self._t)
        self._regime_history.append(self._regime_id)

        regime = self.chain.regimes[self._regime_id]
        reward = float(self.rng.normal(regime.means[action], regime.std))

        self._t += 1
        done = self._t >= self.episode_length

        info = {"step": self._t, "switched_this_step": switched}
        if self.expose_regime:
            info["regime_id"] = self._regime_id
            info["regime_name"] = regime.name

        return None, reward, done, info

    # --- organizer/debug-only helpers, not part of the agent-facing API ---

    def true_optimal_arm(self) -> int:
        """Best arm under the CURRENT regime. For scoring/regret only."""
        return int(np.argmax(self.chain.regimes[self._regime_id].means))

    def get_episode_log(self) -> dict:
        """Ground truth for scoring. Never expose this to an agent."""
        return {
            "switch_steps": list(self._switch_steps),
            "regime_history": list(self._regime_history),
        }

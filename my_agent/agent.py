"""Self-adapting bandit agent: detect, remember, act."""

import numpy as np

from agent_interface import BaseAgent
from my_agent.detector import CusumDetector
from my_agent.feature_bocpd import BocpdDetector
from my_agent.feature_fingerprint import FingerprintLibrary
from my_agent.feature_recheck import RecheckTracker
from my_agent.feature_uncertainty import UncertaintyIndex
from my_agent.feature_velocity import VelocityTracker
from my_agent.logger import EventLog
from my_agent.policy import ThompsonPolicy

FEATURES = ("bocpd", "fingerprint", "velocity", "uncertainty", "recheck")
# "recheck" is optional: it helps when an unused arm can improve on its own, and
# costs reward in several other settings (see ROADMAP.md).
DEFAULT_FEATURES = tuple(f for f in FEATURES if f != "recheck")


class MyAgent(BaseAgent):
    """
    alarm_interval  Target number of pulls between false alarms.
    memory          Steps over which knowledge of an unpulled arm fades.
    carry_over      How many observations an old estimate is worth after a reset.
    features        Which optional parts are on (see FEATURES, DEFAULT_FEATURES).
    velocity_boost  Largest extra exploration the velocity dial can add.
    recheck_rate    Scales how quickly unpulled arms become suspect.

    After an episode, `print(agent.log)` explains every alarm.
    """

    def __init__(self, n_arms, alarm_interval=1000, memory=1000, carry_over=0.25,
                 features=DEFAULT_FEATURES, velocity_boost=0.25, recheck_rate=0.5):
        super().__init__(n_arms)
        unknown = set(features) - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown features: {sorted(unknown)}")
        self.alarm_interval = alarm_interval
        self.memory = memory
        self.carry_over = carry_over
        self.features = frozenset(features)
        self.velocity_boost = velocity_boost
        self.recheck_rate = recheck_rate
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self):
        on = self.features
        self.policy = ThompsonPolicy(self.n_arms, self.memory, self.carry_over)
        self.cusum = CusumDetector(self.n_arms, self.alarm_interval)
        self.bocpd = (BocpdDetector(self.n_arms, self.alarm_interval)
                      if "bocpd" in on else None)
        self.library = FingerprintLibrary(self.n_arms) if "fingerprint" in on else None
        self.velocity = VelocityTracker() if "velocity" in on else None
        self.uncertainty = UncertaintyIndex(self.n_arms) if "uncertainty" in on else None
        self.recheck = (RecheckTracker(self.n_arms, self.alarm_interval, self.recheck_rate)
                        if "recheck" in on else None)
        self.log = EventLog()
        self.step = 0
        self.change_points = []  # steps at which a change was declared

    def act(self):
        exploration = 1.0
        if self.velocity:
            exploration += self.velocity_boost * self.velocity.level
        return self.policy.choose(self.rng, exploration, self.recheck)

    def update(self, action, reward):
        z = self.policy.standardize(action, reward)
        rechecked = (self.recheck.observe(action, reward, self.policy)
                     if self.recheck else None)
        self.policy.update(action, reward)
        confused = self.uncertainty.update(action) if self.uncertainty else False
        if z is not None:
            if self.velocity:
                self.velocity.update(z)
            source, change = self._detect(action, z, reward)
            if change is not None:
                self._handle_change(source, action, *change)
            elif rechecked is not None:
                self._handle_recheck(action, *rechecked)
            else:
                if self.library:
                    self.library.observe(action, reward, 1.0, self.policy.arm_std(action))
                if confused:
                    self._handle_confusion()
            self._recall()
        self.step += 1

    def _detect(self, arm, z, reward):
        """Both detectors always see the reward; either can raise the alarm."""
        cusum = self.cusum.update(arm, z, reward)
        bocpd = None
        if self.bocpd:
            bocpd = self.bocpd.update(arm, reward, float(self.policy.arm_std(arm)), self._center())
        if bocpd is not None:
            return ("CUSUM + BOCPD" if cusum is not None else "BOCPD"), bocpd
        return "CUSUM", cusum

    def _center(self):
        return float(self.policy.mean.mean())

    def _handle_change(self, source, arm, mean, count):
        old_mean, old_evidence = self.policy.snapshot_before(arm, mean, count)
        self.log.change(self.step, source, arm, float(old_mean[arm]), mean, count)
        if self.library:
            self.library.remember(old_mean, old_evidence)
            self.library.start(self._center())
            self.library.observe(arm, mean, count, self.policy.arm_std(arm))
        self.policy.soften(arm, mean, count)
        self._after_alarm()

    def _handle_recheck(self, arm, mean, count):
        """An arm we were not relying on has changed: update that arm alone."""
        old_mean, old_evidence = self.policy.snapshot_before(arm, mean, count)
        if self.library:
            self.library.remember(old_mean, old_evidence)
        self.log.rechecked(self.step, arm, float(old_mean[arm]), mean, count)
        self.policy.replace(arm, mean, count)
        self.recheck.settle(arm)
        self.cusum.reset_arm(arm)
        if self.bocpd:
            self.bocpd.reset_arm(arm)
        if self.library:
            self.library.start(self._center())
            self.library.observe(arm, mean, count, self.policy.arm_std(arm))
        self.change_points.append(self.step)

    def _handle_confusion(self):
        self.log.confused(self.step, self.uncertainty.value)
        if self.library:
            self.library.remember(self.policy.mean, self.policy.evidence)
            self.library.start(self._center())
        self.policy.recheck_all()
        self._after_alarm()

    def _after_alarm(self):
        self.cusum.reset()
        if self.recheck:
            self.recheck.alarm()
        if self.bocpd:
            self.bocpd.reset()
        if self.velocity:
            self.velocity.settle()
        if self.uncertainty:
            self.uncertainty.reset()
        self.change_points.append(self.step)

    def _recall(self):
        match = self.library.match() if self.library else None
        if match is not None:
            regime, probability, mean, evidence = match
            self.policy.warm_start(mean, evidence)
            self.log.recognized(self.step, regime, probability)

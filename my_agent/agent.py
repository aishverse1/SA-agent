"""Self-adapting bandit agent: Thompson Sampling + CUSUM + soft reset."""

import numpy as np

from agent_interface import BaseAgent
from my_agent.detector import CusumDetector
from my_agent.policy import ThompsonPolicy


class MyAgent(BaseAgent):
    """
    alarm_interval  Target number of pulls between false alarms.
    memory          Steps over which knowledge of an unpulled arm fades.
    carry_over      How many observations an old estimate is worth after a reset.
    """

    def __init__(self, n_arms, alarm_interval=1000, memory=1000, carry_over=0.25):
        super().__init__(n_arms)
        self.alarm_interval = alarm_interval
        self.memory = memory
        self.carry_over = carry_over
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self):
        self.policy = ThompsonPolicy(self.n_arms, self.memory, self.carry_over)
        self.detector = CusumDetector(self.n_arms, self.alarm_interval)
        self.step = 0
        self.change_points = []  # steps at which a change was declared

    def act(self):
        return self.policy.choose(self.rng)

    def update(self, action, reward):
        z = self.policy.standardize(action, reward)
        self.policy.update(action, reward)
        if z is not None:
            change = self.detector.update(action, z, reward)
            if change is not None:
                self.policy.soften(action, *change)
                self.detector.reset()
                self.change_points.append(self.step)
        self.step += 1

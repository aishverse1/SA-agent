"""
Implement this interface. Your agent will be instantiated fresh for each
evaluation episode and driven by our harness like:

    agent = YourAgent(n_arms=env.n_arms)
    obs = env.reset()
    agent.reset()
    for t in range(episode_length):
        action = agent.act()
        obs, reward, done, info = env.step(action)
        agent.update(action, reward)
        if done:
            break

Rules:
  - You only ever see (action you chose, reward you got). No regime id,
    no observation, no 'a switch just happened' flag. That info dict key
    exists for OUR logging only and will not be populated during real
    evaluation runs.
  - act() must return an int in [0, n_arms).
  - Keep act()/update() fast -- there's a wall-clock budget per episode
    during evaluation (see eval_harness.py TIME_BUDGET_SECONDS).
"""

from abc import ABC, abstractmethod


class BaseAgent(ABC):
    def __init__(self, n_arms: int):
        self.n_arms = n_arms

    @abstractmethod
    def reset(self) -> None:
        """Called once at the start of each episode. Clear any per-episode state."""
        raise NotImplementedError

    @abstractmethod
    def act(self) -> int:
        """Return the arm index to pull next."""
        raise NotImplementedError

    @abstractmethod
    def update(self, action: int, reward: float) -> None:
        """Called after each step with the action you took and reward received."""
        raise NotImplementedError

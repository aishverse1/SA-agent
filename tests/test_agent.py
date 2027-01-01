"""Run with: python -m unittest discover -s tests"""

import unittest
import warnings

import numpy as np

from baselines import DiscountedUCB, SlidingWindowUCB
from demo import Simulation
from evaluate import run_episode
from my_agent import MyAgent
from my_agent.agent import FEATURES
from scenarios import ALL


def drive(agent, reward, steps=500):
    actions = []
    for t in range(steps):
        arm = agent.act()
        assert 0 <= arm < agent.n_arms
        agent.update(arm, reward(arm, t))
        actions.append(arm)
    return actions


def noisy(best_at, seed=0):
    """Rewards with noise 1; arm `best_at(t)` pays 2 more than the others."""
    rng = np.random.default_rng(seed)
    return lambda arm, t: float(rng.normal(2.0 * (arm == best_at(t)), 1.0))


class AgentTests(unittest.TestCase):
    def agent(self, n_arms=5, **kwargs):
        agent = MyAgent(n_arms, **kwargs)
        agent.rng = np.random.default_rng(1)
        return agent

    def test_any_number_of_arms_and_any_feature_set(self):
        for n_arms in (1, 2, 5, 50):
            for features in ((), FEATURES):
                drive(self.agent(n_arms, features=features), noisy(lambda t: 0))

    def test_unknown_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            MyAgent(3, features=("nonsense",))

    def test_identical_rewards_give_no_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            drive(self.agent(), lambda arm, t: 0.0)
            drive(self.agent(), lambda arm, t: float(arm == 1 and t > 100))

    def test_finds_the_best_arm_and_follows_a_change(self):
        agent = self.agent()
        actions = drive(agent, noisy(lambda t: 1 if t < 400 else 3), steps=800)
        self.assertGreater(actions[300:400].count(1), 80)
        self.assertGreater(actions[700:].count(3), 80)
        self.assertTrue(any(400 <= step < 550 for step in agent.change_points))
        self.assertIn("arm", str(agent.log))

    def test_reset_forgets_everything(self):
        agent = self.agent()
        drive(agent, noisy(lambda t: 0))
        agent.reset()
        self.assertEqual((agent.step, agent.change_points, agent.log.events), (0, [], []))
        self.assertEqual(agent.policy.evidence.sum(), 0)


class BaselineAndScenarioTests(unittest.TestCase):
    def test_forgetting_baselines_follow_a_change(self):
        for cls in (DiscountedUCB, SlidingWindowUCB):
            actions = drive(cls(5), noisy(lambda t: 1 if t < 400 else 3), steps=800)
            self.assertGreater(actions[700:].count(3), 70, cls.__name__)

    def test_every_scenario_runs(self):
        for name, make_env in ALL.items():
            with self.subTest(name):
                self.assertTrue(np.isfinite(run_episode(MyAgent, make_env, 0)["regret"]))

    def test_demo_simulation(self):
        sim = Simulation(seed=0)
        sim.step(300)
        best = int(np.argmax(sim.means))
        sim.change()
        self.assertNotEqual(int(np.argmax(sim.means)), best)
        sim.step(10_000)
        state = sim.state()
        self.assertEqual(state["step"], state["max_steps"])
        self.assertEqual(state["changes"], [300])


if __name__ == "__main__":
    unittest.main()

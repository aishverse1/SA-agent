"""
Benchmark agents on episodes whose ground truth is hidden from the agent.

    python evaluate.py                                    # random + baseline
    python evaluate.py --agent my_agent.agent:MyAgent     # add your agent
    python evaluate.py --split test --episodes 200        # final numbers only

Metrics
  regret       Sum over steps of (best arm's true mean - chosen arm's true mean).
               Uses true means, not noisy rewards. Lower is better.
  recovery     After a switch that changes the best arm: steps until the agent
               starts a run of RECOVERY_WINDOW steps in which it pulls the new
               best arm at least RECOVERY_RATE of the time. If the next switch or
               the episode end comes first, it counts as "not recovered".
  false alarms Only for agents exposing `change_points`, a list of 0-based step
               indices (the number of update() calls completed before the one
               that raised the alarm). The first alarm within DETECTION_WINDOW
               steps of a switch is a detection; every other alarm is false.
  agent time   Seconds per episode spent inside the agent.

Tune on --split tune. Use --split test only for numbers you report.
"""

import argparse
import importlib
import json
import time

import numpy as np

from agent_interface import BaseAgent
from baseline_agent import EpsilonGreedyNoAdaptation
from env.hidden_markov_bandit import HiddenMarkovBanditEnv, RegimeChain
from sandbox_env import EPISODE_LENGTH, make_sandbox_env

RECOVERY_WINDOW = 20
RECOVERY_RATE = 0.8
DETECTION_WINDOW = 150
SPLIT_START = {"tune": 0, "test": 1_000_000}


class RandomAgent(BaseAgent):
    """Floor for the benchmark: any useful agent must beat this."""

    def __init__(self, n_arms):
        super().__init__(n_arms)
        self.rng = np.random.default_rng()

    def reset(self):
        pass

    def act(self):
        return int(self.rng.integers(self.n_arms))

    def update(self, action, reward):
        pass


def make_stationary_env(seed):
    """Sandbox regimes, but the starting regime never changes."""
    regimes = make_sandbox_env().chain.regimes
    chain = RegimeChain(regimes=regimes, transition_matrix=np.eye(len(regimes)))
    return HiddenMarkovBanditEnv(chain, episode_length=EPISODE_LENGTH, seed=seed)


SCENARIOS = {"sandbox": make_sandbox_env, "stationary": make_stationary_env}


def run_episode(agent_cls, make_env, seed):
    env = make_env(seed=seed)
    agent = agent_cls(n_arms=env.n_arms)
    # Repeatable runs for agents that keep their generator in `self.rng`.
    # Seeded separately from the environment so the two streams are unrelated.
    if hasattr(agent, "rng"):
        agent.rng = np.random.default_rng([seed, 1])
    env.reset()

    agent_time = 0.0
    start = time.perf_counter()
    agent.reset()
    agent_time += time.perf_counter() - start

    actions = []
    done = False
    while not done:
        start = time.perf_counter()
        action = agent.act()
        agent_time += time.perf_counter() - start

        _, reward, done, _ = env.step(action)
        actions.append(action)

        start = time.perf_counter()
        agent.update(action, reward)
        agent_time += time.perf_counter() - start

    log = env.get_episode_log()
    # Entry 0 is the state before the first step; entry t + 1 produced reward t.
    regimes = np.array(log["regime_history"][1:])
    means = np.array([r.means for r in env.chain.regimes])
    alarms = getattr(agent, "change_points", None)
    return score_episode(np.array(actions), regimes, means, log["switch_steps"],
                         alarms, agent_time)


def score_episode(actions, regimes, means, switches, alarms, agent_time):
    n_steps = len(actions)
    best = means.argmax(axis=1)[regimes]
    regret = means.max(axis=1)[regimes] - means[regimes, actions]
    hits = actions == best

    # None = not recovered.
    recoveries = []
    ends = list(switches[1:]) + [n_steps]
    for start, end in zip(switches, ends):
        if start == 0 or best[start] == best[start - 1]:
            continue
        if end - start < RECOVERY_WINDOW:
            continue  # too short for recovery to be measurable
        rates = np.convolve(hits[start:end], np.ones(RECOVERY_WINDOW), "valid")
        ok = np.flatnonzero(rates >= RECOVERY_RATE * RECOVERY_WINDOW - 1e-9)
        recoveries.append(int(ok[0]) if len(ok) else None)

    result = {
        "regret": float(regret.sum()),
        "best_arm_rate": float(hits.mean()),
        "recoveries": recoveries,
        "agent_time": agent_time,
        "n_switches": len(switches),
        "delays": None,
        "false_alarms": None,
    }
    if alarms is not None:
        delays = []
        for start, end in zip(switches, ends):
            window_end = min(end, start + DETECTION_WINDOW)
            in_window = [a for a in alarms if start <= a < window_end]
            if in_window:
                delays.append(int(min(in_window) - start))
        result["delays"] = delays
        result["false_alarms"] = len(alarms) - len(delays)
    return result


def summarize(episodes):
    regret = np.array([e["regret"] for e in episodes])
    sem = regret.std(ddof=1) / np.sqrt(len(regret)) if len(regret) > 1 else 0.0
    recoveries = [r for e in episodes for r in e["recoveries"]]
    summary = {
        "regret_mean": float(regret.mean()),
        "regret_ci95": float(1.96 * sem),
        "best_arm_rate": float(np.mean([e["best_arm_rate"] for e in episodes])),
        "measured_switches": len(recoveries),
        "recovered_rate": None,
        "recovery_median": None,
        "agent_seconds_max": max(e["agent_time"] for e in episodes),
        "false_alarms_per_episode": None,
        "detected_rate": None,
        "detection_delay_median": None,
    }
    if recoveries:
        summary["recovered_rate"] = float(np.mean([r is not None for r in recoveries]))
        # Failures count as infinitely slow, so skipping hard switches can't
        # make an agent look fast. None = fewer than half recovered.
        median = np.median([np.inf if r is None else r for r in recoveries])
        summary["recovery_median"] = float(median) if np.isfinite(median) else None
    if episodes[0]["false_alarms"] is not None:
        summary["false_alarms_per_episode"] = float(
            np.mean([e["false_alarms"] for e in episodes]))
        delays = [d for e in episodes for d in e["delays"]]
        n_switches = sum(e["n_switches"] for e in episodes)
        if n_switches:
            summary["detected_rate"] = len(delays) / n_switches
        if delays:
            summary["detection_delay_median"] = float(np.median(delays))
    return summary


def print_table(scenario, rows):
    def show(value, fmt):
        return "-" if value is None else format(value, fmt)

    print(f"\n{scenario}")
    print(f"  {'agent':<28}{'regret (95% CI)':>18}{'best arm':>10}{'recovered':>11}"
          f"{'median steps':>14}{'detected':>10}{'delay':>7}{'false/ep':>10}{'max sec':>9}")
    for name, s in rows.items():
        regret = f"{s['regret_mean']:.1f} +/- {s['regret_ci95']:.1f}"
        median = s["recovery_median"]
        median = (f"{median:.0f}" if median is not None
                  else "never" if s["measured_switches"] else "-")
        print(f"  {name:<28}{regret:>18}{s['best_arm_rate']:>10.1%}"
              f"{show(s['recovered_rate'], '.1%'):>11}{median:>14}"
              f"{show(s['detected_rate'], '.1%'):>10}"
              f"{show(s['detection_delay_median'], '.0f'):>7}"
              f"{show(s['false_alarms_per_episode'], '.2f'):>10}"
              f"{s['agent_seconds_max']:>9.3f}")


def load_agent(spec):
    module, _, name = spec.partition(":")
    if not name:
        raise SystemExit(f"--agent must look like module:Class, got {spec!r}")
    return getattr(importlib.import_module(module), name)


def main():
    parser = argparse.ArgumentParser(description="Benchmark bandit agents.")
    parser.add_argument("--agent", action="append", default=[], metavar="MODULE:CLASS")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--split", choices=SPLIT_START, default="tune")
    parser.add_argument("--json", metavar="PATH", help="also save the summary here")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    agents = [RandomAgent, EpsilonGreedyNoAdaptation] + [load_agent(a) for a in args.agent]
    first = SPLIT_START[args.split]
    print(f"{args.episodes} episodes per scenario, {args.split} seeds")

    results = {}
    for scenario, make_env in SCENARIOS.items():
        results[scenario] = {
            cls.__name__: summarize([run_episode(cls, make_env, first + i)
                                     for i in range(args.episodes)])
            for cls in agents
        }
        print_table(scenario, results[scenario])

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"split": args.split, "episodes": args.episodes,
                       "results": results}, f, indent=2)


if __name__ == "__main__":
    main()

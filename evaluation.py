"""
Detection, false alarms, delay and regret for the agent, its parts and standard
methods, on the same `test` seeds. The demo page shows the saved results.

    python evaluation.py                 # writes evaluation.json (several minutes)
"""

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

from agent_interface import BaseAgent
from baseline_agent import EpsilonGreedyNoAdaptation
from baselines import DiscountedUCB
from evaluate import SPLIT_START, RandomAgent, score_episode
from my_agent.agent import MyAgent, DEFAULT_FEATURES as D
from scenarios import ALL, random_env

WORLDS = ("sandbox", "frequent switches", "stationary", "gradual", "noisy")

class UCB1(BaseAgent):
    """Classic UCB with no forgetting."""

    def reset(self): self.n = np.zeros(self.n_arms); self.m = np.zeros(self.n_arms)
    def act(self):
        if (self.n == 0).any(): return int(np.argmin(self.n))
        return int(np.argmax(self.m + np.sqrt(2 * np.log(self.n.sum()) / self.n)))
    def update(self, a, r): self.n[a] += 1; self.m[a] += (r - self.m[a]) / self.n[a]

class TS(UCB1):
    """Thompson Sampling with no forgetting."""

    def __init__(self, k):
        super().__init__(k); self.rng = np.random.default_rng(); self.reset()
    def act(self): return int(np.argmax(self.rng.normal(self.m, 1 / np.sqrt(self.n + 1))))

class BocpdOnly(MyAgent):
    """The agent with its CUSUM detector silenced."""

    def reset(self):
        super().reset()
        self.cusum.update = lambda *a: None

AGENTS = {
    "Random": RandomAgent, "UCB1": UCB1, "Thompson": TS,
    "Non-adaptive": EpsilonGreedyNoAdaptation, "Discounted UCB": DiscountedUCB,
    "CUSUM only": partial(MyAgent, features=()),
    "BOCPD only": partial(BocpdOnly, features=("bocpd",)),
    "CUSUM + reuse": partial(MyAgent, features=("fingerprint",)),
    "Full, no reuse": partial(MyAgent, features=tuple(f for f in D if f != "fingerprint")),
    "Full agent": MyAgent,
}

RAMP = 100
def play(agent_name, world, seed):
    """One episode. "gradual" blends sandbox regimes over RAMP steps; "noisy"
    doubles the reward noise."""
    env = (ALL["sandbox"] if world == "gradual" else
           random_env(std=2.0) if world == "noisy" else ALL[world])(seed=seed)
    agent = AGENTS[agent_name](env.n_arms)
    if hasattr(agent, "rng"): agent.rng = np.random.default_rng([seed, 1])
    env.reset(); agent.reset()
    noise = np.random.default_rng([seed, 5])
    regimes = env.chain.regimes
    current = np.array(regimes[env._regime_id].means, float)
    start, since, actions, regret, done = current, RAMP, [], 0.0, False
    previous = env._regime_id
    while not done:
        a = agent.act()
        _, reward, done, _ = env.step(a)
        now = env._regime_id
        target = np.array(regimes[now].means, float)
        if world == "gradual":
            if now != previous: start, since = current, 0
            since += 1
            current = start + (target - start) * min(1.0, since / RAMP)
            reward = float(noise.normal(current[a], regimes[now].std))
        else:
            current = target
        previous = now
        regret += current.max() - current[a]
        agent.update(a, reward); actions.append(a)
    log = env.get_episode_log()
    history = np.array(log["regime_history"][1:])
    means = np.array([r.means for r in regimes])
    alarms = getattr(agent, "change_points", None)
    e = score_episode(np.array(actions), history, means, log["switch_steps"], alarms, 0.0)
    return regret, e["n_switches"], None if alarms is None else (len(alarms), e["delays"])

def _run(job):
    return play(*job)


def summarize(block, full):
    """One agent's episodes, compared seed by seed with the full agent's."""
    n = len(block)
    regret = np.array([r[0] for r in block])
    diff = regret - full
    ci = lambda x: float(1.96 * x.std(ddof=1) / np.sqrt(n))
    row = {"regret": float(regret.mean()), "ci": ci(regret), "diff": float(diff.mean()),
           "diff_ci": ci(diff), "full_better": float(np.mean(diff > 0))}
    if block[0][2] is not None:
        delays = [d for r in block for d in r[2][1]]
        alarms = sum(r[2][0] for r in block)
        row.update(changes=sum(r[1] for r in block), detected=len(delays),
                   alarms=alarms, false=alarms - len(delays))
        if delays:
            row.update(delay=float(np.median(delays)), delay_p90=float(np.percentile(delays, 90)))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rest", type=float, default=15,
                        help="seconds to idle between worlds, to keep a laptop cool")
    parser.add_argument("--worlds", nargs="+", choices=WORLDS, default=list(WORLDS))
    parser.add_argument("--out", default="evaluation.json")
    args = parser.parse_args()
    n = args.episodes

    worlds = {}
    for i, world in enumerate(args.worlds):
        if i:
            time.sleep(args.rest)
        jobs = [(a, world, SPLIT_START["test"] + k) for a in AGENTS for k in range(n)]
        with Pool(args.workers) as pool:
            results = pool.map(_run, jobs, chunksize=5)
        full = np.array([r[0] for r in results[list(AGENTS).index("Full agent") * n:][:n]])
        worlds[world] = {name: summarize(results[j * n:(j + 1) * n], full)
                         for j, name in enumerate(AGENTS)}
        print(world, {name: round(row["regret"]) for name, row in worlds[world].items()},
              flush=True)

    with open(args.out, "w") as f:
        json.dump({"episodes": n, "worlds": worlds}, f, indent=1)


if __name__ == "__main__":
    main()

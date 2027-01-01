"""
Compare the agent with the baselines on every scenario, on test seeds.

    python compare.py                  # prints the table used in the README
    python compare.py --episodes 20    # quicker, noisier
"""

import argparse
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

from baseline_agent import EpsilonGreedyNoAdaptation
from baselines import DiscountedUCB, SlidingWindowUCB
from evaluate import SPLIT_START, run_episode
from my_agent.agent import MyAgent
from scenarios import ALL

AGENTS = {
    "No adaptation": EpsilonGreedyNoAdaptation,
    "Sliding-window UCB": SlidingWindowUCB,
    "Discounted UCB": DiscountedUCB,
    "Core": partial(MyAgent, features=()),
    "Full agent": MyAgent,
}


def _run(job):
    agent, scenario, seed = job
    return run_episode(AGENTS[agent], ALL[scenario], seed)["regret"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rest", type=float, default=10,
                        help="seconds to idle between scenarios, to keep a laptop cool")
    args = parser.parse_args()

    print("| Scenario | " + " | ".join(AGENTS) + " |")
    print("|---" * (len(AGENTS) + 1) + "|")
    for n, scenario in enumerate(ALL):
        if n:
            time.sleep(args.rest)
        jobs = [(a, scenario, SPLIT_START["test"] + i)
                for a in AGENTS for i in range(args.episodes)]
        with Pool(args.workers) as pool:
            regret = np.array(pool.map(_run, jobs, chunksize=5))
        means = regret.reshape(len(AGENTS), args.episodes).mean(axis=1)
        print(f"| {scenario} | " + " | ".join(f"{m:.0f}" for m in means) + " |", flush=True)


if __name__ == "__main__":
    main()

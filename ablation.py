"""
Does each feature earn its place? Same seeds for every variant, so differences
are paired and the confidence intervals are for the *change* in regret.

    python ablation.py                       # tune seeds
    python ablation.py --split test          # numbers to report
"""

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

from baseline_agent import EpsilonGreedyNoAdaptation
from evaluate import SPLIT_START, run_episode, summarize
from my_agent.agent import DEFAULT_FEATURES, FEATURES, MyAgent
from scenarios import ALL

VARIANTS = {
    "baseline": EpsilonGreedyNoAdaptation,
    "core": partial(MyAgent, features=()),
    **{f"core+{f}": partial(MyAgent, features=(f,)) for f in FEATURES},
    "full": MyAgent,
    **{f"full-{f}": partial(MyAgent, features=tuple(x for x in DEFAULT_FEATURES if x != f))
       for f in DEFAULT_FEATURES},
    **{f"full+{f}": partial(MyAgent, features=(*DEFAULT_FEATURES, f))
       for f in FEATURES if f not in DEFAULT_FEATURES},
}


def _run(job):
    variant, scenario, seed = job
    return run_episode(VARIANTS[variant], ALL[scenario], seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--split", choices=SPLIT_START, default="tune")
    parser.add_argument("--workers", type=int, default=2, help="parallel processes")
    parser.add_argument("--rest", type=float, default=20,
                        help="seconds to idle between scenarios, to keep a laptop cool")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--json", metavar="PATH")
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("--episodes must be at least 2")

    first = SPLIT_START[args.split]
    variants = ["core"] + [v for v in args.variants if v != "core"]
    print(f"{args.episodes} episodes, {args.split} seeds. "
          "Change in regret against core (negative = better), 95% CI")
    output = {}
    for n, scenario in enumerate(ALL):
        if n:
            time.sleep(args.rest)
        jobs = [(v, scenario, first + i) for v in variants for i in range(args.episodes)]
        with Pool(args.workers) as pool:
            results = iter(pool.map(_run, jobs, chunksize=10))
        episodes = {v: [next(results) for _ in range(args.episodes)] for v in variants}
        core = np.array([e["regret"] for e in episodes["core"]])
        print(f"\n{scenario}", flush=True)
        output[scenario] = {}
        for variant, eps in episodes.items():
            s = summarize(eps)
            diff = np.array([e["regret"] for e in eps]) - core
            ci = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
            s["vs_core"], s["vs_core_ci95"] = float(diff.mean()), float(ci)
            output[scenario][variant] = s
            shown = lambda x, f: "-" if x is None else format(x, f)
            print(f"  {variant:<18}{s['regret_mean']:>9.1f}  {diff.mean():>+8.1f} +/- {ci:<7.1f}"
                  f" recovered {shown(s['recovered_rate'], '.0%'):>5}"
                  f"  median {shown(s['recovery_median'], '.0f'):>5}"
                  f"  detected {shown(s['detected_rate'], '.0%'):>5}"
                  f"  delay {shown(s['detection_delay_median'], '.0f'):>4}"
                  f"  false/ep {shown(s['false_alarms_per_episode'], '.2f'):>5}"
                  f"  max sec {s['agent_seconds_max']:.2f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(output, f, indent=2)


if __name__ == "__main__":
    main()

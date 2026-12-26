"""
One episode: our agent against the baseline, with real and detected changes.

    python plot_results.py                 # writes results/episode.png
    python plot_results.py --seed 7 --show
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from baseline_agent import EpsilonGreedyNoAdaptation
from my_agent.agent import MyAgent
from scenarios import ALL

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
AGENT, BASELINE = "#257de0", "#f47230"


def play(agent_cls, make_env, seed):
    env = make_env(seed=seed)
    agent = agent_cls(env.n_arms)
    agent.rng = np.random.default_rng([seed, 1])
    env.reset()
    agent.reset()
    actions, done = [], False
    while not done:
        action = agent.act()
        _, reward, done, _ = env.step(action)
        agent.update(action, reward)
        actions.append(action)
    log = env.get_episode_log()
    regimes = np.array(log["regime_history"][1:])
    means = np.array([r.means for r in env.chain.regimes])
    regret = means.max(axis=1)[regimes] - means[regimes, actions]
    return agent, regret, log["switch_steps"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--scenario", choices=ALL, default="sandbox")
    parser.add_argument("--out", default="results/episode.png")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    make_env = ALL[args.scenario]
    agent, ours, switches = play(MyAgent, make_env, args.seed)
    _, base, _ = play(EpsilonGreedyNoAdaptation, make_env, args.seed)

    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="white")
    steps = np.arange(1, len(ours) + 1)
    for regret, color, name in ((base, BASELINE, "Baseline"), (ours, AGENT, "Our agent")):
        total = regret.cumsum()
        ax.plot(steps, total, color=color, lw=2, label=name)
        ax.annotate(f"{name}: {total[-1]:.0f}", (steps[-1], total[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK)
    for i, s in enumerate(switches):
        ax.axvline(s, color=MUTED, lw=1, ls="--", zorder=0,
                   label="Real change" if i == 0 else None)
    alarms = np.array(agent.change_points, dtype=int)
    if len(alarms):
        ax.plot(alarms + 1, ours.cumsum()[alarms], "v", ms=10, color=AGENT, mec="white",
                mew=2, ls="none", label="Change our agent detected")

    fig.suptitle("Reward lost against always knowing the best arm", x=0.07, ha="left",
                 color=INK, fontsize=14)
    ax.set_title(f"Cumulative regret, one {args.scenario} episode (seed {args.seed}). "
                 "Lower is better.", loc="left", color=MUTED, fontsize=10)
    ax.set_xlabel("Step", color=MUTED)
    ax.set_xlim(0, len(ours))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4,
              labelcolor=MUTED)
    fig.subplots_adjust(left=0.07, right=0.87, top=0.87, bottom=0.18)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}\nReal changes at steps {switches}\nWhat the agent believed:")
    print(agent.log)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

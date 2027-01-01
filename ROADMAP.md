# Roadmap

A bandit agent that notices when its world has changed, and adapts.

## Where it stands

**Agent:** two change detectors (CUSUM and BOCPD), regime fingerprints, velocity,
an uncertainty index and Thompson Sampling. Rechecking unused arms is optional and off by default.

| Strong | Weak |
|---|---|
| Large gaps between arms | Small gaps: changes are hard to see |
| Win/lose rewards | 50 arms: not clearly better than the baseline |
| Arms with different noise levels | An unused arm improving unseen (unless recheck is on) |

## Next

| # | Task | Done when |
|---|---|---|
| 1 | **Compare:** add discounted UCB and sliding-window UCB | Both are in the results |
| 2 | **Test:** add automated tests | They pass on every push |
| 3 | **Document:** new results table, chart and sample log in the README | Every number matches the code |
| 4 | **Demo:** a page where you trigger a change and watch the agent recover | It runs from one command |

## Later

| Idea | Done when |
|---|---|
| Catch more changes when gaps are small | Detection rises without more false alarms or regret |
| Do better with many arms | 50 arms clearly beats the baseline |
| Handle gradual drift, changing noise and extreme rewards | Each has a scenario the agent handles well |
| Add an oracle that is told when changes happen | Results show how close we are to the best possible |
| Predict which regime comes next | Helps on repeating patterns, harmless on random ones |
| Try a real problem, such as choosing ads or prices | Results on real data |
| Package for `pip install` | Installs and runs from a clean folder |

## Done

| Work | Result |
|---|---|
| Environment and evaluation | Regret, recovery, detection, false alarms and runtime are measured |
| Core agent | CUSUM and Thompson Sampling, about half the baseline's sandbox regret |
| BOCPD and fingerprints | Kept: both lower regret, fingerprints more so |
| Explanation log and plots | Every alarm has a plain-language reason |
| Recheck unused arms | Quiet riser regret 351 to 302, but worse elsewhere, so optional |
| Noise estimated per arm | Uneven-noise false alarms 11.85 to 0.78 per episode |
| No forced retry of every arm | 50-arm regret 962 to 837, 10-arm 391 to 340 |
| Velocity and uncertainty ablation | Small effect either way (0.6% of regret on average), both kept |

Results are from 100 test episodes, each measured when that change was made.

## Rules

- Ask before removing a feature.
- Tune on `tune` seeds and report on `test` seeds.
- Keep a change only if `ablation.py` or a before-and-after comparison shows it helps.
- On a laptop, check quickly with `nice python ablation.py --episodes 30 --variants baseline core full`.

# Self-Adapting Agent

A bandit agent for worlds whose rules change without warning. It sees only the arm
it pulled and the reward it got. It has to notice a change, work out what the new
world looks like, and recover, without reacting to ordinary noise.

**DETECT → REMEMBER → ACT**

## Detect: two detectors on every reward
- **CUSUM** (`detector.py`) adds up evidence that an arm's average has moved, checking
  small, medium and large shifts at once.
- **BOCPD** (`feature_bocpd.py`) tracks the probability of every possible "when did this
  start?" and alarms when a change is at least 80% likely.
- **Uncertainty index** (`feature_uncertainty.py`) is a backup. If the agent had settled
  on an arm but its choices stay spread out, it has probably lost track of the world.

## Remember: regime fingerprints
After an alarm, `feature_fingerprint.py` stores what was known about the old regime. It
then compares new rewards with every stored regime and with "this is new". At 90%
confidence in a stored one, it reuses that knowledge instead of relearning it.

## Act: Thompson Sampling
`policy.py` picks arms by sampling from what it believes about each one, with a noise level
estimated per arm. After an alarm, old estimates become weak hints. A little-known arm is
judged by how arms usually pay, so with many arms the agent need not retry every one.
**Velocity** (`feature_velocity.py`) adds exploration while rewards drift unusually fast.

**Optional recheck** (`feature_recheck.py`, off by default) revisits arms that may have improved
unseen. Where an unused arm becomes best it cut regret from 351 to 302, but it raised it with large
gaps (135 to 172) and 3, 10 or 50 arms. Turn it on with `MyAgent(n_arms, features=FEATURES)`.

## Results
Average regret (reward lost; lower is better) over 100 episodes per row, on seeds never
used for tuning. "Core" is CUSUM + Thompson Sampling only.

| Scenario | Baseline | Core | **Full agent** |
|---|---|---|---|
| Sandbox | 555 | 273 | **259** |
| No changes at all | 124 | **91** | 95 |
| 3 arms | 603 | 166 | **151** |
| 10 arms | 689 | 426 | **383** |
| Small gaps | 289 | 249 | **244** |
| Large gaps | 1475 | 153 | **135** |
| Frequent changes | 772 | 519 | **486** |
| Unused arm becomes best | 493 | 357 | **351** |

In the sandbox it recovers from 79% of changes (baseline: 40%), typically in 65 steps. It
detects 71% of them, typically after 29 steps, with 0.34 false alarms per episode. Full
beats core clearly with 3 arms, 10 arms, large gaps and frequent changes; the other
differences are within noise.

**Known limits:** small gaps are hard to detect (34% of changes, 0.86 false alarms per
episode), and a change on an arm it isn't pulling is noticed late.

## Why it generalizes
Detection works in units of the noise the agent measures, so reward scale doesn't matter.
The settings are false-alarm targets and probabilities, not sandbox reward values.

## Run it
```bash
pip install -r requirements.txt
python run_example.py                                          # watch the baseline fail
python evaluate.py --agent my_agent.agent:MyAgent --suite all  # benchmark
python ablation.py                                             # what each feature adds
python plot_results.py                                         # chart + why it raised each alarm
```
The agent to import is `my_agent.MyAgent`. After an episode, `print(agent.log)` explains
every alarm. Plans are in [ROADMAP.md](ROADMAP.md).

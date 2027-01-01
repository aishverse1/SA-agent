# Roadmap

Rule for every phase: tune on `tune` seeds, report on `test` seeds, and keep a change
only if `ablation.py` shows it helps.

## Done

| Phase | What was built | Outcome |
|---|---|---|
| **0. Setup** | Environment, requirements, git repo | Demo runs |
| **1. Evaluation** | `evaluate.py`: regret, recovery, detection, false alarms, runtime | Baseline scores to beat |
| **2. Core agent** | Thompson Sampling, CUSUM, soft reset | About half the baseline's sandbox regret |
| **3. Generalization tests** | `scenarios.py`: 3 and 10 arms, small and large gaps, frequent changes, rescaled rewards, an unused arm becoming best | Beats the baseline in all 9 scenarios |
| **4. Features** | BOCPD, fingerprints, velocity, uncertainty | See below |
| **5. Explain and plot** | `logger.py`, `plot_results.py` | Every alarm has a plain-language reason |
| **6. Unused arms** | `feature_recheck.py` | Optional, off by default. When on: quiet riser regret 351 to 302, stationary unchanged at 95 (100 test episodes), but costs elsewhere |

### What we learned about each feature (tune seeds)

| Feature | Finding | Decision |
|---|---|---|
| **Fingerprints** | Biggest win, mostly with 10 arms, large gaps and frequent changes | Keep. Likelihood matching replaced cosine similarity, which couldn't tell the sandbox regimes apart |
| **BOCPD** | No effect at 95% confidence; helped at 80% | Keep at 80% |
| **Uncertainty** | Extra exploration driven by U(t) cost reward; the backup alarm finds more small changes but adds false alarms | Keep the alarm, drop the exploration |
| **Velocity** | No measurable gain at any strength tried | Keep at low strength, improve or remove in Phase 7 |

### Phase 6 trade-off (test seeds, change in regret against recheck off)
| Helps or neutral | Hurts |
|---|---|
| Quiet riser -49, random riser -9, small gaps -3, stationary 0 | 3 arms +18, 10 arms +31, large gaps +37, 50 arms +94, uneven noise +43, win/lose +10 |

Sandbox, frequent switches and random riser changes are within noise. Because regret is judged
first, recheck is **off by default**; `features=FEATURES` turns it on.

## Next

### Phase 7: Fewer false alarms, smarter velocity
- Confirm an uncertainty alarm with a few targeted pulls before resetting.
- Let velocity lower the detectors' alarm level during fast drift, not just add exploration.
- **Done when** small-gap false alarms fall from 0.86 to under 0.5 per episode with no
  loss in regret. Remove velocity if it still adds nothing.

### Phase 8: New kinds of change
- Changes in noise level, not only in average reward (chi-squared surprise score).
- Gradual drift, where there is no single moment of change.
- Rewards that aren't bell-shaped, such as win/lose or occasional extreme values.
- **Done when** each has a scenario in `scenarios.py` and beats the core agent there.

### Phase 9: Stronger comparisons
- Add Discounted UCB, Sliding-Window UCB and an oracle that is told when changes happen.
- **Done when** the README shows how close we are to the best possible result.

### Phase 10: Predict changes
- Learn how long regimes last and which one tends to follow which.
- Use that to get more alert when a change is due and to guess the next regime.
- **Done when** it helps on repeating patterns and does no harm on random ones.

### Phase 11: Live demo
- A page that plays an episode step by step: rewards, detector confidence, recognized
  regimes and the agent's explanations.
- Let viewers trigger a change themselves and watch the agent recover.

### Phase 12: Review fixes and real-world use
Fix the weaknesses found in review, one step at a time:

| Step | Work | Keep it if |
|---|---|---|
| 12.1 | Add scenarios for uneven noise, win/lose rewards and 50 arms | Each runs and has a score to beat |
| 12.2 | Estimate noise per arm, blended with the shared estimate | Uneven-noise false alarms drop from about 13.6 to under 1, others no worse |
| 12.3 | With many arms, stop forcing a retry of every arm after an alarm | 50 arms clearly beats the baseline, 3 and 5 arms hold steady |
| 12.4 | Run the ablation and drop features that do not help | No loss in regret |
| 12.5 | Add discounted UCB and sliding-window UCB to compare against | Both appear in the results |
| 12.6 | Add a few tests and update the README with test-seed results | Tests pass, README stays within one page |

**12.2 result** (100 test episodes): uneven-noise false alarms 11.85 to 0.78 and regret 510 to 368.
The other scenarios stayed within noise, except win/lose, slightly worse (103 to 109).

**12.3 result** (100 test episodes): 50-arm regret 962 to 837, 10-arm 391 to 340, stationary 95 to
70; 3 and 5 arms held steady. Only partly met: 50 arms is still not clearly better than the
baseline (884).

Then, if there is time:
- Try it on a real problem, such as choosing between ads, prices or service providers.
- Package it for `pip install`, with automated tests on every push.

## Suggested order
12 (review fixes) → 9 → 7 → 11, then 8 and 10. Phase 9 makes the
results more convincing, and 11 is what people will remember.

## Running on a laptop
`ablation.py` uses 2 processes and rests 20 seconds between scenarios. For a quick, cool
check: `nice python ablation.py --episodes 30 --variants baseline core full`.

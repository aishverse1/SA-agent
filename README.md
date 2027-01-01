# Self-Adapting Agent

A bandit agent for worlds whose rules change without warning. It sees only the choice ("arm")
it made and the reward it got. It has to notice a change, work out what the new world looks
like, and recover, without reacting to ordinary noise.

![One episode: reward lost by our agent and by a baseline that never adapts](docs/episode.png)

## Try it
```bash
pip install -r requirements.txt
python demo.py        # open http://127.0.0.1:8000, then press Play and "Change the world"
```

![The live demo: regret chart, the agent's estimates and its explanations](docs/demo.png)

## How it works: detect, remember, act
- **Detect.** Two detectors watch every reward: **CUSUM** adds up evidence that an arm's average
  has moved, and **BOCPD** tracks the probability of each possible start of the current level. An
  **uncertainty index** is a backup for when the agent's own choices become scattered.
- **Remember.** After an alarm, the old regime is stored as a **fingerprint**. If later rewards
  match a stored one with 90% confidence, that knowledge is reused.
- **Act.** **Thompson Sampling** picks arms, with noise estimated per arm. Old estimates become weak
  hints after an alarm, and little-known arms are judged by how arms usually pay. **Velocity** adds
  exploration while rewards drift unusually fast.
- **Optional recheck** (off by default) revisits arms that may have improved unseen:
  `MyAgent(n_arms, features=FEATURES)`. It helps in that case and costs reward in several others.

The agent explains each alarm (`print(agent.log)`). From the episode in the chart, where the
world really changed at steps 317 and 655:
```
[t= 328] BOCPD: arm 2 averaged -0.19 over its last 12 pulls, against 1.02 before.
[t= 432] CUSUM: arm 1 averaged 3.65 over its last 2 pulls, against 0.68 before.   <- false alarm
[t= 581] Fingerprint: this looks like regime #2 seen earlier (90% sure).
[t= 695] BOCPD: arm 1 averaged 0.28 over its last 41 pulls, against 1.01 before.
```

## Results
Average regret (reward lost against always knowing the best arm; lower is better), 100 episodes
per row on `test` seeds. The UCB methods forget old rewards instead of detecting changes; their
settings were chosen on `tune` seeds. "Core" is CUSUM + Thompson Sampling only.

| Scenario | No adaptation | Sliding-window UCB | Discounted UCB | Core | **Our agent** |
|---|---|---|---|---|---|
| Sandbox | 555 | 261 | **226** | 261 | 240 |
| No changes at all | 124 | 132 | 111 | **69** | 70 |
| 3 arms | 603 | 226 | 172 | 169 | **154** |
| 10 arms | 689 | 413 | 343 | 359 | **339** |
| 50 arms | 884 | 1199 | 1095 | 883 | **837** |
| Small gaps | 289 | 228 | **193** | 240 | 236 |
| Large gaps | 1475 | 460 | 257 | 168 | **152** |
| Frequent changes | 772 | 491 | **340** | 508 | 478 |
| Rewards x100 + 500 | 60339 | 27597 | **21803** | 23177 | 22343 |
| Unused arm becomes best | 493 | 282 | **265** | 364 | 363 |
| Same, random arms | 556 | 283 | **279** | 382 | 371 |
| Uneven noise | 768 | 394 | **375** | 417 | 387 |
| Win/lose rewards | 294 | 140 | **98** | 104 | 99 |

**Where it does well:** large gaps, a world that never changes, and many arms.
**Where it does not:** discounted UCB, a much simpler method, does better with frequent changes,
small gaps and arms that improve unseen, and slightly better in the sandbox. Small differences
may be noise. Unlike UCB, our agent also says when and why it thinks the world changed.

In the sandbox it recovers from 79% of changes (typically in 66 steps), detects 72% of them
(typically after 27 steps) and raises 0.31 false alarms per episode. With small gaps it detects
only 34%.

## Reproduce
```bash
python compare.py                                              # the table above
python evaluate.py --agent my_agent.agent:MyAgent --suite all  # more metrics
python ablation.py                                             # what each feature adds
python plot_results.py --out docs/episode.png                  # the chart
python -m unittest discover -s tests                           # tests
```
The agent to import is `my_agent.MyAgent`. Plans are in [ROADMAP.md](ROADMAP.md).

# Self-Adapting Agent

> A bandit agent that notices when its world has silently changed, and adapts.

[![tests](https://github.com/aishverse1/SA-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/aishverse1/SA-agent/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3-blue)](#8-tech-stack)
[![Status](https://img.shields.io/badge/Status-In%20Development-orange)](#16-future-improvements)

![One episode: reward lost by our agent and by a baseline that never adapts](docs/episode.png)

## Table of Contents
1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Existing Approaches and Limitations](#3-existing-approaches-and-limitations)
4. [Proposed Solution](#4-proposed-solution)
5. [Objectives](#5-objectives)
6. [System Architecture](#6-system-architecture)
7. [Technical Methodology](#7-technical-methodology)
8. [Tech Stack](#8-tech-stack)
9. [Features](#9-features)
10. [Project Structure](#10-project-structure)
11. [Installation and Setup](#11-installation-and-setup)
12. [Usage](#12-usage)
13. [Evaluation and Results](#13-evaluation-and-results)
14. [Challenges and Design Decisions](#14-challenges-and-design-decisions)
15. [Limitations](#15-limitations)
16. [Future Improvements](#16-future-improvements)


## 1. Overview
The agent repeatedly picks one of several choices ("arms") and gets a noisy reward. Which arm is
best changes from time to time, and nothing announces it. The agent sees only its own choices and
rewards. It has to notice a change, work out what the new world looks like, and recover, without
reacting to ordinary noise.

It is for anyone studying decisions under changing conditions: choosing between ads, prices or
service providers, for example. It has only been tested on simulated environments.

What makes it interesting: it **detects** changes, **remembers** earlier situations and **explains**
each alarm in plain language. The project began as our winning hackathon entry and has since been
rebuilt and extended.

## 2. Problem Statement
**Current situation:** most agents learn a fixed world. When the odds shift, they keep trusting
what they learned.

**Challenges:** there is no signal that anything changed, rewards are noisy, only the chosen arm
is observed, and the number of arms, reward gaps and switching pattern are not known in advance.

**Impact:** the agent keeps failing quietly. In the practice environment, the non-adaptive
baseline loses more than twice as much reward as this agent. The full statement is in [ps.md](ps.md).

## 3. Existing Approaches and Limitations
| Existing approach | Limitation |
|---|---|
| Epsilon-greedy with running averages | Old data dominates, so it barely adapts |
| UCB1 and Thompson Sampling | Assume the world is fixed, and raise no alarm when it changes |
| Discounted and sliding-window UCB | Forget old rewards, but cannot say when or why things changed, or reuse an earlier situation |

These are still strong methods. Some beat this agent in several settings (see
[results](#13-evaluation-and-results)). The gap addressed here is knowing *that* the world changed,
and saying so.

## 4. Proposed Solution
**Detect → Remember → Act.**
- Two change detectors watch every reward.
- After an alarm, the old situation is saved. If it comes back, it is recognised and reused.
- Thompson Sampling picks arms, treating old knowledge as a weak hint after a change.

The expected outcome is low **regret**: the reward lost compared with always knowing the best arm.

## 5. Objectives
1. Lose as little reward as possible.
2. Recover quickly after each unannounced change.
3. Stay stable when nothing has changed.
4. Work with different arm counts, reward gaps, scales and noise levels.
5. Explain every alarm.

## 6. System Architecture
```mermaid
flowchart LR
    E[Environment<br/>hidden regime] -->|reward| D[Detectors<br/>CUSUM + BOCPD]
    D -->|alarm| M[Regime memory<br/>fingerprints]
    D -->|soft reset| P[Policy<br/>Thompson Sampling]
    M -->|recognised regime| P
    P -->|chosen arm| E
    D --> L[Explanation log]
    M --> L
```

| Component | Responsibility |
|---|---|
| Environment | Holds the hidden state, switches it as a Markov chain and returns rewards |
| Detectors | Decide whether an arm's reward level has changed |
| Regime memory | Stores earlier situations and matches new rewards against them |
| Policy | Estimates each arm's value and noise, and chooses the next arm |
| Explanation log | Records why each alarm was raised |

## 7. Technical Methodology
**Step 1: Input.** One number per step: the reward for the arm just chosen.

**Step 2: Processing.** Each reward is compared with the arm's estimate, in units of that arm's
measured noise. This makes detection independent of the reward scale.

**Step 3: Core algorithms.**
- **CUSUM** adds up evidence that an arm's average has moved, checking small, medium and large shifts.
- **BOCPD** (Bayesian Online Changepoint Detection) tracks the probability of each possible start of
  the current reward level, and alarms at 80%.
- **Uncertainty index** is a backup alarm: a settled agent whose choices become scattered has
  probably lost track.
- **Fingerprints** store each regime. A stored one is reused at 90% confidence.
- **Thompson Sampling** chooses arms. Little-known arms are judged by how arms usually pay.
- **Velocity** adds exploration while rewards drift unusually fast.

**Step 4: Integration.** `MyAgent` implements `reset()`, `act()` and `update(arm, reward)`, and
passes each reward through the parts above.

**Step 5: Output.** The next arm, a list of change points and a readable log.

**Step 6: Evaluation.** Regret, recovery time, detection rate, detection delay, false alarms and
runtime, on seeds not used for tuning.

## 8. Tech Stack
| Technology | Purpose |
|---|---|
| Python 3 | Agent, environment and evaluation |
| NumPy | Statistics and random numbers |
| Matplotlib | Episode chart |
| Python `http.server`, HTML, JavaScript, SVG | Live demo, with no web framework |
| `unittest` and GitHub Actions | Tests on every push |

## 9. Features
- **Two change detectors:** CUSUM and BOCPD.
- **Regime reuse:** recognises a situation it has seen before.
- **Per-arm noise estimates:** noisy arms do not look like they keep changing.
- **Many-arm handling:** no need to retry every arm after a change.
- **Explanations:** a plain-language reason for each alarm.
- **Optional recheck:** revisits arms that may have improved unseen (off by default).
- **Live demo:** change the world yourself and watch the agent recover.
- **Evaluation tab:** compares the agent, its parts and standard methods.

![The live demo](docs/demo.png)

## 10. Project Structure
```text
SA-agent/
├── my_agent/              the agent
│   ├── agent.py           connects the parts
│   ├── detector.py        CUSUM
│   ├── feature_*.py       BOCPD, fingerprints, velocity, uncertainty, recheck
│   ├── policy.py          Thompson Sampling
│   └── logger.py          explanations
├── env/                   hidden-state bandit environment
├── tests/                 automated tests
├── docs/                  images
├── demo.py, demo.html     live demo
├── evaluate.py            benchmark and metrics
├── compare.py             comparison with other methods
├── evaluation.py          five-question evaluation, saved to evaluation.json
├── ablation.py            what each feature adds
├── scenarios.py           test worlds
├── baselines.py           UCB methods for comparison
└── ROADMAP.md             plans
```

## 11. Installation and Setup
**Prerequisites:** Python 3 and Git. No environment variables or secrets are needed.

```bash
git clone https://github.com/aishverse1/SA-agent
cd SA-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python demo.py          # then open http://127.0.0.1:8000
```
In the demo, press **Play**, then **Change the world**.

## 12. Usage
```python
from my_agent import MyAgent
from sandbox_env import make_sandbox_env

env = make_sandbox_env(seed=1)
agent = MyAgent(n_arms=env.n_arms)
env.reset()
agent.reset()

done = False
while not done:
    arm = agent.act()
    _, reward, done, _ = env.step(arm)
    agent.update(arm, reward)

print(agent.log)
```
Your log will differ from run to run. This one is from the episode in the chart above, where the world really changed at steps 317 and 655:
```text
[t= 328] BOCPD: arm 2 averaged -0.19 over its last 12 pulls, against 1.02 before.
[t= 432] CUSUM: arm 1 averaged 3.65 over its last 2 pulls, against 0.68 before.   <- false alarm
[t= 581] Fingerprint: this looks like regime #2 seen earlier (90% sure).
[t= 695] BOCPD: arm 1 averaged 0.28 over its last 41 pulls, against 1.01 before.
```

## 13. Evaluation and Results
**Tests:** 8 automated tests (`python -m unittest discover -s tests`).

### Detection in the practice environment (200 seeds)
| Metric | Result |
|---|---|
| Real changes detected | 646 of 901 (72%) |
| False alarms | 72 of 718 alarms (0.36 per run) |
| Detection delay | typically 26 steps; 9 in 10 within 72 (detected changes only) |
| Effect of regime reuse | removing it adds 9.8 ± 5.4 regret |

A change counts as detected if an alarm follows within 150 steps.

### Comparison (average regret, lower is better; 100 test seeds)
| Scenario | No adaptation | Sliding-window UCB | Discounted UCB | CUSUM + Thompson | **Full agent** |
|---|---|---|---|---|---|
| Practice environment | 555 | 261 | **226** | 261 | 240 |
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

The full agent does best with large gaps, many arms and stable worlds. Discounted UCB does better
in several others. Small differences may be noise.

UCB1, which never forgets, also competes well: in the practice environment it scores 234 against
the agent's 238, and with frequent changes 370 against 479 (200 seeds).

### Reproduce
```bash
python compare.py        # comparison table
python evaluation.py     # detection figures and UCB1 comparison
python ablation.py       # what each feature adds
```
Random seeds are fixed, and tuning and test seeds are separate.

## 14. Challenges and Design Decisions
| Challenge | Decision | Trade-off |
|---|---|---|
| Telling change from noise | Two detectors working in units of measured noise | Small changes are still hard to see |
| Arms with different noise caused constant false alarms | Estimate noise per arm | Win/lose rewards got slightly worse when measured |
| Retrying every arm wasted time with 50 arms | Judge little-known arms by how arms usually pay | Large gaps got slightly worse |
| An unused arm can improve unnoticed | Optional recheck | Helps that case and hurts several others, so it is off by default |
| Which features earn their place | Ablation studies | Velocity and the uncertainty index have small effects and were kept |

**Lessons:** measure every feature, test on seeds not used for tuning, and compare against strong
methods, not only weak ones.

## 15. Limitations
- With frequent changes, simpler forgetting methods do clearly better.
- Only 34% of changes are detected when reward gaps are small.
- Gradual changes are slow to detect (typically 88 steps, about half found).
- With very noisy rewards, only 40% of changes are found.
- An arm that improves while unused is noticed late, unless recheck is on.
- Tested only in simulation, with scenarios mostly written by us.

## 16. Future Improvements
- Close the gap to discounted UCB when changes are frequent or small.
- Handle gradual drift and changing noise directly.
- Predict which regime comes next.
- Try a real problem.
- Package for `pip install`.

See [ROADMAP.md](ROADMAP.md).



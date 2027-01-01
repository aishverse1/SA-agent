Problem Statement

Most agents are built and tuned for a fixed environment: fixed rules, fixed odds, fixed rewards. Real environments don't
hold still.
Markets shift, user behavior changes, sensors drift, opponents adapt. 
An agent that keeps trusting a policy learned for a world that no longer exists will keep failing quietly — and often won't even know it's failing.

In this problem statement, you will build an agent that operates in an environment whose underlying dynamics can change
without warning, at unknown times, and without any explicit signal. 

The agent must:
• Perform well under the current, unknown dynamics of the environment.
• Notice from its own stream of actions and outcomes alone, when its learned strategy has stopped working.
• Diagnose that the environment itself has changed, rather than attributing poor recent performance to ordinary
randomness.
• Autonomously adapt to a new strategy suited to the new dynamics, without human intervention or a restart.

The environment will be modelled as a system whose hidden state evolves as a Markov chain, and whose observable
outcomes are probabilistic. Teams are expected to bring probability, statistics (e.g. change-point / distribution-shift
detection), and sequential decision-making / optimization techniques together into one working agent.

Objective
Build and submit an autonomous agent that maximizes cumulative reward over an evaluation run in which the environment's
dynamics silently switch one or more times. Your agent will be judged on three things, in this order of importance:
• How little reward it loses overall compared to an agent that always knew the true, current-best strategy (regret).
• How quickly it recovers strong performance after each unannounced change (detection & adaptation latency).
• How stable it stays when nothing has actually changed (it should not “adapt” to noise).

Things Available
You will be given a live, controllable environment to build and test against:
• A sandbox environment (Python) that your agent interacts with step by step: you choose an action, you receive a
reward. No other signal is given.
• An agent interface / base class specifying exactly the methods your submission must implement (reset, act, update).
• A baseline reference agent that performs reasonably but does not adapt which demonstrates the exact failure mode
you need to solve.
• A runnable demo script so you can see the baseline's performance collapse after a silent switch, before you write a
single line of your own logic.
• Documentation of the environment's interface, reward structure, and episode format (arm/action count, episode length,
etc. for the practice sandbox).

Important: the practice sandbox and the final evaluation environment are not identical. The evaluation environment may
use a different number of actions, different reward gaps, and a different switching pattern.
Build an agent that generalizes. Don't hard-code thresholds tuned to the exact numbers in the sandbox.

Constraints and Rules
• Your agent may only observe the action it took and the reward it received. It is never told the true hidden state, nor
whether or when a change occurred.
• No manual intervention during an evaluation run. The agent must run unattended end to end.
• Each episode has a wall-clock compute budget; submissions that exceed it will be stopped and scored on partial results.
• You may use any algorithmic approach (Bayesian change-point detection, sliding-window statistics, bandit algorithms
with forgetting, reinforcement learning, meta-learning, ensembles, etc.), the environment interface is fixed, your
method is not.
• External datasets/pretrained models are allowed only if they do not encode knowledge of this specific evaluation
environment's configuration.

Submission
Each team submits:
• Source code implementing your agent against the provided interface (a single importable module/class, e.g.
MyAgent(BaseAgent)).
• A short README (max 1 page) explaining your detection and adaptation approach — what signal you use to detect
change, and how you adapt once you suspect one.
• (Optional, bonus) A short explanation/log from your agent of why it believed the environment changed at a given
point — interpretability is rewarded, not required.
• Your code files + readme can be uploaded as a zip file / github repo

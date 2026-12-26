"""
Quick demo: run the no-adaptation baseline against the sandbox in debug mode
and print reward + regime over time, so you can SEE the failure mode you're
meant to fix. Run: python run_example.py
"""

from sandbox_env import make_sandbox_env
from baseline_agent import EpsilonGreedyNoAdaptation

env = make_sandbox_env(seed=1, debug=True)
agent = EpsilonGreedyNoAdaptation(n_arms=env.n_arms)

obs = env.reset()
agent.reset()

window_reward = []
last_regime = None

for t in range(env.episode_length):
    action = agent.act()
    obs, reward, done, info = env.step(action)
    agent.update(action, reward)
    window_reward.append(reward)

    if info["regime_name"] != last_regime:
        print(f"[t={t:4d}] regime -> {info['regime_name']}  (best arm now: "
              f"{env.chain.regimes[info['regime_id']].means.index(max(env.chain.regimes[info['regime_id']].means))})")
        last_regime = info["regime_name"]

    if (t + 1) % 200 == 0:
        avg = sum(window_reward[-200:]) / len(window_reward[-200:])
        print(f"  t={t+1:4d}  avg reward (last 200 steps) = {avg:.3f}  "
              f"agent's current best-guess arm = {action}")

    if done:
        break

print("\nWatch what happens to avg reward right after each regime switch --")
print("that drop-and-stay-low pattern is the baseline failing to adapt.")

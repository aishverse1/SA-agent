"""
Live demo: watch the agent, change the world, watch it recover.

    python demo.py          # then open http://127.0.0.1:8000
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from baseline_agent import EpsilonGreedyNoAdaptation
from my_agent.agent import MyAgent

N_ARMS = 5
MAX_STEPS = 3000
PAGE = Path(__file__).with_name("demo.html")
REPORT = Path(__file__).with_name("evaluation.json")  # written by evaluation.py


class Simulation:
    """Our agent and the baseline playing the same world side by side."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.means = self.rng.uniform(0, 0.6, N_ARMS)
        self.means[self.rng.integers(N_ARMS)] = 1.5
        self.agents = [MyAgent(N_ARMS), EpsilonGreedyNoAdaptation(N_ARMS)]
        for agent in self.agents:
            agent.rng = np.random.default_rng(self.rng.integers(2**32))
            agent.reset()
        self.regret = [[], []]
        self.changes = []
        self.last_arm = None

    def change(self):
        """A different arm becomes the best. Neither agent is told."""
        old = int(np.argmax(self.means))
        new = int(self.rng.choice([a for a in range(N_ARMS) if a != old]))
        self.means = self.rng.uniform(0, 0.6, N_ARMS)
        self.means[new] = 1.5
        self.changes.append(len(self.regret[0]))

    def step(self, n=1):
        for _ in range(max(0, min(n, MAX_STEPS - len(self.regret[0])))):
            for i, agent in enumerate(self.agents):
                arm = agent.act()
                agent.update(arm, float(self.rng.normal(self.means[arm], 1.0)))
                previous = self.regret[i][-1] if self.regret[i] else 0.0
                self.regret[i].append(previous + float(self.means.max() - self.means[arm]))
                if i == 0:
                    self.last_arm = arm

    def state(self):
        ours = self.agents[0]
        return {
            "step": len(self.regret[0]),
            "max_steps": MAX_STEPS,
            "true": self.means.tolist(),
            "estimate": ours.policy.mean.tolist(),
            "known": (ours.policy.evidence > 0).tolist(),
            "arm": self.last_arm,
            "ours": self.regret[0],
            "baseline": self.regret[1],
            "changes": self.changes,
            "detections": ours.change_points,
            "log": [{"step": e["step"], "message": e["message"]} for e in ours.log.events[-8:]],
        }


def make_handler(sim, lock):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_state(self):
            self.send(json.dumps(sim.state()).encode(), "application/json")

        def do_GET(self):
            if self.path.split("?")[0] == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/evaluation" and REPORT.exists():
                self.send(REPORT.read_bytes(), "application/json")
            elif self.path == "/state":
                with lock:
                    self.send_state()
            else:
                self.send_error(404)

        def do_POST(self):
            path, _, query = self.path.partition("?")
            with lock:
                if path == "/step":
                    sim.step(int(query) if query.isdigit() else 1)
                elif path == "/change":
                    sim.change()
                elif path == "/reset":
                    sim.reset()
                else:
                    return self.send_error(404)
                self.send_state()

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(Simulation(), threading.Lock()))
    print(f"Open http://127.0.0.1:{args.port}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

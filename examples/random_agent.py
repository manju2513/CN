"""Random agent: samples actions from the action space. Uses only the Gymnasium API.

  python examples/random_agent.py --mechanism cho --episodes 2
"""

from __future__ import annotations

import argparse
from collections import Counter

import gymnasium as gym

import hosim.env  # noqa: F401  (registers hosim/Handover-v0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mechanism", default="a3", choices=["a3", "cho", "ltm"])
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    env = gym.make("hosim/Handover-v0", mechanism=a.mechanism)
    env.action_space.seed(a.seed)
    for ep in range(a.episodes):
        obs, info = env.reset(seed=a.seed + ep)
        total, labels, done = 0.0, Counter(), False
        while not done:
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            total += reward
            labels.update(o["label"] for o in info["attempt_outcomes"])
            done = terminated or truncated
        print(f"episode {ep}: return {total:.3f}  outcomes {dict(labels)}  final params {info['params']}")
    env.close()


if __name__ == "__main__":
    main()

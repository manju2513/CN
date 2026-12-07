"""Fixed-parameter baseline: sets parameters once at reset and then always sends "keep".
Uses only the Gymnasium API.

  python examples/fixed_baseline.py --mechanism a3 --param a3_offset_dB=3 --param time_to_trigger_ms=320
"""

from __future__ import annotations

import argparse
from collections import Counter

import gymnasium as gym
import numpy as np

import hosim.env  # noqa: F401  (registers hosim/Handover-v0)


def keep_action(space: gym.Space) -> np.ndarray:
    if isinstance(space, gym.spaces.MultiDiscrete):
        return np.ones(space.shape, dtype=space.dtype)          # 1 = keep
    raise ValueError("the fixed baseline needs action_type: discrete (continuous actions are absolute values)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mechanism", default="a3", choices=["a3", "cho", "ltm"])
    p.add_argument("--param", action="append", default=[], help="name=value, applied at reset")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    params = {k: float(v) for k, v in (s.split("=", 1) for s in a.param)}

    env = gym.make("hosim/Handover-v0", mechanism=a.mechanism)
    act = keep_action(env.action_space)
    for ep in range(a.episodes):
        obs, info = env.reset(seed=a.seed + ep, options={"params": params} if params else None)
        total, labels, kpi_sum, n, done = 0.0, Counter(), Counter(), 0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(act)
            total += reward
            labels.update(o["label"] for o in info["attempt_outcomes"])
            kpi_sum.update(info["kpis"])
            n += 1
            done = terminated or truncated
        mean = {k: round(v / n, 4) for k, v in kpi_sum.items()}
        print(f"episode {ep}: params {info['params']}\n  return {total:.3f}\n  outcomes {dict(labels)}\n  mean KPIs {mean}")
    env.close()


if __name__ == "__main__":
    main()

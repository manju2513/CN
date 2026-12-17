"""UE trajectories of one evaluation environment (scenario + seed), from the simulator's own deployment and
mobility code (hosim.deployment / hosim.mobility with the seed's named RNG streams), without the radio part.
The trajectory an episode sees is exactly this one: mobility draws only from its own "mobility" stream, so the
radio, channel and handover code cannot change it (hosim.rng).

fingerprint: SHA-256 of the full-resolution positions (every simulator step over warm-up + episode + tail).
"""

from __future__ import annotations

import hashlib

import numpy as np

from controller.config import sim_config
from hosim.config import Cfg
from hosim.deployment import build_deployment
from hosim.mobility import Mobility
from hosim.rng import RngStreams


def trajectory(p3: Cfg, sc: dict, seed: int, sample_s: float) -> tuple[np.ndarray, np.ndarray, str]:
    """-> (positions sampled every sample_s (T, U, 2) float32, per-UE speed km/h, full-resolution fingerprint)."""
    cfg = sim_config(p3, sc["speed_kmh"], sc["isd_m"])
    rng = RngStreams(seed)
    dep = build_deployment(cfg, rng)
    mob = Mobility(cfg, dep, rng)
    dt = float(cfg.sim.time_step_ms) / 1000
    total = float(cfg.sim.warmup_s) + float(p3.control.episode.duration_s) + float(p3.control.episode.tail_s)
    n = int(round(total / dt))
    every = max(1, int(round(sample_s / dt)))
    h = hashlib.sha256()
    out = []
    for k in range(n + 1):
        if k:
            mob.step(dt)
        h.update(np.ascontiguousarray(mob.pos, np.float64).tobytes())
        if k % every == 0:
            out.append(mob.pos.astype(np.float32).copy())
    return np.stack(out), mob.speed_kmh.astype(np.float32), h.hexdigest()


def trajectory_job(job: dict) -> dict:
    from controller import simpath  # noqa: F401
    p3 = Cfg(job["p3"])
    pos, spd, fp = trajectory(p3, job["scenario"], job["seed"], float(job["sample_s"]))
    return {"scenario": job["scenario"]["name"], "seed": job["seed"], "fingerprint": fp,
            "pos": pos, "speed_kmh": spd}

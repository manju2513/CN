"""Helpers to run many independent simulations in parallel (sweeps, ablations)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd

from hosim.config import load_config
from hosim.simulator import Simulator


def run_one(job: dict[str, Any]) -> pd.DataFrame:
    """job = {"tag": {...columns...}, "overrides": {...}, "seed": int}. Returns the KPI table
    (one row per speed class + 'all') with the tag columns and label counts attached."""
    cfg = load_config(overrides=job.get("overrides", {}))
    sim = Simulator(cfg, seed=job.get("seed")).run()
    ev, att, rlf, k = sim.results()
    k = k.copy()
    k.index.name = "group"
    k = k.reset_index()
    for key, v in job.get("tag", {}).items():
        k[key] = v
    k["seed"] = job.get("seed", cfg.sim.seed)
    return k


def run_many(jobs: list[dict[str, Any]], workers: int | None = None) -> pd.DataFrame:
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        return pd.concat([run_one(j) for j in jobs], ignore_index=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return pd.concat(list(ex.map(run_one, jobs)), ignore_index=True)

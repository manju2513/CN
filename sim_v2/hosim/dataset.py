"""Labelled decision-point dataset: one npz shard per episode plus an index table.

Layout of `out_dir`:
  episodes.csv            one row per episode: episode_id, mechanism, seed, duration, parameters
  index.csv (.parquet)    one row per sample: metadata, label, shard file and row within it
  shards/ep_XXXXX.npz     windows  (N, T, 1+K, 3)  float16  [L1 RSRP dBm, L3 RSRP dBm, SINR dB]
                          cells    (N, 1+K)        int16    column 0 = serving cell, then top-K by L3
                          sample_id (N,)           int64    joins to index.csv
                          p_windows / p_cells / p_sample_id   optional periodic snapshots (logging.periodic)
  periodic_index.csv      one row per periodic snapshot with the UE's next link failure (only if enabled)

trajectory_id = episode_id * 10000 + ue identifies one UE path; split by trajectory or, stricter,
by episode (UEs of one episode share the shadowing maps and the deployment).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd

from hosim.config import Cfg, load_config
from hosim.logger import FEATURES, attach_labels, periodic_labels
from hosim.mobility import MODELS
from hosim.simulator import Simulator
from hosim.tuning import sample_params

TRAJ_FACTOR = 10000


def run_episode(cfg: Cfg, episode_id: int, mechanism: str, seed: int, duration_s: float,
                params: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    sim = Simulator(cfg, seed=seed, mechanism=mechanism)
    if params:
        sim.mechanism.set_params(**params)
    sim.run(duration_s)
    _, att, rlf, kpis = sim.results()
    idx = attach_labels(sim.recorder.frame(), att, rlf)
    windows, cells = sim.recorder.arrays()
    n = len(idx)
    sid = episode_id * 1_000_000 + np.arange(n, dtype=np.int64)
    if n:
        idx.insert(0, "sample_id", sid)
        idx.insert(1, "episode_id", episode_id)
        idx.insert(2, "trajectory_id", episode_id * TRAJ_FACTOR + idx.ue.to_numpy())
        idx["mobility_model"] = [MODELS[m] for m in idx.mobility_model]
        idx["row_in_shard"] = np.arange(n)
        idx["in_warmup"] = idx.t_s < float(cfg.sim.warmup_s)
        idx["seed"] = seed
        idx["isd_m"] = float(cfg.deployment.inter_site_distance_m)
    arrays = {"windows": windows, "cells": cells, "sample_id": sid}
    rec = sim.recorder
    if rec is not None and rec.p_interval is not None:
        pidx = periodic_labels(rec.periodic_frame(), sim.log.to_frame())
        pw, pc = rec.periodic_arrays()
        psid = episode_id * 1_000_000 + 500_000 + np.arange(len(pidx), dtype=np.int64)
        if len(pidx):
            pidx.insert(0, "sample_id", psid)
            pidx.insert(1, "episode_id", episode_id)
            pidx["row_in_shard"] = np.arange(len(pidx))
            pidx["seed"] = seed
            pidx["isd_m"] = float(cfg.deployment.inter_site_distance_m)
            pidx["duration_s"] = duration_s
            pidx["mobility_model"] = [MODELS[m] for m in pidx.mobility_model]
        arrays.update(p_windows=pw, p_cells=pc, p_sample_id=psid)
        arrays["periodic_index"] = pidx
    meta = {"episode_id": episode_id, "mechanism": mechanism, "seed": seed, "duration_s": duration_s,
            "isd_m": float(cfg.deployment.inter_site_distance_m),
            "n_samples": n, "params": json.dumps(params or {}),
            "rlf_per_ue_min": float(kpis.loc["all", "rlf_per_ue_min"])}
    return idx, arrays, meta


def _episode_job(job: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg = load_config(overrides=job["overrides"])
    idx, arrays, meta = run_episode(cfg, job["episode_id"], job["mechanism"], job["seed"], job["duration_s"],
                                    job["params"])
    shard = pathlib.Path(job["out_dir"]) / "shards" / f"ep_{job['episode_id']:05d}.npz"
    shard.parent.mkdir(parents=True, exist_ok=True)
    pidx = arrays.pop("periodic_index", None)
    np.savez_compressed(shard, **arrays, features=np.array(FEATURES))
    if pidx is not None and len(pidx):
        pidx["shard"] = f"shards/{shard.name}"
        pidx.to_csv(shard.with_name(shard.stem + "_periodic.csv"), index=False)
    if len(idx):
        idx["shard"] = f"shards/{shard.name}"
    meta["shard"] = f"shards/{shard.name}"
    return idx, meta


def build_jobs(cfg: Cfg, out_dir: pathlib.Path, overrides: dict | None = None,
               episode_offset: int = 0) -> list[dict[str, Any]]:
    """Episode e (counting from `episode_offset`) uses seed dataset.base_seed + e. Give every new batch
    its own base_seed / offset: equal seeds reproduce the same UE paths and shadowing maps."""
    ds = cfg.dataset
    jobs, e = [], int(episode_offset)
    for mech in ds.mechanisms:
        for _ in range(int(ds.episodes_per_mechanism)):
            seed = int(ds.base_seed) + e
            params = (sample_params(cfg, mech, np.random.default_rng(seed)) if bool(ds.randomize_params) else None)
            jobs.append({"episode_id": e, "mechanism": mech, "seed": seed, "duration_s": float(ds.duration_s),
                         "params": params, "overrides": overrides or {}, "out_dir": str(out_dir)})
            e += 1
    return jobs


def load_shard(out_dir: str | pathlib.Path, shard: str) -> dict[str, np.ndarray]:
    with np.load(pathlib.Path(out_dir) / shard) as z:
        return {k: z[k] for k in z.files}

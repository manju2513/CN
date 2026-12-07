"""Load Phase-1 datasets into one sample table (one row per handover attempt) and window arrays."""

from __future__ import annotations

import fnmatch
import pathlib

import numpy as np
import pandas as pd

from hosim.config import Cfg, load_config
from hosim.dataset import load_shard

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_phase2_config(path: str | pathlib.Path | None = None, overrides: dict | None = None) -> Cfg:
    """config/phase2.yaml (+ overrides) as a read-only Cfg."""
    import yaml

    from hosim.config import deep_merge
    p = pathlib.Path(path) if path else ROOT / "config" / "phase2.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    if overrides:
        d = deep_merge(d, overrides)
    return Cfg(d)


def load_raw(cfg: Cfg) -> pd.DataFrame:
    """All decision-event rows of all sources, with episode metadata (seed, ISD, duration) attached."""
    sim_default_isd = float(load_config().deployment.inter_site_distance_m)
    frames = []
    for src in cfg.data.sources:
        d = ROOT / src["dir"]
        idx = pd.read_csv(d / "index.csv", low_memory=False)
        ep = pd.read_csv(d / "episodes.csv")
        if "isd_m" not in ep.columns:                 # datasets made before ISD was recorded
            ep["isd_m"] = sim_default_isd
        keep = ["episode_id", "seed", "isd_m", "duration_s"]
        idx = idx.drop(columns=[c for c in ("seed", "isd_m") if c in idx.columns]).merge(ep[keep], on="episode_id")
        idx.insert(0, "source", src["name"])
        idx["source_dir"] = str(d)
        frames.append(idx)
    raw = pd.concat(frames, ignore_index=True)
    raw["sample_key"] = raw.source + ":" + raw.sample_id.astype(str)
    return raw


def select_samples(raw: pd.DataFrame, cfg: Cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task-A samples and a table of how many rows each filter removed."""
    dc = cfg.data
    steps = []
    s = raw[raw.event == dc.decision_event].copy()
    steps.append(("decision event == " + dc.decision_event, len(s)))
    if bool(dc.drop_warmup):
        s = s[s.window_valid_steps >= s.window_valid_steps.max()]
        steps.append(("full 2 s window (drop warm-up)", len(s)))
    s = s[s.t_s <= s.duration_s - float(dc.censor_margin_s) + 1e-9]
    steps.append((f"not in last {dc.censor_margin_s} s of episode", len(s)))
    s["y_label"] = s.label.map(lambda l: dc.label_map.get(l, None))
    s = s[s.y_label.notna()]
    steps.append(("label in the 5 task classes", len(s)))
    classes = list(dc.classes)
    s["y"] = s.y_label.map({c: i for i, c in enumerate(classes)}).astype(int)
    merged = set(dc.merged_failure_classes)
    s["y3_label"] = s.y_label.where(~s.y_label.isin(merged), "FAILURE")
    s["env_group"] = s.seed.astype(int)               # simulated environment: UE paths + shadowing maps
    return s.reset_index(drop=True), pd.DataFrame(steps, columns=["filter", "rows_left"])


def context_columns(samples: pd.DataFrame, cfg: Cfg) -> list[str]:
    """Allowed non-window input columns, expanding wildcards; refuses any forbidden column."""
    pats = list(cfg.features.ue_context) + list(cfg.features.mechanism_context)
    cols = [c for c in samples.columns if any(fnmatch.fnmatch(c, p) for p in pats)]
    bad = set(cols) & set(cfg.features.forbidden)
    if bad:
        raise ValueError(f"forbidden columns selected as features: {sorted(bad)}")
    return cols


def load_windows(samples: pd.DataFrame, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Windows (N, T, 1+K, F) and cell ids (N, 1+K) in the row order of `samples`."""
    W = C = None
    for (sdir, shard), g in samples.groupby(["source_dir", "shard"], sort=False):
        z = load_shard(sdir, shard)
        if W is None:
            W = np.empty((len(samples),) + z["windows"].shape[1:], dtype)
            C = np.empty((len(samples),) + z["cells"].shape[1:], np.int16)
        rows = g.row_in_shard.to_numpy()
        assert np.array_equal(z["sample_id"][rows], g.sample_id.to_numpy()), "index/shard mismatch"
        pos = samples.index.get_indexer(g.index)
        W[pos] = z["windows"][rows]
        C[pos] = z["cells"][rows]
    return W, C

"""Phase 2, milestone 4: ablations of the history-feature XGBoost (the model selected on validation in M3).

Base ("full"): history features over the 2 s window, serving + K = 4 neighbours, L1 and L3 RSRP and SINR,
handover history, speed + heading, mechanism one-hot + parameters. Each variant changes one thing:
  window_0.2 / 0.5 / 1.0     history features over the last w seconds only
  l1_only / l3_only          drop every L3 (resp. L1) RSRP feature (SINR kept in both)
  k1 / k2                    only the strongest K neighbours are reported (target features missing when the
                             target is not among them)
  no_speed_heading           drop speed and heading
  no_mech_params             drop the p_* parameters (mechanism one-hot kept)
M2-tuned hyper-parameters, class weights, rounds by early stopping on validation, 5 seeds.
Runs go to results/phase2/cache/ablation_runs/ (skipped if present); features to cache/ablation_features/.
"""

from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import pandas as pd

from phase2.data import ROOT, load_phase2_config, load_raw, load_windows, select_samples
from phase2.features import drop_constant, history_features
from phase2.splits import main_split
from phase2.tabular import as_matrix, fit_xgb

WINDOWS = [0.2, 0.5, 1.0]
KS = [1, 2]


def speed_heading(s: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"ue__speed_kmh": s.speed_kmh.to_numpy(), "ue__heading_sin": np.sin(s.heading_rad.to_numpy()),
                         "ue__heading_cos": np.cos(s.heading_rad.to_numpy())}, index=s.sample_key.to_numpy())


def window_cfg(cfg, w: float):
    """Slope windows clipped to the window length."""
    from hosim.config import Cfg, deep_merge
    sw = [min(float(v), w) for v in cfg.history_features.slope_windows_s]
    return Cfg(deep_merge(cfg.to_dict(), {"history_features": {"slope_windows_s": sw}}))


def build_variant_features(cfg, s, f) -> dict[str, pd.DataFrame]:
    """Feature table per variant (history part only; context added later)."""
    cache = ROOT / cfg.output_dir / "cache" / "ablation_features"
    cache.mkdir(parents=True, exist_ok=True)
    base_hist = f[[c for c in f.columns if c.startswith("hist__")]]
    ho_cols = ["hist__time_since_ho_s", "hist__n_ho_last_T"]
    out = {"full": base_hist}
    todo = [f"window_{w}" for w in WINDOWS] + [f"k{k}" for k in KS]
    missing = [v for v in todo if not (cache / f"{v}.parquet").exists()]
    if missing:
        W, C = load_windows(s, dtype=np.float16)
        for v in missing:
            t = time.time()
            if v.startswith("window_"):
                w = float(v.split("_")[1])
                T = int(round(w / 0.01))
                h = history_features(W[:, -T:], C, s, window_cfg(cfg, w))
            else:
                k = int(v[1:])
                h = history_features(W[:, :, :1 + k], C[:, :1 + k], s, cfg)
            h = h.add_prefix("hist__")
            h.index = s.sample_key.to_numpy()
            h.to_parquet(cache / f"{v}.parquet")
            print(f"features {v}: {h.shape[1]} columns ({time.time() - t:.0f} s)")
        del W
    for v in todo:
        h = pd.read_parquet(cache / f"{v}.parquet")
        out[v] = pd.concat([h, f[ho_cols]], axis=1)            # handover history is not window-based
    l3 = re.compile(r"(^|_)l3(_|$)")
    l1 = re.compile(r"(^|_)l1(_|$)")
    out["l1_only"] = base_hist[[c for c in base_hist.columns if not l3.search(c[6:])]]
    out["l3_only"] = base_hist[[c for c in base_hist.columns if not l1.search(c[6:])]]
    out["no_speed_heading"] = base_hist
    out["no_mech_params"] = base_hist
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    k = len(cfg.data.classes)
    runs = ROOT / cfg.output_dir / "cache" / "ablation_runs"
    runs.mkdir(parents=True, exist_ok=True)
    s, _ = select_samples(load_raw(cfg), cfg)
    f = pd.read_parquet(ROOT / cfg.output_dir / "cache" / "features_m2.parquet")
    assert (f.index == s.sample_key).all()
    tuned = json.loads((ROOT / cfg.output_dir / "m2" / "tuned_hyperparameters.json").read_text())
    params = tuned["history_xgb"]["params"]
    ue = speed_heading(s)
    ctx_all = f[[c for c in f.columns if c.startswith("ctx__")]]
    ctx_no_p = ctx_all[[c for c in ctx_all.columns if c.startswith("ctx__mech_")]]
    hist = build_variant_features(cfg, s, f)
    variants = {}
    for v, h in hist.items():
        parts = [h]
        if v != "no_speed_heading":
            parts.append(ue)
        parts.append(ctx_no_p if v == "no_mech_params" else ctx_all)
        variants[v] = pd.concat(parts, axis=1)
    y = s.y.to_numpy()
    t0 = time.time()
    for seed in range(int(cfg.metrics.n_seeds)):
        sp = main_split(s, cfg, seed).to_numpy()
        tr, va, te = sp == "train", sp == "val", sp == "test"
        for v, X in variants.items():
            path = runs / f"{v}_s{seed}.npz"
            if path.exists():
                continue
            cols = drop_constant(X.loc[tr])
            Xtr, Xva, Xte = (as_matrix(X.loc[m, cols]) for m in (tr, va, te))
            m = fit_xgb(Xtr, y[tr], Xva, y[va], k, params, cfg.models.xgb, seed, "balanced", "balanced")
            np.savez_compressed(path, val_proba=m.predict_proba(Xva), test_proba=m.predict_proba(Xte),
                                val_idx=np.flatnonzero(va), test_idx=np.flatnonzero(te),
                                meta=json.dumps({"variant": v, "seed": seed, "n_features": len(cols),
                                                 "best_iteration": int(m.best_iteration)}))
            print(f"{v} seed {seed}: {len(cols)} features, {m.best_iteration} rounds ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

"""Phase 2 revision: the shipped model's exact configuration, evaluated over the 5 seeds.

History-feature XGBoost on the "full" feature set (as exported: history + handover history + speed/heading +
mechanism context), M2-tuned hyper-parameters, NO class weights (training and early stopping on the natural
class mix). The M3 unweighted run (history_xgb_none) lacks speed/heading, so it is not the exported model.

Saves validation/test probabilities to <output_dir>/cache/xgb_runs/history_xgb_full_none_s{seed}.npz (skips
existing runs), in the format phase2_m4_report.py and phase2_env_bootstrap.py read.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from phase2.data import ROOT, load_phase2_config, load_raw, select_samples
from phase2.features import drop_constant
from phase2.splits import main_split
from phase2.tabular import as_matrix, fit_xgb

from phase2_ablations import speed_heading


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    k = len(cfg.data.classes)
    out = ROOT / cfg.output_dir / "cache" / "xgb_runs"
    out.mkdir(parents=True, exist_ok=True)
    s, _ = select_samples(load_raw(cfg), cfg)
    f = pd.read_parquet(ROOT / cfg.output_dir / "cache" / "features_m2.parquet")
    assert (f.index == s.sample_key).all()
    params = json.loads((ROOT / cfg.output_dir / "m2" / "tuned_hyperparameters.json").read_text())["history_xgb"]["params"]
    X = pd.concat([f[[c for c in f.columns if c.startswith("hist__")]], speed_heading(s),
                   f[[c for c in f.columns if c.startswith("ctx__")]]], axis=1)
    y = s.y.to_numpy()
    t0 = time.time()
    for seed in range(int(cfg.metrics.n_seeds)):
        path = out / f"history_xgb_full_none_s{seed}.npz"
        if path.exists():
            continue
        sp = main_split(s, cfg, seed).to_numpy()
        tr, va, te = sp == "train", sp == "val", sp == "test"
        cols = drop_constant(X.loc[tr])
        m = fit_xgb(as_matrix(X.loc[tr, cols]), y[tr], as_matrix(X.loc[va, cols]), y[va], k, params,
                    cfg.models.xgb, seed, "none", "none")
        np.savez_compressed(path, val_proba=m.predict_proba(as_matrix(X.loc[va, cols])),
                            test_proba=m.predict_proba(as_matrix(X.loc[te, cols])),
                            val_idx=np.flatnonzero(va), test_idx=np.flatnonzero(te),
                            meta=json.dumps({"variant": "history_xgb_full_none", "seed": seed,
                                             "best_iteration": int(m.best_iteration), "n_features": len(cols)}))
        print(f"seed {seed}: {m.best_iteration} rounds, {len(cols)} features ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

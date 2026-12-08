"""Phase 2, milestone 3: imbalance handling for the tree models, and validation outputs for calibration.

Variants (5 seeds, M2-tuned hyper-parameters, rounds by early stopping on validation):
  snapshot_xgb_weighted   class weights (as in M2)
  history_xgb_weighted    class weights (as in M2)
  history_xgb_smote       SMOTE on the training split only (median imputation + scaling fitted on train
                          for the neighbour search), no class weights
  history_xgb_none        no re-balancing
Saves validation and test probabilities to results/phase2/cache/xgb_runs/ (skips existing runs).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from phase2.data import ROOT, load_phase2_config, select_samples, load_raw
from phase2.features import drop_constant
from phase2.splits import main_split
from phase2.tabular import as_matrix, fit_xgb

VARIANTS = {"snapshot_xgb_weighted": ("snapshot_xgb", "snapshot", "balanced"),
            "history_xgb_weighted": ("history_xgb", "history", "balanced"),
            "history_xgb_smote": ("history_xgb", "history", "smote"),
            "history_xgb_none": ("history_xgb", "history", "none")}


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
    tuned = json.loads((ROOT / cfg.output_dir / "m2" / "tuned_hyperparameters.json").read_text())
    ctx = [c for c in f.columns if c.startswith("ctx__")]
    sets = {"snapshot": [c for c in f.columns if c.startswith("snap__") and not c.endswith("_BS")] + ctx,
            "history": [c for c in f.columns if c.startswith("hist__")] + ctx}
    y = s.y.to_numpy()
    t0 = time.time()
    for seed in range(int(cfg.metrics.n_seeds)):
        sp = main_split(s, cfg, seed).to_numpy()
        tr, va, te = sp == "train", sp == "val", sp == "test"
        for name, (tuned_key, fs, mode) in VARIANTS.items():
            path = out / f"{name}_s{seed}.npz"
            if path.exists():
                continue
            cols = drop_constant(f.loc[tr, sets[fs]])
            Xtr, Xva, Xte = (as_matrix(f.loc[m, cols]) for m in (tr, va, te))
            ytr = y[tr]
            params = tuned[tuned_key]["params"]
            if mode == "smote":
                imp = SimpleImputer(strategy="median").fit(Xtr)
                sc = StandardScaler().fit(imp.transform(Xtr))
                tf = lambda X: sc.transform(imp.transform(X)).astype(np.float32)
                Xtr, Xva, Xte = tf(Xtr), tf(Xva), tf(Xte)
                n0 = len(ytr)
                Xtr, ytr = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
                m = fit_xgb(Xtr, ytr, Xva, y[va], k, params, cfg.models.xgb, seed, "none", "balanced")
                extra = {"train_rows_before": n0, "train_rows_after": int(len(ytr))}
            elif mode == "none":
                m = fit_xgb(Xtr, ytr, Xva, y[va], k, params, cfg.models.xgb, seed, "none", "none")
                extra = {}
            else:
                m = fit_xgb(Xtr, ytr, Xva, y[va], k, params, cfg.models.xgb, seed, "balanced", "balanced")
                extra = {}
            np.savez_compressed(path, val_proba=m.predict_proba(Xva), test_proba=m.predict_proba(Xte),
                                val_idx=np.flatnonzero(va), test_idx=np.flatnonzero(te),
                                meta=json.dumps({"variant": name, "seed": seed, "best_iteration": int(m.best_iteration),
                                                 **extra}))
            print(f"{name} seed {seed}: {m.best_iteration} rounds ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

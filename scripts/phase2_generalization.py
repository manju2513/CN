"""Phase 2, milestone 4: generalisation splits for the tree models.

For each split in `split.generalization` (unseen speed, cell density, mechanism) and each seed: train on the
training condition (its rows in the main train/val groups), test on the held-out condition (environments
with no train/val row). Models: snapshot XGBoost and history-feature XGBoost ("full" feature set of the
ablations: history + handover history + speed/heading + mechanism context). M2-tuned hyper-parameters,
class weights. Runs go to results/phase2/cache/gen_runs/ (skipped if present).
GRU runs: scripts/phase2_sequence.py --archs gru --gen <split> --lr 0.001 --tag gen<split>.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from phase2.data import ROOT, load_phase2_config, load_raw, select_samples
from phase2.features import drop_constant
from phase2.splits import generalization_splits, main_split
from phase2.tabular import as_matrix, fit_xgb

from phase2_ablations import speed_heading


def feature_sets(f: pd.DataFrame, s: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ctx = f[[c for c in f.columns if c.startswith("ctx__")]]
    snap = f[[c for c in f.columns if c.startswith("snap__") and not c.endswith("_BS")]]
    hist = f[[c for c in f.columns if c.startswith("hist__")]]
    return {"snapshot_xgb": pd.concat([snap, ctx], axis=1),
            "history_xgb": pd.concat([hist, speed_heading(s), ctx], axis=1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    k = len(cfg.data.classes)
    out = ROOT / cfg.output_dir / "cache" / "gen_runs"
    out.mkdir(parents=True, exist_ok=True)
    s, _ = select_samples(load_raw(cfg), cfg)
    f = pd.read_parquet(ROOT / cfg.output_dir / "cache" / "features_m2.parquet")
    assert (f.index == s.sample_key).all()
    tuned = json.loads((ROOT / cfg.output_dir / "m2" / "tuned_hyperparameters.json").read_text())
    sets = feature_sets(f, s)
    y = s.y.to_numpy()
    t0 = time.time()
    for seed in range(int(cfg.metrics.n_seeds)):
        gens = generalization_splits(s, cfg, main_split(s, cfg, seed))
        for split, sp in gens.items():
            sp = sp.to_numpy()
            tr, va, te = sp == "train", sp == "val", sp == "test"
            for model, X in sets.items():
                path = out / f"{split}_{model}_s{seed}.npz"
                if path.exists():
                    continue
                cols = drop_constant(X.loc[tr])
                Xtr, Xva, Xte = (as_matrix(X.loc[m, cols]) for m in (tr, va, te))
                m = fit_xgb(Xtr, y[tr], Xva, y[va], k, tuned[model]["params"], cfg.models.xgb, seed)
                np.savez_compressed(path, val_proba=m.predict_proba(Xva), test_proba=m.predict_proba(Xte),
                                    val_idx=np.flatnonzero(va), test_idx=np.flatnonzero(te),
                                    meta=json.dumps({"split": split, "model": model, "seed": seed,
                                                     "n_train": int(tr.sum()), "n_test": int(te.sum()),
                                                     "best_iteration": int(m.best_iteration)}))
                print(f"{split} {model} seed {seed}: train {tr.sum()}, test {te.sum()} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

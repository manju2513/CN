"""Reproducibility check: Sun et al. (IEEE TWC 2025) XGBoost recipe on their public data (THA.csv).

Their main/XGB.py: StandardScaler fitted on ALL rows, unseeded random 70/30 row split, SMOTE on the
training part, XGBClassifier(n_estimators=500, learning_rate=0.01, max_depth=25, min_child_weight=1,
gamma=0.3), plain accuracy. Labels: 0 successful HO, 1 ping-pong, 2 too-late, 3 too-early.

We run that recipe unchanged except for fixed seeds (5 repetitions) and report our metric suite.
Variant "contiguous": the file has no episode / trajectory id, so the closest we can get to a group split
is to train on the first 70 % of rows and test on the last 30 % (rows are stored in simulation order).
Their code is read, not executed.

  python scripts/reference_sun2025.py [--data ../external/HO/HO/data/THA.csv]
Writes results/phase2/reference_sun2025/.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from phase2.data import ROOT, load_phase2_config
from phase2.metrics import confusion, evaluate, summarize

CLASSES = ["SUCCESS", "PING_PONG", "TOO_LATE", "TOO_EARLY"]      # their INDEX 0..3


def run(X, y, split: str, seed: int, rc) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs = StandardScaler().fit_transform(X)                  # as published: fitted on all rows
    if split == "random":
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=float(rc.test_size), random_state=seed)
    else:
        n = int(round(len(y) * (1 - float(rc.test_size))))
        Xtr, Xte, ytr, yte = Xs[:n], Xs[n:], y[:n], y[n:]
    Xtr, ytr = SMOTE(random_state=int(rc.smote_random_state) + seed).fit_resample(Xtr, ytr)
    m = XGBClassifier(**dict(rc.xgb_params), random_state=seed, n_jobs=-1, tree_method="hist")
    m.fit(Xtr, ytr)
    return yte, m.predict_proba(Xte), m.feature_importances_


def main() -> None:
    cfg = load_phase2_config()
    rc = cfg.reference_sun2025
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str((ROOT / rc.data_path).resolve()))
    ap.add_argument("--seeds", type=int, default=int(cfg.metrics.n_seeds))
    a = ap.parse_args()
    out = ROOT / cfg.output_dir / "reference_sun2025"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.data)
    y = df.pop("INDEX").to_numpy()
    keep = np.isin(y, range(len(CLASSES)))                  # THA.csv holds 0..3 only; guard anyway
    X, y = df.to_numpy(float)[keep], y[keep]
    k = len(CLASSES)
    cm_cfg = cfg.metrics.cost_matrix
    cost = np.array([[float(cm_cfg[t][p]) for p in CLASSES] for t in CLASSES])
    info = {"file": pathlib.Path(a.data).name, "rows": int(len(y)), "features": list(df.columns),
            "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
            "constant_columns": [c for c in df.columns if df[c].nunique() == 1]}
    print(json.dumps(info, indent=1))

    runs, cms = [], {}
    for split in ("random", "contiguous"):
        for seed in range(a.seeds):
            t = time.time()
            yte, p, imp = run(X, y, split, seed, rc)
            r = evaluate(yte, p, CLASSES, cost, int(cfg.ece_bins))
            maj = np.zeros_like(p)
            maj[:, 0] = 1
            r_maj = evaluate(yte, maj, CLASSES, cost, int(cfg.ece_bins))
            runs.append({"split": split, "model": "sun2025_xgb", "seed": seed, **r})
            runs.append({"split": split, "model": "always_success", "seed": seed, **r_maj})
            if seed == 0:
                cms[split] = confusion(yte, p, k).tolist()
                info[f"feature_importance_{split}"] = dict(zip(df.columns, map(float, imp)))
            print(f"{split} seed {seed}: acc {r['accuracy']:.4f} macro-F1 {r['macro_f1']:.3f} ({time.time() - t:.0f} s)")
    runs = pd.DataFrame(runs)
    runs.to_csv(out / "runs.csv", index=False)
    met = ["accuracy", "macro_f1", "balanced_acc", "macro_pr_auc", "ece", "cost_per_sample"] + \
          [f"recall_{c}" for c in CLASSES] + [f"precision_{c}" for c in CLASSES]
    summ = summarize(runs, ["split", "model"], met, float(cfg.metrics.ci_level))
    summ.to_csv(out / "summary.csv", index=False)
    info["confusion_seed0"] = cms
    (out / "info.json").write_text(json.dumps(info, indent=2))
    show = ["accuracy", "macro_f1", "balanced_acc"] + [f"recall_{c}" for c in CLASSES]
    lines = ["| split | model | " + " | ".join(show) + " |", "|---|---|" + "---|" * len(show)]
    for _, r in summ.iterrows():
        lines.append(f"| {r.split} | {r.model} | " + " | ".join(f"{r[m]:.3f} ± {r[m + '_ci']:.3f}" for m in show) + " |")
    lines.append(f"\nPaper reports 94.83 % accuracy. {a.seeds} seeds, mean ± {cfg.metrics.ci_level:.0%} CI; "
                 f"test = 30 % of {len(y)} rows.")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

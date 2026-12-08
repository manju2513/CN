"""Why do history features help only a little? Feature-group diagnostics on the VALIDATION split
(seed-0 partition; the test split is not touched). All variants use the tuned history-XGBoost
hyper-parameters, so differences come from the inputs only.

  python scripts/phase2_m2_diagnostics.py    (needs the feature cache from phase2_baselines.py)
Writes results/phase2/m2/diagnostics.csv and feature_importance.csv.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from phase2.data import ROOT, load_phase2_config, load_raw, load_windows, select_samples
from phase2.metrics import cost_matrix, evaluate
from phase2.splits import main_split
from phase2.tabular import as_matrix, fit_xgb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    classes = list(cfg.data.classes)
    k = len(classes)
    out = ROOT / cfg.output_dir / "m2"
    s, _ = select_samples(load_raw(cfg), cfg)
    f = pd.read_parquet(ROOT / cfg.output_dir / "cache" / "features_m2.parquet")
    assert (f.index == s.sample_key).all()
    W, C = load_windows(s, dtype=np.float16)
    # snapshot variant without the L3 filter's memory: instantaneous L1 RSRP at the decision step
    from phase2.features import target_position
    pos = target_position(C, s.target.to_numpy())
    last = W[:, -1].astype(np.float32)
    f["diag__S_L1"] = last[:, 0, 0]
    f["diag__T_L1"] = np.where(pos >= 0, last[np.arange(len(s)), np.maximum(pos, 0), 0], np.nan)

    y = s.y.to_numpy()
    sp = main_split(s, cfg, 0).to_numpy()
    tr, va = sp == "train", sp == "val"
    params = json.loads((out / "tuned_hyperparameters.json").read_text())["history_xgb"]["params"]
    ctx = [c for c in f.columns if c.startswith("ctx__")]
    ue = ["snap__V", "snap__dir"]
    snap_l3 = ["snap__S_RSRP", "snap__T_RSRP", "snap__S_SINR", "snap__T_SINR"]
    snap_l1 = ["diag__S_L1", "diag__T_L1", "snap__S_SINR", "snap__T_SINR"]
    ho = ["hist__time_since_ho_s", "hist__n_ho_last_T"]
    hist = [c for c in f.columns if c.startswith("hist__")]
    hist_no_ho = [c for c in hist if c not in ho]
    last_only = [c for c in hist_no_ho if c.endswith("_last") or c == "hist__tgt_rank"]
    variants = {
        "context only (mechanism, parameters, speed, heading)": ctx + ue,
        "snapshot, L3 RSRP + SINR (Sun et al.)": snap_l3 + ue + ctx,
        "snapshot, L1 RSRP + SINR (no filter memory)": snap_l1 + ue + ctx,
        "snapshot + handover history (2 features)": snap_l3 + ue + ctx + ho,
        "all cells, last values only (no time statistics)": last_only + ue + ctx,
        "history statistics, no handover history": hist_no_ho + ue + ctx,
        "history statistics + handover history (M2 model)": hist + ctx,
    }
    cost = cost_matrix(cfg, classes)
    rows = []
    for name, cols in variants.items():
        cols = [c for c in cols if f.loc[tr, c].nunique() > 1]
        m = fit_xgb(as_matrix(f.loc[tr, cols]), y[tr], as_matrix(f.loc[va, cols]), y[va], k, params,
                    cfg.models.xgb, 0)
        p = m.predict_proba(as_matrix(f.loc[va, cols]))
        r = evaluate(y[va], p, classes, cost, int(cfg.ece_bins))
        rows.append({"variant": name, "n_features": len(cols), **{key: r[key] for key in
                     ["macro_f1", "macro_pr_auc", "nll"] + [f"pr_auc_{c}" for c in classes]}})
        print(f"{name:55s} F1 {r['macro_f1']:.3f}  PR-AUC {r['macro_pr_auc']:.3f}  NLL {r['nll']:.4f}")
        if name.endswith("(M2 model)"):
            imp = pd.Series(m.get_booster().get_score(importance_type="total_gain"))
            imp.index = [cols[int(i[1:])] if i.startswith("f") and i[1:].isdigit() else i for i in imp.index]
            (imp / imp.sum()).sort_values(ascending=False).rename("gain_share").to_csv(out / "feature_importance.csv")
    pd.DataFrame(rows).to_csv(out / "diagnostics.csv", index=False)
    print(pd.read_csv(out / "feature_importance.csv", index_col=0).head(15).round(4).to_string())


if __name__ == "__main__":
    main()

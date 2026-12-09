"""Phase 2, milestone 4: export the selected Task-A model as a stand-alone predictor (predictor/ package).

Model: history-feature XGBoost on the ablation "full" feature set (history + handover history + speed/heading +
mechanism context), no class weights by default (--weighting; class weights were the M4 choice, the natural mix
replaced them in the Phase 2 revision), M2-tuned hyper-parameters, trained on the seed-0 training split with early
stopping on validation; calibrated by bias + temperature scaling on validation. Writes
models/phase2_predictor/{model.ubj, predictor.json}, then reloads it through predictor.load() on the raw test
windows and checks that it reproduces the training pipeline's calibrated probabilities.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from phase2.calibration import bayes_decision, fit, to_logits
from phase2.data import ROOT, load_phase2_config, load_raw, load_windows, select_samples
from phase2.features import DT_S, drop_constant, target_position
from phase2.metrics import cost_matrix, evaluate
from phase2.splits import main_split
from phase2.tabular import as_matrix, fit_xgb

from phase2_origin_feature import full_features

OUT = ROOT / "models" / "phase2_predictor"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    ap.add_argument("--out", default=None, help="output folder (default: models/phase2_predictor)")
    ap.add_argument("--weighting", choices=["balanced", "none"], default="none",
                    help="class weighting for training and early stopping (default: none, the natural class mix; "
                         "chosen in the Phase 2 revision for better probabilities at equal cost)")
    ap.add_argument("--origin-feature", action="store_true",
                    help="add the ctx__ltm_kept input (attempt opened automatically after an LTM switch)")
    a = ap.parse_args()
    out_dir = ROOT / a.out if a.out else OUT
    cfg = load_phase2_config(a.config)
    classes = list(cfg.data.classes)
    k = len(classes)
    s, _ = select_samples(load_raw(cfg), cfg)
    f = pd.read_parquet(ROOT / cfg.output_dir / "cache" / "features_m2.parquet")
    assert (f.index == s.sample_key).all()
    tuned = json.loads((ROOT / cfg.output_dir / "m2" / "tuned_hyperparameters.json").read_text())
    params = tuned["history_xgb"]["params"]
    X = full_features(s, f, with_origin=a.origin_feature)
    y = s.y.to_numpy()
    sp = main_split(s, cfg, 0).to_numpy()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    cols = drop_constant(X.loc[tr])
    m = fit_xgb(as_matrix(X.loc[tr, cols]), y[tr], as_matrix(X.loc[va, cols]), y[va], k, params, cfg.models.xgb, 0,
                a.weighting, a.weighting)
    cal = fit("bias_temperature", to_logits(m.predict_proba(as_matrix(X.loc[va, cols]))), y[va])
    cost = cost_matrix(cfg, classes)
    raw_test = m.predict_proba(as_matrix(X.loc[te, cols]))
    ref_test = cal(to_logits(raw_test))
    num = lambda d: {key: float(v) for key, v in d.items() if isinstance(v, (int, float, np.floating))}
    decide_test = bayes_decision(ref_test, cost)

    out_dir.mkdir(parents=True, exist_ok=True)
    booster = m.get_booster()
    booster.save_model(str(out_dir / "model.ubj"))
    hc = cfg.history_features
    spec = {
        "name": "phase2_task_a_history_xgb",
        "task": "handover failure type at the ATTEMPT decision point",
        "classes": classes,
        "mechanisms": sorted(s.mechanism.unique().tolist()),
        "feature_columns": cols,
        "features": {"window_steps": int(round(float(cfg.sequence.window_s) / DT_S)), "dt_s": DT_S,
                     "n_last_steps": int(round(min(hc.slope_windows_s) / DT_S)), "n_cells": 5,
                     "time_since_ho_cap_s": float(hc.time_since_ho_cap_s),
                     "ho_count_window_s": float(hc.ho_count_window_s)},
        "normalization": "none (tree model; features are used in physical units)",
        "calibration": cal.to_dict(),
        "cost_matrix": cost.tolist(),
        "model_file": "model.ubj",
        "xgb_params": params, "best_iteration": int(m.best_iteration),
        "training": {"split_seed": int(cfg.seed), "partition_seed": 0, "n_train": int(tr.sum()),
                     "n_val": int(va.sum()), "class_weighting": a.weighting,
                     "config": a.config or "config/phase2.yaml",
                     "data_sources": [{"name": str(d["name"]), "dir": str(d["dir"])} for d in cfg.data.sources]},
        # How to read the three metric blocks (all on the seed-0 test split):
        "test_metrics_note": (
            "test_metrics: argmax of the CALIBRATED probabilities (predict_proba). Bias calibration restores the "
            "natural class prior, so this argmax rarely picks rare classes. test_metrics_uncalibrated_argmax: "
            "argmax of the class-weighted booster before calibration, the definition used for macro-F1 in "
            "comparison_table.md. test_cost_decide: mean cost of decide(predict_proba(...)), the cost-optimal "
            "decision, which is the cost reported in comparison_table.md. Consumers should use the probabilities "
            "or decide(), not argmax."),
        "test_metrics": num(evaluate(y[te], ref_test, classes, cost, 15)),
        "test_metrics_uncalibrated_argmax": num(evaluate(y[te], raw_test, classes, cost, 15)),
        "test_cost_decide": float(cost[y[te], decide_test].mean()),
        "test_decide_share_flagged_success_as_failure": float(
            (decide_test[y[te] == classes.index("SUCCESS")] != classes.index("SUCCESS")).mean()),
    }
    (out_dir / "predictor.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # --- round trip through the stand-alone package on raw windows -------------------------------------
    from predictor import load
    p = load(out_dir)
    idx = np.flatnonzero(te)
    st = s.iloc[idx]
    W, C = load_windows(st, dtype=np.float32)
    ctx = st[["mechanism", "speed_kmh", "heading_rad"] + [c for c in st.columns if c.startswith("p_")]].copy()
    ctx["target_col"] = target_position(C, st.target.to_numpy())
    ctx["time_since_ho_s"] = f.loc[st.sample_key, "hist__time_since_ho_s"].to_numpy()
    ctx["n_ho_last_T"] = f.loc[st.sample_key, "hist__n_ho_last_T"].to_numpy()
    ctx["attempt_origin"] = st.attempt_origin.fillna("trigger").to_numpy() if "attempt_origin" in st else "trigger"
    got = p.predict_proba(W, ctx)
    err = float(np.abs(got - ref_test).max())
    one = p.predict_proba(W[0], ctx.iloc[0].to_dict())
    lat = []
    for i in range(200):
        t = time.perf_counter()
        p.predict_proba(W[i], ctx.iloc[i].to_dict())
        lat.append(time.perf_counter() - t)
    spec["roundtrip_max_abs_diff"] = err
    spec["latency_ms_single_end_to_end"] = float(np.median(lat) * 1000)
    (out_dir / "predictor.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"exported {len(cols)} features; test macro-F1 calibrated argmax {spec['test_metrics']['macro_f1']:.4f}, "
          f"uncalibrated argmax {spec['test_metrics_uncalibrated_argmax']['macro_f1']:.4f}; "
          f"cost decide() {spec['test_cost_decide']:.4f}; "
          f"round-trip max |diff| {err:.2e}; single {one.round(3)}; latency {spec['latency_ms_single_end_to_end']:.2f} ms")
    assert err < 1e-4, "stand-alone predictor does not reproduce the training pipeline"


if __name__ == "__main__":
    main()

"""Phase 2 revision, Task A: the LTM attempt origin as a model input.

After an LTM cell switch the simulator keeps the remaining candidate configurations and opens a new attempt at
once (attempt_origin = "ltm_kept_candidates"); all other attempts are opened by a measurement event
("trigger"). These automatic attempts are ~9 % of test rows, have a different class mix, and score far worse
(history XGB macro-F1 0.206 vs 0.309 on trigger-opened LTM attempts). Whether an attempt was opened this way
is known at the decision instant, so it is a legitimate input: ctx__ltm_kept (1 / 0; always 0 for A3 / CHO).

Trains the history-feature XGBoost on the full feature set + ctx__ltm_kept, with and without class weights,
5 seeds, M2-tuned hyper-parameters (the same as without the input; not re-tuned). Saves runs to
<output_dir>/cache/xgb_runs/history_xgb_full_origin_{none,balanced}_s{seed}.npz (resumable), then compares
with the same models without the input, overall and on the LTM subsets, and writes
<output_dir>/m4/origin_feature.{md,csv}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from phase2.data import ROOT, load_phase2_config, load_raw, select_samples
from phase2.features import drop_constant
from phase2.metrics import cost_matrix, summarize
from phase2.splits import main_split
from phase2.tabular import as_matrix, fit_xgb

from phase2_ablations import speed_heading
from phase2_m4_report import load_run, score

ORIGIN_KEPT = "ltm_kept_candidates"


def origin_feature(s: pd.DataFrame) -> pd.DataFrame:
    """ctx__ltm_kept: 1 if the attempt was opened automatically after an LTM switch."""
    o = s.attempt_origin.fillna("trigger").astype(str) if "attempt_origin" in s else pd.Series("trigger", s.index)
    return pd.DataFrame({"ctx__ltm_kept": (o == ORIGIN_KEPT).astype(np.float32).to_numpy()}, index=s.index)


def full_features(s: pd.DataFrame, f: pd.DataFrame, with_origin: bool) -> pd.DataFrame:
    """The exported model's feature table (history + handover history + speed/heading + context)."""
    parts = [f[[c for c in f.columns if c.startswith("hist__")]], speed_heading(s),
             f[[c for c in f.columns if c.startswith("ctx__")]]]
    if with_origin:
        parts.append(origin_feature(s).set_axis(f.index))
    return pd.concat(parts, axis=1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    classes = list(cfg.data.classes)
    k = len(classes)
    cost = cost_matrix(cfg, classes)
    nb = int(cfg.ece_bins)
    merge = [classes.index(c) for c in cfg.data.merged_failure_classes]
    base = ROOT / cfg.output_dir
    xr = base / "cache" / "xgb_runs"
    s, _ = select_samples(load_raw(cfg), cfg)
    f = pd.read_parquet(base / "cache" / "features_m2.parquet")
    assert (f.index == s.sample_key).all()
    params = json.loads((base / "m2" / "tuned_hyperparameters.json").read_text())["history_xgb"]["params"]
    X = full_features(s, f, with_origin=True)
    y = s.y.to_numpy()
    print(f"ctx__ltm_kept = 1 on {int(X.ctx__ltm_kept.sum())} of {len(X)} attempts", flush=True)
    t0 = time.time()
    for seed in range(int(cfg.metrics.n_seeds)):
        sp = main_split(s, cfg, seed).to_numpy()
        tr, va, te = sp == "train", sp == "val", sp == "test"
        for w in ("none", "balanced"):
            path = xr / f"history_xgb_full_origin_{w}_s{seed}.npz"
            if path.exists():
                continue
            cols = drop_constant(X.loc[tr])
            assert "ctx__ltm_kept" in cols
            m = fit_xgb(as_matrix(X.loc[tr, cols]), y[tr], as_matrix(X.loc[va, cols]), y[va], k, params,
                        cfg.models.xgb, seed, w, w)
            np.savez_compressed(path, val_proba=m.predict_proba(as_matrix(X.loc[va, cols])),
                                test_proba=m.predict_proba(as_matrix(X.loc[te, cols])),
                                val_idx=np.flatnonzero(va), test_idx=np.flatnonzero(te),
                                meta=json.dumps({"variant": f"history_xgb_full_origin_{w}", "seed": seed,
                                                 "best_iteration": int(m.best_iteration), "n_features": len(cols)}))
            print(f"{w} seed {seed}: {m.best_iteration} rounds, {len(cols)} features ({time.time() - t0:.0f} s)",
                  flush=True)

    # ------------------------------------------------------------------ comparison
    models = {"weighted": ("class weights", base / "cache" / "ablation_runs" / "full_s{}.npz",
                           xr / "history_xgb_full_origin_balanced_s{}.npz"),
              "unweighted": ("no re-balancing (shipped)", xr / "history_xgb_full_none_s{}.npz",
                             xr / "history_xgb_full_origin_none_s{}.npz")}
    kept = (s.attempt_origin.fillna("trigger").to_numpy() == ORIGIN_KEPT)
    mech = s.mechanism.to_numpy()
    rows = []
    for key, (label, p_without, p_with) in models.items():
        for variant, pat in (("without", p_without), ("with origin", p_with)):
            for seed in range(int(cfg.metrics.n_seeds)):
                zv, zt, iv, it, _ = load_run(str(pat).format(seed), "xgb")
                subsets = {"all test attempts": np.ones(len(it), bool),
                           "LTM: trigger-opened": (mech[it] == "ltm") & ~kept[it],
                           "LTM: opened after a switch": (mech[it] == "ltm") & kept[it],
                           "A3 + CHO": mech[it] != "ltm"}
                for sub, msk in subsets.items():
                    m, _, _ = score(zv, zt, y[iv], y[it], classes, cost, nb, merge, rows_mask=msk)
                    rows.append({"model": key, "label": label, "variant": variant, "subset": sub, "seed": seed,
                                 "n": int(msk.sum()), **m})
    df = pd.DataFrame(rows)
    out = base / "m4"
    df.to_csv(out / "origin_feature_runs.csv", index=False)
    met = ["macro_f1", "macro_pr_auc", "cost_bayes", "ece_cal", "nll_cal", "n"]
    summ = summarize(df, ["model", "label", "subset", "variant"], met, float(cfg.metrics.ci_level))
    summ.to_csv(out / "origin_feature.csv", index=False)
    fmt = lambda r, c: f"{r[c]:.3f} ± {r[c + '_ci']:.3f}"
    md = ["# Task A: LTM attempt origin as an input (test split)", "",
          "ctx__ltm_kept = 1 for attempts opened automatically after an LTM switch (known at the decision). "
          "History-feature XGBoost on the full feature set, same hyper-parameters, 5 seeds, mean ± 95 % CI. "
          "Macro-F1 / PR-AUC: uncalibrated outputs; cost: cost-optimal decision on calibrated probabilities; "
          "every run is calibrated on all of its validation rows and scored on the subset.", ""]
    for key, (label, _, _) in models.items():
        md += [f"## History XGBoost, {label}", "",
               "| subset | n | input | macro-F1 | macro PR-AUC | cost | NLL (cal.) |", "|---|---|---|---|---|---|---|"]
        g = summ[summ.model == key]
        for sub in ("all test attempts", "LTM: trigger-opened", "LTM: opened after a switch", "A3 + CHO"):
            for variant in ("without", "with origin"):
                r = g[(g.subset == sub) & (g.variant == variant)].iloc[0]
                md.append(f"| {sub} | {int(r.n)} | {variant} | {fmt(r, 'macro_f1')} | {fmt(r, 'macro_pr_auc')} | "
                          f"{fmt(r, 'cost_bayes')} | {fmt(r, 'nll_cal')} |")
        md.append("")
    (out / "origin_feature.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""Phase 2 revision: confidence intervals that include the choice of test environments.

The M2-M4 tables give mean ± 95 % CI over 5 training seeds on a FIXED set of test environments, so they
ignore which environments happened to be drawn for test. This script resamples the test environments
(cluster bootstrap over `env_group` = simulator seed, with replacement) and recomputes, for every resample,
each model's seed-averaged macro-F1, macro PR-AUC and cost, plus paired differences between models on the
same resample. No model is retrained: it reads the cached per-sample validation/test outputs
(<output_dir>/cache/{xgb_runs, ablation_runs, seq_runs}) and calibrates each run exactly as
phase2_m4_report.py does (bias + temperature on that run's validation rows).

Writes <output_dir>/m4/env_bootstrap.{csv,md} and env_bootstrap_deltas.csv.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

from phase2.calibration import bayes_decision, fit
from phase2.data import ROOT, load_phase2_config, load_raw, select_samples
from phase2.metrics import cost_matrix, evaluate
from phase2.splits import main_split

from phase2_m4_report import load_run

MODELS = {  # name in the comparison table -> (cache folder, file pattern, kind)
    "snapshot_xgb": ("xgb_runs", "snapshot_xgb_weighted_s{}.npz", "xgb"),
    "history_xgb": ("ablation_runs", "full_s{}.npz", "xgb"),
    "history_xgb_unweighted": ("xgb_runs", "history_xgb_none_s{}.npz", "xgb"),
    "history_xgb_full_unweighted": ("xgb_runs", "history_xgb_full_none_s{}.npz", "xgb"),
    "history_xgb_origin": ("xgb_runs", "history_xgb_full_origin_balanced_s{}.npz", "xgb"),
    "history_xgb_origin_unweighted": ("xgb_runs", "history_xgb_full_origin_none_s{}.npz", "xgb"),
    "history_xgb_smote": ("xgb_runs", "history_xgb_smote_s{}.npz", "xgb"),
    "gru": ("seq_runs", "wce_gru_s{}.npz", "seq"),
    "lstm": ("seq_runs", "wce_lstm_s{}.npz", "seq"),
    "tcn": ("seq_runs", "wce_tcn_s{}.npz", "seq"),
    "transformer": ("seq_runs", "wce_transformer_s{}.npz", "seq"),
    "gru_focal": ("seq_runs", "focal_gru_s{}.npz", "seq"),
}
# (a, b): report a - b. Higher is better for macro-F1 / PR-AUC, lower is better for cost.
PAIRS = [("history_xgb", "snapshot_xgb"), ("history_xgb", "gru"), ("history_xgb_unweighted", "history_xgb"),
         ("gru", "snapshot_xgb"), ("history_xgb_full_unweighted", "history_xgb"),
         ("history_xgb_full_unweighted", "history_xgb_unweighted"), ("history_xgb_full_unweighted", "snapshot_xgb"),
         ("history_xgb_origin", "history_xgb"), ("history_xgb_origin_unweighted", "history_xgb_full_unweighted")]
METRICS = ["macro_f1", "macro_pr_auc", "cost_bayes"]


class Run:
    """One (model, seed): everything needed to score any row weighting in O(n)."""

    def __init__(self, y, raw, cal, cost, k):
        self.k = k
        self.y = y
        self.pred = raw.argmax(1)
        self.cost_row = cost[y, bayes_decision(cal, cost)]
        self.order = [np.argsort(-raw[:, c], kind="stable") for c in range(k)]
        self.pos = [(y[o] == c) for c, o in zip(range(k), self.order)]

    def scores(self, w):
        k = self.k
        cm = np.bincount(self.y * k + self.pred, weights=w, minlength=k * k).reshape(k, k)
        tp = np.diag(cm)
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
        aps = []
        for o, pos in zip(self.order, self.pos):
            ws = w[o]
            wp = ws * pos
            ctp = np.cumsum(wp)
            if ctp[-1] <= 0:
                continue
            prec = ctp / np.maximum(np.cumsum(ws), 1e-12)
            aps.append(float((prec * wp).sum() / ctp[-1]))
        return {"macro_f1": float(f1.mean()), "macro_pr_auc": float(np.mean(aps)),
                "cost_bayes": float((w * self.cost_row).sum() / w.sum())}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # tables contain Δ, ±, –; Windows redirects default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_phase2_config(a.config)
    classes = list(cfg.data.classes)
    k = len(classes)
    cost = cost_matrix(cfg, classes)
    level = float(cfg.metrics.ci_level)
    seeds = range(int(cfg.metrics.n_seeds))
    base = ROOT / cfg.output_dir
    cache = base / "cache"
    s, _ = select_samples(load_raw(cfg), cfg)
    y = s.y.to_numpy()
    env = s.env_group.astype(str).to_numpy()

    test_idx = np.flatnonzero(main_split(s, cfg, 0).to_numpy() == "test")
    envs, env_code = np.unique(env[test_idx], return_inverse=True)
    g = len(envs)
    pos_of = {r: i for i, r in enumerate(test_idx)}

    runs: dict[str, list[Run]] = {}
    check = []
    for model, (folder, pat, kind) in MODELS.items():
        for seed in seeds:
            p = cache / folder / pat.format(seed)
            if not p.exists():
                continue
            zv, zt, iv, it, _ = load_run(p, kind)
            assert set(it.tolist()) == set(test_idx.tolist()), f"{p.name}: test rows differ from the main split"
            perm = np.array([pos_of[r] for r in it])       # put rows in test_idx order
            zt_ord = np.empty_like(zt)
            zt_ord[perm] = zt
            cal = fit("bias_temperature", zv, y[iv])
            raw, pc = softmax(zt_ord, axis=1), cal(zt_ord)
            r = Run(y[test_idx], raw, pc, cost, k)
            runs.setdefault(model, []).append(r)
            # sanity: unit weights reproduce the M4 numbers (PR-AUC up to tie handling)
            ref = evaluate(y[test_idx], raw, classes, cost, 15)
            got = r.scores(np.ones(len(test_idx)))
            check.append({"model": model, "seed": seed, "d_macro_f1": got["macro_f1"] - ref["macro_f1"],
                          "d_macro_pr_auc": got["macro_pr_auc"] - ref["macro_pr_auc"]})
    chk = pd.DataFrame(check)
    print(f"{g} test environments, {len(test_idx)} rows; max |Δ| vs evaluate(): "
          f"macro-F1 {chk.d_macro_f1.abs().max():.2e}, PR-AUC {chk.d_macro_pr_auc.abs().max():.2e}")

    point = {m: {met: np.mean([r.scores(np.ones(len(test_idx)))[met] for r in rr]) for met in METRICS}
             for m, rr in runs.items()}
    rng = np.random.default_rng(int(cfg.seed))
    boot = {m: {met: np.empty(a.n_boot) for met in METRICS} for m in runs}
    for b in range(a.n_boot):
        w = np.bincount(rng.integers(0, g, g), minlength=g)[env_code].astype(float)
        for m, rr in runs.items():
            sc = [r.scores(w) for r in rr]
            for met in METRICS:
                boot[m][met][b] = np.mean([x[met] for x in sc])

    lo, hi = 50 * (1 - level), 50 * (1 + level)
    comp = pd.read_csv(base / "comparison_table.csv", index_col="model")
    rows = []
    for m in runs:
        row = {"model": m, "name": comp.loc[m, "name"] if m in comp.index else m}
        for met in METRICS:
            v = boot[m][met]
            row[met] = point[m][met]
            row[f"{met}_env_lo"], row[f"{met}_env_hi"] = np.percentile(v, [lo, hi])
            row[f"{met}_seed_ci"] = comp.loc[m, f"{met}_ci"] if m in comp.index else np.nan
        rows.append(row)
    tab = pd.DataFrame(rows)
    out = base / "m4"
    tab.to_csv(out / "env_bootstrap.csv", index=False)

    drows = []
    for x, z in PAIRS:
        if x not in boot or z not in boot:
            continue
        for met in METRICS:
            d = boot[x][met] - boot[z][met]
            better = (d < 0) if met == "cost_bayes" else (d > 0)
            drows.append({"a": x, "b": z, "metric": met, "delta": point[x][met] - point[z][met],
                          "lo": np.percentile(d, lo), "hi": np.percentile(d, hi), "share_a_better": better.mean()})
    dt = pd.DataFrame(drows)
    dt.to_csv(out / "env_bootstrap_deltas.csv", index=False)

    pct = f"{int(round(level * 100))} %"
    md = ["# Task A: confidence intervals over test environments (cluster bootstrap)", "",
          f"Test split: {len(test_idx)} attempts from {g} environments (simulator seeds). {a.n_boot} resamples "
          "of the environments with replacement; in each, every model's metric is averaged over its 5 training "
          f"seeds. Interval = {pct} percentile interval. 'Seed CI' is the ± half-width of the existing table "
          "(training repetitions on the fixed test set), shown for comparison. Macro-F1 and PR-AUC: uncalibrated "
          "outputs; cost: cost-optimal decision on calibrated probabilities (as in comparison_table.md).", "",
          "| Model | macro-F1 | env interval | seed CI | macro PR-AUC | env interval | seed CI | cost | env interval | seed CI |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        md.append(f"| {r['name']} | " + " | ".join(
            f"{r[met]:.3f} | {r[met + '_env_lo']:.3f}–{r[met + '_env_hi']:.3f} | ± {r[met + '_seed_ci']:.3f}"
            for met in METRICS) + " |")
    md += ["", "## Paired differences (same resampled environments)", "",
           "Δ = model a − model b. For cost, a negative Δ means a is cheaper. 'a better' = share of resamples in "
           "which a is better.", "",
           "| a | b | metric | Δ | interval | a better |", "|---|---|---|---|---|---|"]
    for _, r in dt.iterrows():
        md.append(f"| {r.a} | {r.b} | {r.metric} | {r.delta:+.4f} | {r.lo:+.4f} to {r.hi:+.4f} | "
                  f"{100 * r.share_a_better:.1f} % |")
    (out / "env_bootstrap.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

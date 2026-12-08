"""Phase 2, milestone 2: majority, base-paper snapshot XGBoost, history-feature LR / XGBoost.

  python scripts/phase2_baselines.py            # 5 seeds, Optuna on the seed-0 validation split
  python scripts/phase2_baselines.py --quick    # smoke test: 1 seed, 3 trials, 20 % of the training rows

Test groups are fixed; each seed re-partitions train/val and reseeds the model. Hyper-parameters are
tuned once, on the seed-0 validation split, and reused for the other seeds (the number of boosting
rounds is re-chosen by early stopping on each seed's validation split).
Writes results/phase2/m2/ and caches features in results/phase2/cache/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase2.data import ROOT, load_phase2_config, load_raw, load_windows, select_samples
from phase2.features import context_features, drop_constant, history_features, ho_history_features, snapshot_features
from phase2.metrics import confusion, cost_matrix, evaluate, summarize
from phase2.splits import main_split
from phase2.tabular import Constant, as_matrix, fit_logreg, fit_xgb, tune_logreg, tune_xgb

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_ORDER = ["majority", "always_success", "snapshot_xgb", "snapshot_ids_xgb", "history_lr", "history_xgb"]
MODEL_LABEL = {"majority": "Majority class", "always_success": "Always SUCCESS",
               "snapshot_xgb": "Snapshot XGBoost (Sun et al. features)",
               "snapshot_ids_xgb": "Snapshot XGBoost + cell ids",
               "history_lr": "History features, logistic regression",
               "history_xgb": "History features, XGBoost"}
COLORS = {"snapshot_xgb": "#f47230", "history_lr": "#257de0", "history_xgb": "#00b894"}


def build_features(cfg, s, raw, W, C, cache):
    """Feature tables (cached on disk, keyed by sample)."""
    path = cache / "features_m2.parquet"
    if path.exists():
        f = pd.read_parquet(path)
        if len(f) == len(s) and (f.index == s.sample_key).all():
            return f
    snap = snapshot_features(W, C, s, with_cell_ids=True).add_prefix("snap__")
    hist = history_features(W, C, s, cfg).add_prefix("hist__")
    ho = ho_history_features(s, raw, cfg).add_prefix("hist__")
    ctx = context_features(s).add_prefix("ctx__")
    f = pd.concat([snap, hist, ho, ctx], axis=1)
    f.index = s.sample_key.to_numpy()
    f.to_parquet(path)
    return f


def feature_sets(f: pd.DataFrame) -> dict[str, list[str]]:
    ctx = [c for c in f.columns if c.startswith("ctx__")]
    snap = [c for c in f.columns if c.startswith("snap__") and not c.endswith("_BS")]
    return {"snapshot": snap + ctx,
            "snapshot_ids": snap + ["snap__connect_BS", "snap__target_BS"] + ctx,
            "history": [c for c in f.columns if c.startswith("hist__")] + ctx}


def latency_ms(fn, n: int) -> float:
    ts = []
    for i in range(n):
        t = time.perf_counter()
        fn(i)
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    a = ap.parse_args()
    cfg = load_phase2_config(a.config)
    classes = list(cfg.data.classes)
    k = len(classes)
    out = ROOT / cfg.output_dir / ("m2_quick" if a.quick else "m2")
    cache = ROOT / cfg.output_dir / "cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    mc = cfg.models
    xcfg = mc.xgb
    if a.quick:
        from phase2.data import load_phase2_config as _l
        cfg = _l(overrides={"models": {"xgb": {"n_trials": 3}}})
        mc, xcfg = cfg.models, cfg.models.xgb
    seeds = [0] if a.quick else list(range(int(cfg.metrics.n_seeds)))
    cost = cost_matrix(cfg, classes)
    merge = [classes.index(c) for c in cfg.data.merged_failure_classes]
    nb = int(cfg.ece_bins)

    t0 = time.time()
    raw = load_raw(cfg)
    s, _ = select_samples(raw, cfg)
    W, C = load_windows(s, dtype=np.float16)
    f = build_features(cfg, s, raw, W, C, cache)
    print(f"data + features {time.time() - t0:.0f} s; {len(s)} samples, {f.shape[1]} feature columns")
    sets = feature_sets(f)
    y = s.y.to_numpy()
    edges = list(mc.speed_class_edges_kmh)
    s["speed_class"] = pd.cut(s.speed_kmh, edges, right=False,
                              labels=[f"{lo}-{hi}" for lo, hi in zip(edges[:-1], edges[1:])]).astype(str)

    runs, tuned, cms, probs = [], {}, {}, {}
    for seed in seeds:
        sp = main_split(s, cfg, seed).to_numpy()
        tr, va, te = sp == "train", sp == "val", sp == "test"
        if a.quick:
            rng = np.random.default_rng(seed)
            tr = tr & (rng.random(len(tr)) < 0.2)
        models = {}
        models["majority"] = (Constant(k).fit(None, y[tr]), "snapshot")
        models["always_success"] = (Constant(k, cls=classes.index("SUCCESS")), "snapshot")
        for name, fs in (("snapshot_xgb", "snapshot"), ("snapshot_ids_xgb", "snapshot_ids"), ("history_xgb", "history")):
            cols = drop_constant(f.loc[tr, sets[fs]])
            Xtr, Xva = as_matrix(f.loc[tr, cols]), as_matrix(f.loc[va, cols])
            if name not in tuned:
                t = time.time()
                tuned[name] = tune_xgb(Xtr, y[tr], Xva, y[va], k, xcfg, seed)
                tuned[name]["tune_s"] = time.time() - t
                print(f"  tuned {name}: val macro-F1 {tuned[name]['val_macro_f1']:.3f} ({tuned[name]['tune_s']:.0f} s)")
            m = fit_xgb(Xtr, y[tr], Xva, y[va], k, tuned[name]["params"], xcfg, seed)
            models[name] = (m, cols)
        cols = drop_constant(f.loc[tr, sets["history"]])
        Xtr, Xva = as_matrix(f.loc[tr, cols]), as_matrix(f.loc[va, cols])
        if "history_lr" not in tuned:
            tuned["history_lr"] = tune_logreg(Xtr, y[tr], Xva, y[va], k, list(mc.logreg.C_grid),
                                              int(mc.logreg.max_iter), seed)
        models["history_lr"] = (fit_logreg(Xtr, y[tr], k, tuned["history_lr"]["C"], int(mc.logreg.max_iter), seed), cols)

        for name, (m, cols) in models.items():
            Xte = as_matrix(f.loc[te, cols if isinstance(cols, list) else sets[cols]])
            p = m.predict_proba(Xte)
            probs[(name, seed)] = p.astype(np.float32)
            yt = y[te]
            st = s[te]
            runs.append({"model": name, "seed": seed, "group": "all", **evaluate(yt, p, classes, cost, nb, merge)})
            for col in ("mechanism", "speed_class"):
                for g in sorted(st[col].unique()):
                    msk = (st[col] == g).to_numpy()
                    runs.append({"model": name, "seed": seed, "group": f"{col}={g}",
                                 **evaluate(yt[msk], p[msk], classes, cost, nb, merge)})
            if seed == seeds[0]:
                cms[name] = confusion(yt, p, k)
        print(f"seed {seed} done ({time.time() - t0:.0f} s)")

    # ---------------------------------------------------------------- latency (CPU, single sample)
    te_idx = np.flatnonzero(main_split(s, cfg, seeds[0]).to_numpy() == "test")[: int(mc.inference_timing_samples)]
    timing = []
    for name in MODEL_ORDER:
        if name in ("majority", "always_success"):
            continue
        m, cols = models[name]
        X1 = as_matrix(f.iloc[te_idx][cols])
        ms_model = latency_ms(lambda i: m.predict_proba(X1[i:i + 1]), len(te_idx))
        if name.startswith("history"):
            ms_feat = latency_ms(lambda i: history_features(W[te_idx[i]:te_idx[i] + 1], C[te_idx[i]:te_idx[i] + 1],
                                                            s.iloc[te_idx[i]:te_idx[i] + 1], cfg), len(te_idx))
        else:
            ms_feat = latency_ms(lambda i: snapshot_features(W[te_idx[i]:te_idx[i] + 1], C[te_idx[i]:te_idx[i] + 1],
                                                             s.iloc[te_idx[i]:te_idx[i] + 1]), len(te_idx))
        tb = time.perf_counter()
        m.predict_proba(as_matrix(f.iloc[np.flatnonzero(main_split(s, cfg, seeds[0]).to_numpy() == "test")][cols]))
        n_te = int((main_split(s, cfg, seeds[0]) == "test").sum())
        timing.append({"model": name, "features_ms_single": ms_feat, "model_ms_single": ms_model,
                       "model_us_per_sample_batched": (time.perf_counter() - tb) / n_te * 1e6})
    pd.DataFrame(timing).to_csv(out / "timing.csv", index=False)

    # ---------------------------------------------------------------- tables
    runs = pd.DataFrame(runs)
    runs.to_csv(out / "runs.csv", index=False)
    metric_cols = (["macro_f1", "balanced_acc", "macro_pr_auc", "ece", "cost_per_sample", "accuracy",
                    "macro_f1_3class"] + [f"recall_{c}" for c in classes] + [f"precision_{c}" for c in classes]
                   + [f"f1_{c}" for c in classes] + [f"pr_auc_{c}" for c in classes])
    summ = summarize(runs, ["model", "group"], metric_cols, float(cfg.metrics.ci_level))
    summ.to_csv(out / "summary_all_groups.csv", index=False)
    main_t = summ[summ.group == "all"].set_index("model").loc[MODEL_ORDER]
    main_t.to_csv(out / "main_table.csv")
    show = ["macro_f1", "balanced_acc", "macro_pr_auc", "recall_PING_PONG", "recall_TOO_EARLY", "recall_TOO_LATE",
            "recall_WRONG_CELL", "recall_SUCCESS", "ece", "cost_per_sample", "accuracy", "macro_f1_3class"]
    fmt = lambda r, m: f"{r[m]:.3f} ± {r[m + '_ci']:.3f}" if np.isfinite(r[m + "_ci"]) else f"{r[m]:.3f}"
    lines = ["| model | " + " | ".join(show) + " |", "|---|" + "---|" * len(show)]
    for name, r in main_t.iterrows():
        lines.append(f"| {MODEL_LABEL[name]} | " + " | ".join(fmt(r, m) for m in show) + " |")
    lines.append(f"\nTest split, mean ± {cfg.metrics.ci_level:.0%} CI over {len(seeds)} seeds. "
                 f"n_test = {int((main_split(s, cfg, seeds[0]) == 'test').sum())}.")
    (out / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bk = summ[summ.group != "all"].pivot_table(index="group", columns="model", values="macro_f1")[
        [m for m in MODEL_ORDER if m not in ("majority", "always_success")]]
    bk.to_csv(out / "breakdown_macro_f1.csv")
    (out / "tuned_hyperparameters.json").write_text(json.dumps(tuned, indent=2, default=float))
    np.savez_compressed(cache / ("test_probs_m2_quick.npz" if a.quick else "test_probs_m2.npz"),
                        **{f"{m}__{sd}": p for (m, sd), p in probs.items()})

    # ---------------------------------------------------------------- figures
    plot_models = ["snapshot_xgb", "history_lr", "history_xgb"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(k)
    w = 0.26
    for ax, met, title in ((axs[0], "recall", "Recall per class"), (axs[1], "f1", "F1 per class")):
        for i, mname in enumerate(plot_models):
            r = main_t.loc[mname]
            mu = [r[f"{met}_{c}"] for c in classes]
            ci = [r[f"{met}_{c}_ci"] for c in classes]
            ax.bar(x + (i - 1) * w, mu, w - 0.03, yerr=None if a.quick else ci, color=COLORS[mname],
                   label=MODEL_LABEL[mname], capsize=2, error_kw={"elinewidth": 1, "ecolor": INK2})
        ax.set_xticks(x, classes, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(title + " (test)", loc="left", fontsize=10, color=INK)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "per_class.png", dpi=130)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, mname in zip(axs, plot_models):
        cm = cms[mname]
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.6 else INK)
        ax.set_xticks(range(k), classes, rotation=30, fontsize=7)
        ax.set_yticks(range(k), classes, fontsize=7)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        ax.set_title(MODEL_LABEL[mname] + f" (seed {seeds[0]}, row-normalised)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=130)

    pd.set_option("display.width", 250)
    print("\n".join(lines))
    print(pd.DataFrame(timing).round(3).to_string(index=False))
    print(bk.round(3).to_string())


if __name__ == "__main__":
    main()

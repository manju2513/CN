"""Phase 2, milestone 3 report: sequence models vs tabular models, imbalance handling, calibration.

Reads results/phase2/cache/{seq_runs,xgb_runs}; fits calibrators on each run's validation outputs; scores
the test split. Model selection ("best") uses validation macro-F1 only.
Writes results/phase2/m3/.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score

from phase2.calibration import bayes_decision, fit, to_logits
from phase2.data import ROOT, load_phase2_config, load_raw, select_samples
from phase2.metrics import cost_matrix, evaluate, reliability, summarize

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"snapshot_xgb_weighted": "Snapshot XGBoost (Sun et al. features)",
         "history_xgb_weighted": "History-feature XGBoost",
         "history_xgb_smote": "History-feature XGBoost, SMOTE",
         "history_xgb_none": "History-feature XGBoost, no re-balancing",
         "gru": "GRU", "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer"}
MAIN = ["snapshot_xgb_weighted", "history_xgb_weighted", "gru", "lstm", "tcn", "transformer"]


def label(m: str) -> str:
    if m in LABEL:
        return LABEL[m]
    arch, tag = m.split("__")
    return f"{LABEL.get(arch, arch)}, {tag.replace('_', ' ')} loss"


def load_runs(cfg):
    cache = ROOT / cfg.output_dir / "cache"
    runs = []
    for p in sorted((cache / "seq_runs").glob("*_s[0-9].npz")):
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        tag = p.name.split("_")[0]
        if tag not in ("wce", "focal"):                    # M4 ablation / generalisation runs
            continue
        name = meta["arch"] if tag == "wce" else f"{meta['arch']}__{tag}"
        runs.append({"model": name, "seed": meta["seed"], "zv": z["val_logits"], "zt": z["test_logits"],
                     "iv": z["val_idx"], "it": z["test_idx"], "meta": meta})
    for p in sorted((cache / "xgb_runs").glob("*_s[0-9].npz")):
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        runs.append({"model": meta["variant"], "seed": meta["seed"], "zv": to_logits(z["val_proba"]),
                     "zt": to_logits(z["test_proba"]), "iv": z["val_idx"], "it": z["test_idx"], "meta": meta})
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    classes = list(cfg.data.classes)
    k = len(classes)
    out = ROOT / cfg.output_dir / "m3"
    out.mkdir(parents=True, exist_ok=True)
    cost = cost_matrix(cfg, classes)
    nb = int(cfg.calibration.reliability_bins)
    merge = [classes.index(c) for c in cfg.data.merged_failure_classes]
    s, _ = select_samples(load_raw(cfg), cfg)
    y = s.y.to_numpy()
    edges = list(cfg.models.speed_class_edges_kmh)
    s["speed_class"] = pd.cut(s.speed_kmh, edges, right=False,
                              labels=[f"{lo}-{hi}" for lo, hi in zip(edges[:-1], edges[1:])]).astype(str)
    runs = load_runs(cfg)

    rows, cal_store = [], {}
    for r in runs:
        yv, yt = y[r["iv"]], y[r["it"]]
        val_f1 = f1_score(yv, r["zv"].argmax(1), average="macro")
        for method in ["none"] + list(cfg.calibration.methods):
            cal = fit(method, r["zv"], yv)
            p = cal(r["zt"])
            met = evaluate(yt, p, classes, cost, nb, merge)
            dec = bayes_decision(p, cost)
            met["cost_bayes"] = float(cost[yt, dec].mean())
            met["macro_f1_bayes"] = f1_score(yt, dec, average="macro")
            base = {"model": r["model"], "seed": r["seed"], "calibration": method, "val_macro_f1": val_f1,
                    "latency_ms": r["meta"].get("latency_ms_single", np.nan)}
            rows.append({**base, "group": "all", **met})
            if method in ("none", "bias_temperature"):
                st = s.iloc[r["it"]]
                for col in ("mechanism", "speed_class"):
                    for g in sorted(st[col].unique()):
                        msk = (st[col] == g).to_numpy()
                        rows.append({**base, "group": f"{col}={g}", **evaluate(yt[msk], p[msk], classes, cost, nb, merge)})
            cal_store[(r["model"], r["seed"], method)] = (cal, p, yt)
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    metrics = (["macro_f1", "balanced_acc", "macro_pr_auc", "ece", "nll", "cost_per_sample", "cost_bayes",
                "macro_f1_bayes", "macro_f1_3class", "accuracy", "val_macro_f1", "latency_ms"]
               + [f"{m}_{c}" for m in ("recall", "precision", "f1", "pr_auc") for c in classes])
    summ = summarize(df, ["model", "calibration", "group"], metrics, float(cfg.metrics.ci_level))
    summ.to_csv(out / "summary_all.csv", index=False)
    allg = summ[summ.group == "all"]
    raw = allg[allg.calibration == "none"].set_index("model")
    bt = allg[allg.calibration == "bias_temperature"].set_index("model")
    ts = allg[allg.calibration == "temperature"].set_index("model")
    fmt = lambda t, m, mm: f"{t.loc[m, mm]:.3f} ± {t.loc[m, mm + '_ci']:.3f}"

    # best model = highest mean VALIDATION macro-F1 among the main candidates
    cand = [m for m in MAIN if m in raw.index]
    best = max(cand, key=lambda m: raw.loc[m, "val_macro_f1"])
    lines = ["## Main comparison (test; classification metrics from the uncalibrated argmax)", "",
             "| Model | val macro-F1 | macro-F1 | balanced acc | macro PR-AUC | PP recall | TE recall | TL recall | WC recall | cost (argmax) | cost (calibrated, Bayes) | ECE raw → calibrated | latency ms |",
             "|---|" + "---|" * 12]
    for m in cand:
        lines.append(f"| {label(m)}{' **(best on val)**' if m == best else ''} | {raw.loc[m, 'val_macro_f1']:.3f} | "
                     + " | ".join(fmt(raw, m, x) for x in ("macro_f1", "balanced_acc", "macro_pr_auc",
                                                          "recall_PING_PONG", "recall_TOO_EARLY", "recall_TOO_LATE",
                                                          "recall_WRONG_CELL", "cost_per_sample"))
                     + f" | {fmt(bt, m, 'cost_bayes')} | {raw.loc[m, 'ece']:.3f} → {bt.loc[m, 'ece']:.3f}"
                     + f" | {raw.loc[m, 'latency_ms']:.2f} |")
    imb = [m for m in raw.index if m.startswith("history_xgb") or "__" in m or m == best]
    lines += ["", "## Imbalance handling (test, uncalibrated argmax)", "",
              "| Model | macro-F1 | balanced acc | macro PR-AUC | PP recall | TE recall | WC recall | NLL |", "|---|" + "---|" * 7]
    for m in sorted(set(imb), key=lambda v: (v.split("__")[0], v)):
        lines.append(f"| {label(m)} | " + " | ".join(fmt(raw, m, x) for x in ("macro_f1", "balanced_acc", "macro_pr_auc",
                     "recall_PING_PONG", "recall_TOO_EARLY", "recall_WRONG_CELL", "nll")) + " |")
    lines += ["", "## Calibration (test; calibrators fitted on validation)", "",
              "| Model | ECE raw | ECE temperature | ECE bias+temperature | NLL raw | NLL temperature | NLL bias+temperature |",
              "|---|" + "---|" * 6]
    for m in raw.index:
        lines.append(f"| {label(m)} | {raw.loc[m, 'ece']:.3f} | {ts.loc[m, 'ece']:.3f} | {bt.loc[m, 'ece']:.3f} | "
                     f"{raw.loc[m, 'nll']:.3f} | {ts.loc[m, 'nll']:.3f} | {bt.loc[m, 'nll']:.3f} |")
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    raw.to_csv(out / "main_table_raw.csv")
    bt.to_csv(out / "main_table_bias_temperature.csv")
    summ[(summ.group != "all") & (summ.calibration == "none")].pivot_table(
        index="group", columns="model", values="macro_f1").to_csv(out / "breakdown_macro_f1.csv")

    # ------------------------------------------------------------- reliability plots (seed 0)
    show = [m for m in ("snapshot_xgb_weighted", "history_xgb_weighted", best) if (m, 0, "none") in cal_store]
    show = list(dict.fromkeys(show))
    fig, axs = plt.subplots(1, len(show), figsize=(4.6 * len(show), 4.4), squeeze=False)
    for ax, m in zip(axs[0], show):
        for method, color, name in (("none", "#f47230", "uncalibrated"), ("temperature", "#257de0", "temperature"),
                                    ("bias_temperature", "#00b894", "bias + temperature")):
            _, p, yt = cal_store[(m, 0, method)]
            rel = reliability(yt, p, nb)
            ax.plot(rel.confidence, rel.accuracy, "o-", ms=4, lw=2, color=color,
                    label=f"{name} (ECE {evaluate(yt, p, classes, cost, nb)['ece']:.3f})")
        ax.plot([0, 1], [0, 1], "--", color=INK2, lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("predicted probability of the top class", fontsize=8)
        ax.set_ylabel("observed accuracy", fontsize=8)
        ax.set_title(label(m), loc="left", fontsize=9, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "reliability_top_label.png", dpi=130)

    fig, axs = plt.subplots(1, k, figsize=(3.4 * k, 3.4))
    for ax, (ci, c) in zip(axs, enumerate(classes)):
        for method, color, name in (("none", "#f47230", "uncalibrated"), ("bias_temperature", "#00b894", "bias + temperature")):
            _, p, yt = cal_store[(best, 0, method)]
            q = p[:, ci]
            bins = np.quantile(q, np.linspace(0, 1, 11))
            idx = np.clip(np.searchsorted(bins, q, side="right") - 1, 0, 9)
            g = pd.DataFrame({"b": idx, "q": q, "o": (yt == ci)}).groupby("b").mean()
            ax.plot(g.q, g.o, "o-", ms=3, lw=1.8, color=color, label=name)
        lim = max(0.05, float(g.q.max()) * 1.1)
        ax.plot([0, 1], [0, 1], "--", color=INK2, lw=1)
        ax.set_xlim(0, min(1, lim))
        ax.set_ylim(0, min(1, lim))
        ax.set_title(c, loc="left", fontsize=9)
        ax.set_xlabel("predicted P(class)", fontsize=7)
        ax.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel("observed frequency", fontsize=8)
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{label(best)}: per-class reliability (seed 0, test, 10 equal-count bins)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "reliability_per_class.png", dpi=130)

    # ------------------------------------------------------------- per-class bars
    seq_best = max((m for m in ("gru", "lstm", "tcn", "transformer") if m in raw.index),
                   key=lambda m: raw.loc[m, "val_macro_f1"], default=None)
    bars = [m for m in ("snapshot_xgb_weighted", "history_xgb_weighted", seq_best, best) if m in raw.index]
    bars = list(dict.fromkeys(bars))
    colors = ["#f47230", "#257de0", "#00b894"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(k)
    w = 0.8 / len(bars)
    for ax, met in zip(axs, ("recall", "pr_auc")):
        for i, m in enumerate(bars):
            ax.bar(x + (i - (len(bars) - 1) / 2) * w, [raw.loc[m, f"{met}_{c}"] for c in classes], w - 0.03,
                   yerr=[raw.loc[m, f"{met}_{c}_ci"] for c in classes], color=colors[i], label=label(m), capsize=2,
                   error_kw={"elinewidth": 1, "ecolor": INK2})
        ax.set_xticks(x, classes, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title({"recall": "Recall per class", "pr_auc": "PR-AUC per class"}[met] + " (test, mean ± 95 % CI)",
                     loc="left", fontsize=10)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "per_class.png", dpi=130)
    (out / "best_model.json").write_text(json.dumps({"model": best, "selected_by": "mean validation macro-F1",
                                                     "val_macro_f1": raw.loc[best, "val_macro_f1"]}, indent=2))
    print("\n".join(lines).encode("ascii", "replace").decode())   # Windows console is cp1252


if __name__ == "__main__":
    main()

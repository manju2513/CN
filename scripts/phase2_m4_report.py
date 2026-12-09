"""Phase 2, milestone 4 report: ablations, generalisation, lead time, final comparison deliverables.

Reads results/phase2/cache/{ablation_runs, gen_runs, seq_runs, xgb_runs}. Every run is calibrated on its own
validation outputs (bias + temperature); classification metrics use the uncalibrated argmax (as in M2/M3),
cost uses the calibrated Bayes decision. Writes results/phase2/ (top-level deliverables) and results/phase2/m4/.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax

from phase2.calibration import bayes_decision, fit, to_logits
from phase2.data import ROOT, load_phase2_config, load_raw, select_samples
from phase2.metrics import confusion, cost_matrix, evaluate, reliability, summarize
from phase2.splits import generalization_splits, main_split

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_SNAP, C_HIST, C_SEQ = "#f47230", "#257de0", "#00b894"
ABL_LABEL = {"full": "Full (2 s window, K = 4, L1 + L3, speed/heading, mechanism parameters)",
             "window_0.2": "Window 0.2 s", "window_0.5": "Window 0.5 s", "window_1.0": "Window 1 s",
             "l1_only": "L1 RSRP only (no L3)", "l3_only": "L3 RSRP only (no L1)", "k1": "K = 1 neighbour",
             "k2": "K = 2 neighbours", "no_speed_heading": "Without speed / heading",
             "no_mech_params": "Without mechanism parameters"}
METRICS = ["macro_f1", "balanced_acc", "macro_pr_auc", "cost_bayes", "ece_cal", "nll_cal", "macro_f1_3class",
           "accuracy"]


def load_run(path, kind):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    if kind == "seq":
        return z["val_logits"], z["test_logits"], z["val_idx"], z["test_idx"], meta
    return to_logits(z["val_proba"]), to_logits(z["test_proba"]), z["val_idx"], z["test_idx"], meta


def score(zv, zt, yv, yt, classes, cost, nb, merge, rows_mask=None):
    """Metrics on the test rows (optionally a subset) for one run; calibrator fitted on all of its val rows."""
    cal = fit("bias_temperature", zv, yv)
    if rows_mask is not None:
        zt, yt = zt[rows_mask], yt[rows_mask]
    raw = softmax(zt, axis=1)
    p = cal(zt)
    m = evaluate(yt, raw, classes, cost, nb, merge)
    mc = evaluate(yt, p, classes, cost, nb)
    m["ece_cal"], m["nll_cal"] = mc["ece"], mc["nll"]
    m["cost_bayes"] = float(cost[yt, bayes_decision(p, cost)].mean())
    return m, raw, p


def fmt(t, m, col):
    return f"{t.loc[m, col]:.3f} ± {t.loc[m, col + '_ci']:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    classes = list(cfg.data.classes)
    k = len(classes)
    cost = cost_matrix(cfg, classes)
    nb = int(cfg.ece_bins)
    merge = [classes.index(c) for c in cfg.data.merged_failure_classes]
    level = float(cfg.metrics.ci_level)
    base = ROOT / cfg.output_dir
    out = base / "m4"
    out.mkdir(parents=True, exist_ok=True)
    cache = base / "cache"
    raw_events = load_raw(cfg)
    s, _ = select_samples(raw_events, cfg)
    y = s.y.to_numpy()
    seeds = range(int(cfg.metrics.n_seeds))

    # ================================================================ ablations
    rows = []
    for p in sorted((cache / "ablation_runs").glob("*_s[0-9].npz")):
        zv, zt, iv, it, meta = load_run(p, "xgb")
        m, _, _ = score(zv, zt, y[iv], y[it], classes, cost, nb, merge)
        rows.append({"model": "history_xgb", "variant": meta["variant"], "seed": meta["seed"],
                     "n_features": meta["n_features"], **m})
    for p in sorted((cache / "seq_runs").glob("*_gru_s[0-9].npz")):
        tag = p.name.split("_")[0]
        if tag not in ("wce", "w0.2", "w0.5", "w1.0"):
            continue
        zv, zt, iv, it, meta = load_run(p, "seq")
        m, _, _ = score(zv, zt, y[iv], y[it], classes, cost, nb, merge)
        rows.append({"model": "gru", "variant": "full" if tag == "wce" else f"window_{tag[1:]}",
                     "seed": meta["seed"], "n_features": np.nan, **m})
    abl = pd.DataFrame(rows)
    abl.to_csv(out / "ablation_runs.csv", index=False)
    asum = summarize(abl, ["model", "variant"], METRICS + ["n_features"], level)
    asum.to_csv(out / "ablation_summary.csv", index=False)
    hx = asum[asum.model == "history_xgb"].set_index("variant")
    full_f1 = hx.loc["full", "macro_f1"]
    lines = ["## Ablations: history-feature XGBoost (test, mean ± 95 % CI over 5 seeds)", "",
             "| Variant | features | macro-F1 | Δ macro-F1 | macro PR-AUC | cost (calibrated, Bayes) | ECE (calibrated) |",
             "|---|---|---|---|---|---|---|"]
    for v in ABL_LABEL:
        if v in hx.index:
            lines.append(f"| {ABL_LABEL[v]} | {hx.loc[v, 'n_features']:.0f} | {fmt(hx, v, 'macro_f1')} | "
                         f"{hx.loc[v, 'macro_f1'] - full_f1:+.3f} | {fmt(hx, v, 'macro_pr_auc')} | "
                         f"{fmt(hx, v, 'cost_bayes')} | {hx.loc[v, 'ece_cal']:.3f} |")
    gr = asum[asum.model == "gru"].set_index("variant")
    if len(gr):
        lines += ["", "## Window length, GRU on the raw window (test)", "",
                  "| Window | macro-F1 | macro PR-AUC | cost (calibrated, Bayes) |", "|---|---|---|---|"]
        for v in ("window_0.2", "window_0.5", "window_1.0", "full"):
            if v in gr.index:
                lines.append(f"| {'2 s' if v == 'full' else v.split('_')[1] + ' s'} | {fmt(gr, v, 'macro_f1')} | "
                             f"{fmt(gr, v, 'macro_pr_auc')} | {fmt(gr, v, 'cost_bayes')} |")
    abl_md = lines

    # window-length plot
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    wl = {"window_0.2": 0.2, "window_0.5": 0.5, "window_1.0": 1.0, "full": 2.0}
    snap_ref = None
    xr = cache / "xgb_runs"
    srows = []
    for p in sorted(xr.glob("snapshot_xgb_weighted_s[0-9].npz")):
        zv, zt, iv, it, meta = load_run(p, "xgb")
        srows.append(score(zv, zt, y[iv], y[it], classes, cost, nb, merge)[0])
    if srows:
        snap_ref = pd.DataFrame(srows).mean()
    for ax, met, title in ((axs[0], "macro_f1", "macro-F1"), (axs[1], "macro_pr_auc", "macro PR-AUC")):
        for model, color, name in (("history_xgb", C_HIST, "History-feature XGBoost"), ("gru", C_SEQ, "GRU")):
            g = asum[(asum.model == model) & asum.variant.isin(wl)].copy()
            if not len(g):
                continue
            g["w"] = g.variant.map(wl)
            g = g.sort_values("w")
            ax.errorbar(g.w, g[met], yerr=g[met + "_ci"], marker="o", ms=5, lw=2, color=color, capsize=3, label=name)
        if snap_ref is not None:
            ax.axhline(snap_ref[met], color=C_SNAP, lw=1.5, ls="--", label="Snapshot XGBoost (one instant)")
        ax.set_xscale("log")
        ax.set_xticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("history window (s)", fontsize=8)
        ax.set_title(f"{title} vs window length (test, mean ± 95 % CI)", loc="left", fontsize=9)
        ax.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(base / "window_ablation.png", dpi=130)

    # ================================================================ generalisation
    rows = []
    cond = {"unseen_speed": s.speed_kmh.isin(cfg.split.generalization.unseen_speed.test_kmh),
            "density": s.isd_m.isin(cfg.split.generalization.density.test_isd_m),
            "mechanism": s.mechanism.isin(cfg.split.generalization.mechanism.test)}
    indist = {"snapshot_xgb": (xr, "snapshot_xgb_weighted_s{}.npz", "xgb"),
              "history_xgb": (cache / "ablation_runs", "full_s{}.npz", "xgb"),
              "gru": (cache / "seq_runs", "wce_gru_s{}.npz", "seq")}
    for split, cm in cond.items():
        cm = cm.to_numpy()
        for model, (d, pat, kind) in indist.items():
            gen_pat = (cache / "gen_runs", f"{split}_{model}_s{{}}.npz", "xgb") if model != "gru" else \
                (cache / "seq_runs", f"gen{split}_gru_s{{}}.npz", "seq")
            for seed in seeds:
                pi, pg = d / pat.format(seed), gen_pat[0] / gen_pat[1].format(seed)
                if not (pi.exists() and pg.exists()):
                    continue
                zv, zt, iv, it, _ = load_run(pi, kind)
                gv, gt, giv, git, _ = load_run(pg, gen_pat[2])
                common = np.intersect1d(it[cm[it]], git)          # main-test rows of the held-out condition
                mi, _, _ = score(zv, zt, y[iv], y[it], classes, cost, nb, merge, np.isin(it, common))
                mg, _, _ = score(gv, gt, y[giv], y[git], classes, cost, nb, merge, np.isin(git, common))
                mf, _, _ = score(gv, gt, y[giv], y[git], classes, cost, nb, merge)
                for setting, m, n in (("in_distribution", mi, len(common)), ("held_out", mg, len(common)),
                                      ("held_out_all_rows", mf, len(git))):
                    rows.append({"split": split, "model": model, "setting": setting, "seed": seed, "n_test": n, **m})
    gen = pd.DataFrame(rows)
    gen_md = []
    if len(gen):
        gen.to_csv(out / "generalization_runs.csv", index=False)
        gsum = summarize(gen, ["split", "model", "setting"], METRICS + ["n_test"], level)
        gsum.to_csv(base / "generalization_table.csv", index=False)
        names = {"unseen_speed": "Speed 3/30/60 → 120 km/h", "density": "ISD 150 → 100/200 m",
                 "mechanism": "A3 → CHO/LTM"}
        mnames = {"snapshot_xgb": "Snapshot XGBoost", "history_xgb": "History-feature XGBoost", "gru": "GRU"}
        gen_md = ["## Generalisation (test rows of the held-out condition; mean ± 95 % CI)", "",
                  "In-distribution: trained on all conditions (main split). Held out: trained without the condition. "
                  "Both scored on the same rows (main-split test environments of the held-out condition); "
                  "'all rows' scores the held-out model on every held-out environment.", "",
                  "| Split | Model | macro-F1 in-dist | macro-F1 held out | Δ | macro-F1 held out (all rows) | "
                  "PR-AUC in-dist | PR-AUC held out | cost in-dist | cost held out | n (same rows / all) |",
                  "|---|" + "---|" * 10]
        for split in cond:
            for model in mnames:
                g = gsum[(gsum.split == split) & (gsum.model == model)].set_index("setting")
                if not {"in_distribution", "held_out", "held_out_all_rows"} <= set(g.index):
                    continue
                d = g.loc["held_out", "macro_f1"] - g.loc["in_distribution", "macro_f1"]
                gen_md.append(f"| {names[split]} | {mnames[model]} | {fmt(g, 'in_distribution', 'macro_f1')} | "
                              f"{fmt(g, 'held_out', 'macro_f1')} | {d:+.3f} | {fmt(g, 'held_out_all_rows', 'macro_f1')} | "
                              f"{g.loc['in_distribution', 'macro_pr_auc']:.3f} | {g.loc['held_out', 'macro_pr_auc']:.3f} | "
                              f"{g.loc['in_distribution', 'cost_bayes']:.3f} | {g.loc['held_out', 'cost_bayes']:.3f} | "
                              f"{g.loc['held_out', 'n_test']:.0f} / {g.loc['held_out_all_rows', 'n_test']:.0f} |")
        (base / "generalization_table.md").write_text("\n".join(gen_md) + "\n", encoding="utf-8")

    # ================================================================ final comparison (top level)
    # Constant baselines, from the training-split class mix: the majority class (named after the class it
    # actually predicts), and the single class with the lowest expected cost under the cost matrix.
    prior0 = np.bincount(y[main_split(s, cfg, 0).to_numpy() == "train"], minlength=k)
    cand = {"majority": None, "best_constant": None, "snapshot_xgb": (xr, "snapshot_xgb_weighted_s{}.npz", "xgb"),
            "history_xgb_m2": (xr, "history_xgb_weighted_s{}.npz", "xgb"),
            "history_xgb": (cache / "ablation_runs", "full_s{}.npz", "xgb"),
            "history_xgb_unweighted": (xr, "history_xgb_none_s{}.npz", "xgb"),
            "history_xgb_full_unweighted": (xr, "history_xgb_full_none_s{}.npz", "xgb"),
            "history_xgb_origin": (xr, "history_xgb_full_origin_balanced_s{}.npz", "xgb"),
            "history_xgb_origin_unweighted": (xr, "history_xgb_full_origin_none_s{}.npz", "xgb"),
            "history_xgb_smote": (xr, "history_xgb_smote_s{}.npz", "xgb"),
            **{a: (cache / "seq_runs", f"wce_{a}_s{{}}.npz", "seq") for a in ("gru", "lstm", "tcn", "transformer")},
            "gru_focal": (cache / "seq_runs", "focal_gru_s{}.npz", "seq")}
    names = {"majority": f"Majority class (always {classes[prior0.argmax()]})",
             "best_constant": f"Lowest-cost constant (always {classes[(prior0 @ cost).argmin()]})",
             "snapshot_xgb": "Snapshot XGBoost (Sun et al. replica)",
             "history_xgb_m2": "History-feature XGBoost, M2 (no speed/heading)",
             "history_xgb": "History-feature XGBoost, class weights (M4 final)",
             "history_xgb_unweighted": "History-feature XGBoost, no re-balancing (M2 features)",
             "history_xgb_full_unweighted": "History-feature XGBoost, no re-balancing (shipped)",
             "history_xgb_origin": "History-feature XGBoost, class weights + LTM attempt origin",
             "history_xgb_origin_unweighted": "History-feature XGBoost, no re-balancing + LTM attempt origin",
             "history_xgb_smote": "History-feature XGBoost, SMOTE", "gru": "GRU", "lstm": "LSTM", "tcn": "TCN",
             "transformer": "Transformer", "gru_focal": "GRU, focal loss"}
    rows, store = [], {}
    for model, spec in cand.items():
        for seed in seeds:
            if spec is None:
                sp = main_split(s, cfg, seed).to_numpy()
                it = np.flatnonzero(sp == "test")
                pr = np.zeros((len(it), k))
                prior = np.bincount(y[sp == "train"], minlength=k)
                pr[:, prior.argmax() if model == "majority" else (prior @ cost).argmin()] = 1
                m = evaluate(y[it], pr, classes, cost, nb, merge)
                m.update(ece_cal=m["ece"], nll_cal=m["nll"], cost_bayes=m["cost_per_sample"])
                rows.append({"model": model, "seed": seed, **m})
                continue
            p = spec[0] / spec[1].format(seed)
            if not p.exists():
                continue
            zv, zt, iv, it, meta = load_run(p, spec[2])
            m, raw, cal = score(zv, zt, y[iv], y[it], classes, cost, nb, merge)
            rows.append({"model": model, "seed": seed, **m})
            store[(model, seed)] = (raw, cal, it)
    comp = pd.DataFrame(rows)
    met = METRICS + ["cost_per_sample"] + [f"{a}_{c}" for a in ("recall", "precision", "f1", "pr_auc") for c in classes]
    csum = summarize(comp, ["model"], met, level).set_index("model")
    csum.insert(0, "name", [names[m] for m in csum.index])
    csum.to_csv(base / "comparison_table.csv")
    md = ["# Task A: failure-type prediction at the handover decision (test split)", "",
          "Mean ± 95 % CI over 5 seeds (training repetitions; the test environments are fixed). Macro-F1, balanced "
          "accuracy and recalls: uncalibrated argmax. Cost: expected-cost decision on calibrated probabilities "
          "(bias + temperature on validation). n_test = " + f"{len(store[next(iter(store))][2]) if store else 0}.", "",
          "| Model | macro-F1 | balanced acc | macro PR-AUC | 3-class macro-F1 | TL recall | TE recall | WC recall | PP recall | cost | ECE (cal.) |",
          "|---|" + "---|" * 10]
    for m in csum.index:
        md.append(f"| {csum.loc[m, 'name']} | " + " | ".join(fmt(csum, m, c) for c in (
            "macro_f1", "balanced_acc", "macro_pr_auc", "macro_f1_3class", "recall_TOO_LATE", "recall_TOO_EARLY",
            "recall_WRONG_CELL", "recall_PING_PONG", "cost_bayes")) + f" | {csum.loc[m, 'ece_cal']:.3f} |")
    (base / "comparison_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # per-class bars
    bars = [("snapshot_xgb", C_SNAP), ("history_xgb", C_HIST), ("gru", C_SEQ)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(k)
    w = 0.8 / len(bars)
    for ax, a, title in ((axs[0], "f1", "F1 per class"), (axs[1], "pr_auc", "PR-AUC per class")):
        for i, (m, color) in enumerate(bars):
            if m not in csum.index:
                continue
            ax.bar(x + (i - (len(bars) - 1) / 2) * w, [csum.loc[m, f"{a}_{c}"] for c in classes], w - 0.03,
                   yerr=[csum.loc[m, f"{a}_{c}_ci"] for c in classes], color=color, label=names[m], capsize=2,
                   error_kw={"elinewidth": 1, "ecolor": INK2})
        ax.set_xticks(x, classes, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(f"{title} (test, mean ± 95 % CI)", loc="left", fontsize=10)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(base / "per_class.png", dpi=130)

    # confusion matrices (seed 0, row-normalised)
    show = [m for m, _ in bars if (m, 0) in store]
    fig, axs = plt.subplots(1, len(show), figsize=(4.4 * len(show), 4.2), squeeze=False)
    for ax, m in zip(axs[0], show):
        raw, _, it = store[(m, 0)]
        c = confusion(y[it], raw, k).astype(float)
        c = c / c.sum(1, keepdims=True)
        ax.imshow(c, cmap="Blues", vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if c[i, j] > 0.55 else INK)
        short = {"SUCCESS": "SUCC", "PING_PONG": "PP", "TOO_LATE": "TL", "TOO_EARLY": "TE", "WRONG_CELL": "WC"}
        ax.set_xticks(range(k), [short.get(c_, c_) for c_ in classes], fontsize=7)
        ax.set_yticks(range(k), [short.get(c_, c_) for c_ in classes], fontsize=7)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        ax.set_title(names[m], loc="left", fontsize=9)
    fig.suptitle("Confusion matrices (seed 0, test, rows normalised, argmax)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(base / "confusion_matrices.png", dpi=130)

    # reliability (final model, seed 0)
    if ("history_xgb", 0) in store:
        raw, cal, it = store[("history_xgb", 0)]
        fig, ax = plt.subplots(figsize=(4.6, 4.4))
        for p, color, name in ((raw, C_SNAP, "uncalibrated"), (cal, C_HIST, "bias + temperature")):
            rel = reliability(y[it], p, nb)
            ax.plot(rel.confidence, rel.accuracy, "o-", ms=4, lw=2, color=color,
                    label=f"{name} (ECE {evaluate(y[it], p, classes, cost, nb)['ece']:.3f})")
        ax.plot([0, 1], [0, 1], "--", color=INK2, lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("predicted probability of the top class", fontsize=8)
        ax.set_ylabel("observed accuracy", fontsize=8)
        ax.set_title("History-feature XGBoost (final), seed 0, test", loc="left", fontsize=9)
        ax.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        fig.tight_layout()
        fig.savefig(base / "reliability.png", dpi=130)

    # ================================================================ lead time
    ev = raw_events
    key = ev.source + ":" + ev.episode_id.astype(str) + ":" + ev.ue.astype(str)
    rlf_t = {g: np.sort(d.t_s.to_numpy()) for g, d in ev[ev.event == "RLF"].groupby(key[ev.event == "RLF"])}
    exe = ev[ev.event == "HO_EXEC"]
    exe_key = exe.source + ":" + exe.episode_id.astype(str) + ":" + exe.ue.astype(str)
    exe_t = {g: np.sort(d.t_s.to_numpy()) for g, d in exe.groupby(exe_key)}
    exec_of = dict(zip(exe.source + ":" + exe.episode_id.astype(str) + ":" + exe.attempt_id.astype(str), exe.t_s))
    sk = (s.source + ":" + s.episode_id.astype(str) + ":" + s.ue.astype(str)).to_numpy()
    ak = (s.source + ":" + s.episode_id.astype(str) + ":" + s.attempt_id.astype(str)).to_numpy()
    t = s.t_s.to_numpy()
    lead = np.full(len(s), np.nan)
    basis = np.full(len(s), "", dtype=object)
    T_store = 1.0 + 1e-6
    for i in np.flatnonzero(s.y_label.isin(["TOO_LATE", "TOO_EARLY", "WRONG_CELL", "PING_PONG"]).to_numpy()):
        lab = s.y_label.iat[i]
        r = rlf_t.get(sk[i], np.array([]))
        nr = r[np.searchsorted(r, t[i] + 1e-9)] if np.searchsorted(r, t[i] + 1e-9) < len(r) else np.nan
        xe = exec_of.get(ak[i], np.nan)
        if lab == "TOO_LATE":
            lead[i], basis[i] = nr - t[i], "RLF"
        elif lab in ("TOO_EARLY", "WRONG_CELL"):
            if np.isfinite(xe) and np.isfinite(nr) and xe <= nr <= xe + T_store:
                lead[i], basis[i] = nr - t[i], "RLF after handover"
            elif np.isfinite(xe):
                lead[i], basis[i] = xe - t[i], "handover execution (HOF; lower bound)"
        else:                                                      # ping-pong: the return handover
            e = exe_t.get(sk[i], np.array([]))
            if np.isfinite(xe):
                j = np.searchsorted(e, xe + 1e-9)
                if j < len(e):
                    lead[i], basis[i] = e[j] - t[i], "return handover execution"
    s["lead_s"], s["lead_basis"] = lead, basis
    lrows, bins = [], [0, 0.25, 0.5, 1.0, 2.0, np.inf]
    for seed in seeds:
        if ("history_xgb", seed) not in store:
            continue
        raw, cal, it = store[("history_xgb", seed)]
        st = s.iloc[it]
        dec = bayes_decision(cal, cost)
        ok = y[it] == 0                                         # false alarms on true SUCCESS, for reference
        lrows.append({"seed": seed, "class": "SUCCESS (false alarm)", "lead_bin": "-", "n": int(ok.sum()),
                      "recall_argmax": float((raw[ok].argmax(1) == 0).mean()),
                      "flagged_failure_argmax": float((raw[ok].argmax(1) != 0).mean()),
                      "flagged_failure_bayes": float((dec[ok] != 0).mean())})
        for ci, c in enumerate(classes):
            if c == "SUCCESS":
                continue
            msk = (y[it] == ci) & np.isfinite(st.lead_s.to_numpy())
            for lo, hi in zip(bins[:-1], bins[1:]):
                b = msk & (st.lead_s.to_numpy() > lo) & (st.lead_s.to_numpy() <= hi)
                if b.any():
                    lrows.append({"seed": seed, "class": c, "lead_bin": f"{lo}-{hi}", "n": int(b.sum()),
                                  "recall_argmax": float((raw[b].argmax(1) == ci).mean()),
                                  "flagged_failure_argmax": float((raw[b].argmax(1) != 0).mean()),
                                  "flagged_failure_bayes": float((dec[b] != 0).mean())})
    lt = pd.DataFrame(lrows)
    lead_md = []
    if len(lt):
        lsum = lt.groupby(["class", "lead_bin"], sort=False).mean(numeric_only=True).drop(columns="seed")
        lsum.to_csv(out / "lead_time.csv")
        st = s[s.lead_s.notna()]
        dist = st.groupby("y_label").lead_s.describe(percentiles=[0.1, 0.5, 0.9])[["count", "10%", "50%", "90%"]]
        dist.to_csv(out / "lead_time_distribution.csv")
        lead_md = ["## Lead time (time from the decision to the failure event)", "",
                   "Failure event: TOO_LATE = RLF; TOO_EARLY / WRONG_CELL = RLF after the handover, or the handover "
                   "execution for handover failures (lower bound); PING_PONG = the return handover. All samples:", "",
                   "| Class | n | 10 % | median | 90 % (s) |", "|---|---|---|---|---|"]
        for c, r in dist.iterrows():
            lead_md.append(f"| {c} | {r['count']:.0f} | {r['10%']:.2f} | {r['50%']:.2f} | {r['90%']:.2f} |")
        lead_md += ["", "History-feature XGBoost (final), test, mean over 5 seeds: recall of the true class (argmax) and "
                    "share flagged as any failure (argmax / calibrated cost-optimal decision), by lead time:", "",
                    "| Class | lead time (s) | n | recall (argmax) | flagged as failure (argmax) | flagged (Bayes) |",
                    "|---|---|---|---|---|---|"]
        for (c, b), r in lsum.iterrows():
            lead_md.append(f"| {c} | {b} | {r.n:.0f} | {r.recall_argmax:.3f} | {r.flagged_failure_argmax:.3f} | "
                           f"{r.flagged_failure_bayes:.3f} |")

    (out / "tables.md").write_text("\n".join(abl_md + [""] + gen_md + [""] + lead_md) + "\n", encoding="utf-8")
    print("\n".join(md + [""] + abl_md + [""] + gen_md + [""] + lead_md).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()

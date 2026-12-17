"""Phase 4 M4 plots from the tables written by `evaluate_joint.py --step m4`.

  python scripts/m4_plots.py            -> results/phase4/m4/plots/*.png

Reads only results/phase4/m4/*.csv and m4/diagnostics/*.csv; no simulation.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from joint.config import load_phase4_config  # noqa: E402

P4 = load_phase4_config()
PC = P4.m4.plots
COL = PC.colors.to_dict()
M4 = ROOT / P4.output_dir / "m4"
OUT = ROOT / PC.dir
MECHS = ["ltm", "cho", "a3"]
NAMES = {"two_stage_mlp": "two-stage", "dw": "DW", "e2e": "E2E", "alt": "ALT"}


def style(ax, ylabel=None, zero=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9aa0a6")
    ax.tick_params(colors="#3c4043", labelsize=8)
    ax.grid(axis="y", color="#e8eaed", linewidth=0.8)
    ax.set_axisbelow(True)
    if zero:
        ax.axhline(0, color="#5f6368", linewidth=0.8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color="#3c4043")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=PC.dpi, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def family(run: str) -> str:
    return run.rsplit("/seed", 1)[0]


def cost_vs_rounds():
    d = pd.read_csv(M4 / "diagnostics" / "training_curves_all.csv")
    d["family"] = d.run.map(family)
    d["round1"] = d["round"] + 1
    series = {"two_stage_mlp": "two_stage/ref/{m}", "dw": "joint/dw/{m}", "e2e": "joint/e2e_lam0.1/{m}",
              "alt": "joint/alt/{m}"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=False)
    for ax, m in zip(axes, MECHS):
        for k, pat in series.items():
            g = d[(d.family == pat.format(m=m)) & (d.round1 >= PC.round_start)]
            s = g.dropna(subset=["val_cost"]).groupby("round1").val_cost.agg(["mean", "sem"])   # validation every other round
            ax.plot(s.index, s["mean"], color=COL[k], linewidth=2, marker="o", markersize=4, label=NAMES[k])
            ax.fill_between(s.index, s["mean"] - s["sem"], s["mean"] + s["sem"], color=COL[k], alpha=0.12, linewidth=0)
        ax.axvline(15.5, color="#9aa0a6", linewidth=0.8, linestyle="--")
        ax.text(15.6, ax.get_ylim()[1], "joint training starts", fontsize=7, color="#5f6368", va="top")
        ax.set_title(m.upper(), fontsize=9, color="#202124")
        ax.set_xlabel("training round", fontsize=8, color="#3c4043")
        style(ax, "validation cost per UE-minute" if m == "ltm" else None)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Validation cost during training (mean over 5 seeds, band = 1 s.e.)", fontsize=10, x=0.01, ha="left")
    save(fig, "cost_vs_training_rounds.png")


def ci_points(ax, labels, rows, color, x=None):
    x = np.arange(len(rows)) if x is None else x
    for xi, r in zip(x, rows):
        ax.plot([xi, xi], [r.boot_lo, r.boot_hi], color=color, linewidth=2)
        ax.plot(xi, r["diff"], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(xi + 0.08, r["diff"], f"{r['diff']:+.2f}", fontsize=7, color="#3c4043", va="center")
    ax.set_xticks(x, labels, fontsize=8)


def lambda_ablation():
    lam = pd.read_csv(M4 / "lambda_sweep.csv")
    lam = lam[lam.method.str.startswith("e2e_lam")].copy()
    lam["lam"] = lam.method.str.replace("e2e_lam", "").astype(float)
    lam = lam.sort_values("lam")
    ab = pd.read_csv(M4 / "ablations.csv")
    ab = ab[ab.vs == "two_stage_mlp"].set_index("method")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    labels = [f"λ={v:g}" for v in lam.lam] + ["lr ratio\n0.01", "lr ratio\n1", "head\nonly", "class-\nweighted CE"]
    rows = list(lam.itertuples(index=False))
    rows = [r._asdict() for r in rows] + [ab.loc[k].to_dict() for k in ["e2e_lr0.01", "e2e_lr1", "e2e_head", "e2e_cw"]]
    rows = [pd.Series(r) for r in rows]
    ci_points(ax, labels, rows, COL["e2e"])
    nd = ab.loc["ref_nodistill"]
    ax.axhspan(nd.boot_lo, nd.boot_hi, color=COL["other"], alpha=0.15, linewidth=0)
    ax.axhline(nd["diff"], color=COL["other"], linewidth=1, linestyle="--")
    ax.axvline(3.5, color="#dadce0", linewidth=0.8)
    style(ax, "cost difference vs two-stage\n(per UE-minute; 95% bootstrap CI)", zero=True)
    ax.set_title("E2E ablations on LTM (seeds 0-2; lower is better)\ngrey band and dashed line: another two-stage run with the non-distilled predictor", fontsize=10, loc="left")
    save(fig, "lambda_and_e2e_ablations.png")


def cost_matrix_ablation():
    c = pd.read_csv(M4 / "cost_ablation.csv")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    pick = [(5.0, "dwcm_tl5", "two_stage_mlp"), (3.0, "dwcm_tl3", "ref_tl3"), (10.0, "dwcm_tl10", "ref_tl10")]
    rows = [c[(c.too_late_cost == t) & (c.method == m) & (c.vs == v)].iloc[0] for t, m, v in pick]
    rows = sorted(rows, key=lambda r: r.too_late_cost)
    x = np.arange(len(rows))
    ci_points(ax, [f"TOO_LATE = {r.too_late_cost:g}" for r in rows], rows, COL["dw"], x)
    q = c[(c.too_late_cost == 5.0) & (c.method == "dw")].iloc[0]
    xq = [r.too_late_cost for r in rows].index(5.0) + 0.25
    ax.plot([xq, xq], [q.boot_lo, q.boot_hi], color=COL["dw"], linewidth=1.2, alpha=0.6)
    ax.plot(xq, q["diff"], "D", color="white", markeredgecolor=COL["dw"], markersize=7, markeredgewidth=1.5)
    ax.text(xq + 0.08, q["diff"], f"{q['diff']:+.2f}  DW, Q-value regret", fontsize=7, color="#3c4043", va="center")
    style(ax, "cost difference vs two-stage trained\nunder the same cost (95% bootstrap CI)", zero=True)
    ax.set_title("DW with cost-matrix regret, by TOO_LATE cost (LTM, seeds 0-2)", fontsize=10, loc="left")
    save(fig, "cost_matrix_ablation.png")


def shield_tradeoff():
    s = pd.read_csv(M4 / "shield_sweep.csv")
    s = s[s.variant.str.contains(r"\+shield")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, m in zip(axes, MECHS):
        for meth in ["two_stage_mlp", "dw"]:
            g = s[(s.mech == m) & (s.method == meth) & ~s.variant.str.contains("late_only")].sort_values("intervention_rate")
            ax.plot(g.intervention_rate, g.cost_vs_unshielded, color=COL[meth], linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", label=NAMES[meth])
            for r in g.itertuples():
                ax.text(r.intervention_rate, r.cost_vs_unshielded, f" {r.false_block_rate:.2f}", fontsize=6.5,
                        color="#5f6368", va="bottom")
            lo = s[(s.mech == m) & (s.method == meth) & s.variant.str.contains("late_only")]
            ax.plot(lo.intervention_rate, lo.cost_vs_unshielded, "s", color="white", markeredgecolor=COL[meth],
                    markersize=7, markeredgewidth=1.5)
        ax.set_title(m.upper(), fontsize=9)
        ax.set_xlabel("share of decisions the shield changes", fontsize=8)
        style(ax, "cost change vs no shield (per UE-minute)" if m == "ltm" else None, zero=True)
    axes[-1].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Shield trade-off: point labels = false-block rate used to set thresholds; "
                 "open square = late rule only (rate 0.10)", fontsize=9, x=0.01, ha="left")
    save(fig, "shield_tradeoff.png")

    d = pd.read_csv(M4 / "diagnostics" / "training_curves_all.csv")
    d["family"] = d.run.map(family)
    d["round1"] = d["round"] + 1
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for fam, k, lab in [("two_stage/ref/ltm", "two_stage_mlp", "two-stage"),
                        ("joint/two_stage_shield_train/ltm", "other", "two-stage, shield on in training")]:
        g = d[(d.family == fam) & (d.round1 > 15)].groupby("round1").train_cost.agg(["mean", "sem"])
        ax.plot(g.index, g["mean"], color=COL[k], linewidth=2, marker="o", markersize=5, label=lab)
        ax.fill_between(g.index, g["mean"] - g["sem"], g["mean"] + g["sem"], color=COL[k], alpha=0.12, linewidth=0)
    ax.set_xlabel("training round", fontsize=8)
    ax.set_xticks(range(16, 21))
    style(ax, "cost per UE-minute of the training episodes")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Cost while training, LTM (5 seeds, band = 1 s.e.;\nthe Phase 3 trainer logs no per-round RLFs for the reference)", fontsize=10, loc="left")
    save(fig, "shield_training_cost.png")


def predictor_before_after():
    p = pd.read_csv(M4 / "diagnostics" / "class_probability_shift.csv")
    classes = ["SUCCESS", "PING_PONG", "TOO_LATE", "TOO_EARLY", "WRONG_CELL"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    w = 0.26
    for ax, m in zip(axes, MECHS):
        g = p[p.mech == m].groupby("method").mean(numeric_only=True)   # mean over training seeds
        base = g.loc["m1_predictor"]
        for i, (meth, key) in enumerate([("dw", "dw"), ("e2e_lam0.1", "e2e"), ("alt", "alt")]):
            dv = [g.loc[meth, f"mean_p_{c}"] - base[f"mean_p_{c}"] for c in classes]
            ax.bar(np.arange(5) + (i - 1) * w, dv, width=w - 0.03, color=COL[key], label=NAMES[key])
        ax.set_xticks(np.arange(5), [c.replace("_", "\n") for c in classes], fontsize=7)
        ax.set_title(m.upper(), fontsize=9)
        style(ax, "change in mean predicted probability\nvs the two-stage predictor" if m == "ltm" else None, zero=True)
    axes[-1].legend(fontsize=8, frameon=False)
    fig.suptitle("Predictor after joint training, test rows (calibrated output)", fontsize=10, x=0.01, ha="left")
    save(fig, "predictor_before_after.png")


def main_effects():
    c = pd.read_csv(M4 / "main_comparisons.csv")
    c = c[(c.vs == "two_stage_mlp") & (c.metric == "total_cost_per_ue_min")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, m in zip(axes, MECHS):
        g = c[c.mech == m].set_index("method")
        meths = [k for k in ["dw", "e2e_lam0.1", "alt", "two_stage_mlp+shield"] if k in g.index]
        for i, k in enumerate(meths):
            col = COL.get(k.split("_lam")[0], COL["two_stage_mlp"])
            r = g.loc[k]
            ax.plot([i, i], [r.boot_lo, r.boot_hi], color=col, linewidth=2)
            ax.plot(i, r["diff"], "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(i + 0.1, r["diff"], f"{r['diff']:+.2f}\nseed p={r.seed_t_p:.2f}", fontsize=6.5, va="center")
        ax.set_xticks(range(len(meths)), ["DW", "E2E", "ALT", "two-stage\n+shield"][:len(meths)], fontsize=8)
        ax.set_title(m.upper(), fontsize=9)
        ax.set_xlim(-0.5, len(meths) - 0.2)
        style(ax, "cost difference vs two-stage\n(95% bootstrap CI over environments)" if m == "ltm" else None,
              zero=True)
    fig.suptitle("Joint methods minus two-stage (5 training seeds; lower is better)", fontsize=10, x=0.01, ha="left")
    save(fig, "main_effects.png")


if __name__ == "__main__":
    plt.rcParams["font.family"] = "DejaVu Sans"
    main_effects()
    cost_vs_rounds()
    lambda_ablation()
    cost_matrix_ablation()
    shield_tradeoff()
    predictor_before_after()

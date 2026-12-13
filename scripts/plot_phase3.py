"""Phase 3 report figures (results/phase3/plots/): learning curves with 95 % CI bands, and the M4 full-evaluation
cost per controller. Reads only result CSVs; run after scripts/run_phase3_m4.py."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3"
OUT = RES / "plots"
# categorical slots in fixed order (validated reference palette); grey for reference baselines
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)


def curves(ax, lc: pd.DataFrame, agents: list[str], colors: dict, ref: dict | None = None):
    for a in agents:
        d = lc[(lc.agent == a) & lc.val_cost.notna()].sort_values("round")
        if d.empty:
            continue
        c = colors[a]
        ax.plot(d["round"] + 1, d.val_cost, color=c, lw=2, marker="o", ms=4, label=f"{a} (n={int(d.n_seeds.iloc[0])})")
        ax.fill_between(d["round"] + 1, d.val_cost - d.val_cost_ci, d.val_cost + d.val_cost_ci, color=c, alpha=0.15, lw=0)
    for name, (y, ls) in (ref or {}).items():
        ax.axhline(y, color=TEXT2, lw=1, ls=ls)
        ax.text(ax.get_xlim()[1], y, f" {name}", color=TEXT2, va="center", fontsize=8)


def ref_costs(mech: str) -> dict:
    s = pd.read_csv(RES / "m3" / mech / "summary_overall.csv")
    col = "controller_group" if "controller_group" in s else s.columns[0]
    s = s.set_index(col)["total_cost_per_ue_min"]
    return {k: (float(s[k]), ls) for k, ls in (("default", "--"), ("bayes_opt", ":")) if k in s}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    agents = ["dqn_pred", "dqn_nopred", "bandit_pred", "bandit_nopred", "base_paper_fix"]
    colors = dict(zip(agents, SERIES))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
    for ax, mech in zip(axs, ("a3", "ltm", "cho")):
        lc = pd.read_csv(RES / "m3" / mech / "learning_curves.csv")
        try:
            ref = ref_costs(mech)
        except Exception:      # noqa: BLE001 - reference lines are optional
            ref = None
        style(ax, f"{mech.upper()}: validation cost during training", "round (10 episodes each)", "cost per UE-min")
        ax.set_xlim(0, 21.5)
        curves(ax, lc, agents, colors, ref)
        ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.0, "Lines: mean over training seeds; bands: 95 % CI. Grey: default (dashed) and Bayesian-opt. "
             "static (dotted), evaluation seeds.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "m3_learning_curves.png", dpi=130)
    plt.close(fig)

    lc4 = pd.read_csv(RES / "m4" / "runs" / "learning_curves.csv")
    lc3 = pd.read_csv(RES / "m3" / "a3" / "learning_curves.csv")
    lc = pd.concat([lc3[lc3.agent == "dqn_pred"].assign(agent="dqn_pred (gamma 0.9)"), lc4], ignore_index=True)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    groups = [("A3: discount factor", ["dqn_pred (gamma 0.9)", "gamma0.0", "gamma0.5", "gamma0.99"]),
              ("A3: predictor (XGBoost vs GRU) and training subsets", ["dqn_pred (gamma 0.9)", "pred_torch",
                                                                        "gen_unseen_speed", "gen_density"]),
              ("LTM: fine-tuned from A3 weights", ["transfer_ft"])]
    for ax, (title, names) in zip(axs, groups):
        style(ax, title, "round (10 episodes each)", "validation cost per UE-min")
        curves(ax, lc, names, dict(zip(names, SERIES)))
        ax.legend(frameon=False, fontsize=8)
    lt = pd.read_csv(RES / "m3" / "ltm" / "learning_curves.csv")
    d = lt[(lt.agent == "dqn_pred") & lt.val_cost.notna()]
    if not d.empty:
        axs[2].axhline(float(d.val_cost.iloc[-1]), color=TEXT2, lw=1, ls="--")
        axs[2].text(axs[2].get_xlim()[1], float(d.val_cost.iloc[-1]), " LTM dqn_pred, round 20", color=TEXT2,
                    va="center", fontsize=8)
    fig.text(0.01, 0.0, "gen_* runs validate on their own training scenarios only, so their level is not comparable "
             "with the others.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "m4_study_curves.png", dpi=130)
    plt.close(fig)

    # full evaluation: cost per controller, per mechanism (dot + 95 % CI)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    order = ["default", "mro", "predictor_rule", "huang", "base_paper", "base_paper_fix", "dqn_nopred", "dqn_pred",
             "oracle_static", "bayes_opt"]
    for ax, mech in zip(axs, ("a3", "ltm", "cho")):
        e = pd.read_csv(RES / "m4" / "full_eval" / f"{mech}_episodes.csv")
        e["controller_group"] = e.controller.str.replace(r"_seed\d+$", "", regex=True)
        g = e.groupby(["controller_group", "scenario"]).total_cost_per_ue_min.agg(["mean", "sem"]).reset_index()
        s = g.groupby("controller_group").agg(m=("mean", "mean"),
                                              se=("sem", lambda x: (x.pow(2).sum()) ** 0.5 / len(x)))
        names = [n for n in order if n in s.index]
        y = range(len(names))
        cols = [SERIES[0] if n.startswith("dqn") else TEXT2 for n in names]
        ax.errorbar([s.m[n] for n in names], y, xerr=[1.96 * s.se[n] for n in names], fmt="none", ecolor=cols, lw=2)
        ax.scatter([s.m[n] for n in names], y, c=cols, s=40, zorder=3, edgecolors="white", linewidths=1.5)
        for yi, n in zip(y, names):
            ax.text(s.m[n] + 1.96 * s.se[n] + 0.2, yi, f"{s.m[n]:.1f}", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(list(y), names)
        style(ax, f"{mech.upper()}: total cost, 40 evaluation episodes", "cost per UE-min (lower is better)", "")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "m4_full_eval.png", dpi=130)
    plt.close(fig)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

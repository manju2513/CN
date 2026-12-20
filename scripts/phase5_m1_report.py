"""Phase 5 milestone 1 report: tables, tests and plots from results/phase5/m1/episodes.csv only.

  python scripts/phase5_m1_report.py [--episodes results/phase5/m1/episodes.csv] [--out results/phase5/m1]

Writes (in --out)
  main_table_<mech>.csv / tables.md   per method: every metric's mean over environments [bootstrap 95 % CI];
                                      cost and avoidable RLFs vs the two-stage reference: relative change % [CI],
                                      Holm-adjusted Wilcoxon p (family: all methods of that mechanism and metric)
  comparisons.csv                     every method vs the reference, every metric
  hypotheses.csv / hypotheses.md      the pre-registered H1-H5 (config/phase5.yaml stats.hypotheses)
  heatmap_cells.csv, plots/heatmap_rel_gain.{png,pdf}, cost_breakdown.csv, plots/cost_breakdown.{png,pdf}
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import controller  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from controller.config import load_phase3_config  # noqa: E402
from hosim.config import Cfg  # noqa: E402
from phase5 import analysis as A  # noqa: E402
from phase5.config import load_phase5_config  # noqa: E402

KEY_METRICS = ["total_cost_per_ue_min", "rlf_av_avoidable_per_ue_min"]


def fmt_ci(m, lo, hi, d=2) -> str:
    if not np.isfinite(m):
        return "—"
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def p_str(p) -> str:
    if not np.isfinite(p):
        return "—"
    return "<1e-4" if p < 1e-4 else f"{p:.3g}"


def comparisons(df, rc, p5) -> pd.DataFrame:
    ref, boot = rc["reference"], p5.stats.bootstrap
    rows = []
    for mech in df.mech.unique():
        for m in df[df.mech == mech].method.unique():
            if m == ref:
                continue
            for met in rc["metrics"]:
                if met in df.columns and df.loc[df.mech == mech, met].notna().any():
                    rows.append(A.paired(df, mech, m, ref, met, boot))
    c = pd.DataFrame(rows)
    c["p_holm"] = np.nan
    for _, g in c.groupby(["mech", "metric"]):
        c.loc[g.index, "p_holm"] = A.holm(g.wilcoxon_p.to_numpy())
    c["significant"] = c.p_holm < float(p5.stats.alpha)
    return c


def main_tables(df, comp, rc, p5, out: pathlib.Path) -> list[str]:
    md = []
    for mech in [m for m in rc["mech_labels"] if m in set(df.mech)]:
        methods = [m for m in rc["method_order"] if m in set(df[df.mech == mech].method)]
        rows = []
        for m in methods:
            r = {"method": m}
            for met in rc["metrics"]:
                if met not in df.columns or not df.loc[df.mech == mech, met].notna().any():
                    continue
                s = A.env_summary(df, mech, m, met, p5.stats.bootstrap)
                r[met], r[met + "_lo"], r[met + "_hi"] = s["mean"], s["lo"], s["hi"]
                r["n_env"] = s["n_env"]
            for met in KEY_METRICS:
                c = comp[(comp.mech == mech) & (comp.method == m) & (comp.metric == met)]
                if len(c):
                    c = c.iloc[0]
                    r.update({f"{met}_rel_pct": c.rel_pct, f"{met}_rel_lo": c.rel_lo, f"{met}_rel_hi": c.rel_hi,
                              f"{met}_p_holm": c.p_holm, f"{met}_seed_diffs": c.seed_diffs})
            rows.append(r)
        t = pd.DataFrame(rows)
        t.to_csv(out / f"main_table_{mech}.csv", index=False)
        lab = rc["mech_labels"][mech]
        n_env = int(t.n_env.max())
        md += [f"## {lab} ({n_env} environments; mean [95 % bootstrap CI over environments])", "",
               "| Method | Cost / UE-min | vs two-stage % [CI] | Holm p | Avoidable RLF / UE-min | vs two-stage % [CI] | Holm p |",
               "|---|---|---|---|---|---|---|"]
        for r in rows:
            cells = [rc["method_labels"].get(r["method"], r["method"])]
            for met in KEY_METRICS:
                cells.append(fmt_ci(r.get(met, np.nan), r.get(met + "_lo", np.nan), r.get(met + "_hi", np.nan),
                                    2 if met == KEY_METRICS[0] else 3))
                if r["method"] == rc["reference"]:
                    cells += ["reference", ""]
                else:
                    rel = r.get(f"{met}_rel_pct", np.nan)
                    cells.append(f"{rel:+.1f} [{r.get(f'{met}_rel_lo', np.nan):+.1f}, {r.get(f'{met}_rel_hi', np.nan):+.1f}]"
                                 if np.isfinite(rel) else "—")
                    p = r.get(f"{met}_p_holm", np.nan)
                    cells.append(p_str(p) + ("" if np.isfinite(p) and p < float(p5.stats.alpha) else " (n.s.)"))
            md.append("| " + " | ".join(cells) + " |")
        sec = [m for m in rc["metrics"] if m not in KEY_METRICS and m in t.columns]
        md += ["", f"Secondary metrics ({lab}), mean over environments:", "",
               "| Method | " + " | ".join(rc["metrics"][m] for m in sec) + " |", "|---|" + "---|" * len(sec)]
        for r in rows:
            md.append(f"| {rc['method_labels'].get(r['method'], r['method'])} | "
                      + " | ".join("—" if not np.isfinite(r.get(m, np.nan)) else f"{r[m]:.3g}" for m in sec) + " |")
        md.append("")
    return md


def heatmap(df, rc, p5, out: pathlib.Path) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    hc, ref = rc["heatmap"], rc["reference"]
    d = df[df.cell_load == float(hc["cell_load"])]
    speeds = [s for s in ["3.0", "30.0", "60.0", "120.0", "mixed"] if s in set(d.speed.astype(str))]
    isds = sorted(d.isd_m.unique())
    mechs = [m for m in rc["mech_labels"] if m in set(d.mech)]
    cells = []
    for mech in mechs:
        for m in hc["methods"]:
            for sp in speeds:
                for isd in isds:
                    sub = d[(d.mech == mech) & (d.speed.astype(str) == sp) & (d.isd_m == isd)]
                    if not len(sub) or m not in set(sub.method):
                        continue
                    r = A.paired(sub, mech, m, ref, "total_cost_per_ue_min", p5.stats.bootstrap)
                    cells.append({"mech": mech, "method": m, "speed": sp, "isd_m": isd, "gain_pct": -r["rel_pct"],
                                  "gain_lo": -r.get("rel_hi", np.nan), "gain_hi": -r.get("rel_lo", np.nan),
                                  "n_env": r["n_env"]})
    c = pd.DataFrame(cells)
    c.to_csv(out / "heatmap_cells.csv", index=False)
    if c.empty:
        return c
    lim = float(hc.get("color_limit_pct") or np.nanmax(np.abs(c.gain_pct)) or 1.0)
    cmap = LinearSegmentedColormap.from_list("div", [hc["diverging"]["worse"], hc["diverging"]["mid"],
                                                     hc["diverging"]["better"]])
    norm = TwoSlopeNorm(0.0, -lim, lim)
    fig, axes = plt.subplots(len(mechs), len(hc["methods"]), figsize=(rc["plots"]["width_in"], 2.1 * len(mechs) + 0.6),
                             squeeze=False, constrained_layout=True)
    for i, mech in enumerate(mechs):
        for k, m in enumerate(hc["methods"]):
            ax = axes[i, k]
            g = c[(c.mech == mech) & (c.method == m)]
            Z = np.full((len(isds), len(speeds)), np.nan)
            sig = np.zeros_like(Z, bool)
            for r in g.itertuples():
                a, b = isds.index(r.isd_m), speeds.index(r.speed)
                Z[a, b] = r.gain_pct
                sig[a, b] = (r.gain_lo > 0) or (r.gain_hi < 0)
            im = ax.imshow(np.clip(Z, -lim, lim), cmap=cmap, norm=norm, aspect="auto")
            for a in range(len(isds)):
                for b in range(len(speeds)):
                    if np.isfinite(Z[a, b]):
                        ax.text(b, a, f"{Z[a, b]:+.0f}{'*' if sig[a, b] else ''}", ha="center", va="center",
                                fontsize=7, color="white" if abs(Z[a, b]) > 0.6 * lim else "#191919")
            ax.set_xticks(range(len(speeds)), [s.replace(".0", "") for s in speeds], fontsize=7)
            ax.set_yticks(range(len(isds)), [f"{int(v)}" for v in isds], fontsize=7)
            if i == len(mechs) - 1:
                ax.set_xlabel("speed km/h", fontsize=7)
            if k == 0:
                ax.set_ylabel(f"{rc['mech_labels'][mech]}\nISD m", fontsize=8)
            if i == 0:
                ax.set_title(rc["method_labels"][m], fontsize=8)
            for s in ax.spines.values():
                s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.6)
    cb.set_label(f"cost gain vs {rc['method_labels'][ref]} % (+ = lower cost)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"Relative cost gain vs two-stage, load {hc['cell_load']:g}, both mobility models "
                 "(* = 95 % CI excludes 0; colour capped at "
                 f"+-{lim:g} %)", fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(out / "plots" / f"heatmap_rel_gain.{ext}", dpi=rc["plots"]["dpi"])
    plt.close(fig)
    return c


def cost_breakdown(df, rc, p3, out: pathlib.Path) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comp = rc["cost_breakdown"]["components"]
    cost = p3.reward.outcome_cost.to_dict()
    rows = []
    for mech in [m for m in rc["mech_labels"] if m in set(df.mech)]:
        for m in [x for x in rc["method_order"] if x in set(df[df.mech == mech].method)]:
            r = {"mech": mech, "method": m}
            tot = 0.0
            for col, lab in comp.items():
                v = A.env_values(df, mech, m, col).mean() * float(cost[lab]) if col in df else 0.0
                r[lab] = v
                tot += v
            r["reconstructed"] = tot
            r["total_cost_per_ue_min"] = A.env_values(df, mech, m, "total_cost_per_ue_min").mean()
            r["residual"] = r["total_cost_per_ue_min"] - tot
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "cost_breakdown.csv", index=False)
    mechs = list(t.mech.unique())
    fig, axes = plt.subplots(1, len(mechs), figsize=(rc["plots"]["width_in"], 3.2), sharey=True, squeeze=False,
                             constrained_layout=True)
    labs = list(comp.values())
    for k, mech in enumerate(mechs):
        ax = axes[0, k]
        g = t[t.mech == mech].reset_index(drop=True)
        bottom = np.zeros(len(g))
        for lab, col in zip(labs, rc["cost_breakdown"]["colors"]):
            v = g[lab].to_numpy()
            ax.bar(range(len(g)), v, bottom=bottom, color=col, edgecolor="white", linewidth=1.0, width=0.75,
                   label=lab if k == 0 else None)
            bottom += v
        ax.set_xticks(range(len(g)), [rc["method_labels"].get(m, m) for m in g.method], rotation=60, ha="right",
                      fontsize=7)
        ax.set_title(rc["mech_labels"][mech], fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("cost / UE-min (outcome cost x rate)", fontsize=7)
    fig.legend(loc="outside upper center", ncol=4, fontsize=7, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / "plots" / f"cost_breakdown.{ext}", dpi=rc["plots"]["dpi"])
    plt.close(fig)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="results/phase5/m1/episodes.csv")
    ap.add_argument("--out", default="results/phase5/m1")
    a = ap.parse_args()
    p5, p3 = load_phase5_config(), load_phase3_config()
    rc = yaml.safe_load((ROOT / "config" / "phase5_report.yaml").read_text(encoding="utf-8"))
    out = ROOT / a.out
    (out / "plots").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / a.episodes)
    df["speed"] = df.speed.astype(str)
    comp = comparisons(df, rc, p5)
    comp.to_csv(out / "comparisons.csv", index=False)
    md = ["# Phase 5 M1: main benchmark tables (generated by scripts/phase5_m1_report.py)", "",
          f"Episodes: {len(df)}. Relative change = (method - two-stage) / two-stage over the same environments; "
          "negative = lower (better). Holm over all methods of a mechanism, per metric. (n.s.) = not significant "
          f"at alpha {p5.stats.alpha} after Holm.", ""]
    md += main_tables(df, comp, rc, p5, out)
    h = A.hypotheses(df, p5.stats.hypotheses.to_dict(), p5.stats.bootstrap, float(p5.stats.alpha))
    h.to_csv(out / "hypotheses.csv", index=False)
    hm = ["# Pre-registered hypotheses (config/phase5.yaml stats.hypotheses)", "",
          "One-sided Wilcoxon over environments in the stated direction, Holm over all rows; supported = Holm p < "
          f"{p5.stats.alpha} AND the mean training-seed difference in the same direction.", "",
          "| H | Mech | Method vs | Metric | Diff | Rel % [CI] | Holm p | Seeds in direction | Supported |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in h.itertuples():
        hm.append(f"| {r.hypothesis} | {r.mech} | {r.method} vs {r.vs} | {r.metric} | {r.diff:+.3f} | "
                  f"{r.rel_pct:+.1f} [{r.rel_lo:+.1f}, {r.rel_hi:+.1f}] | {p_str(r.p_holm)} | "
                  f"{r.seeds_in_direction}/{r.n_seeds} | {'**yes**' if r.supported else 'no'} |")
    (out / "hypotheses.md").write_text("\n".join(hm) + "\n", encoding="utf-8")
    heatmap(df, rc, p5, out)
    cb = cost_breakdown(df, rc, p3, out)
    md += ["## Cost breakdown check", "",
           f"Max |total cost - sum of outcome cost x rate| over methods: {np.nanmax(np.abs(cb.residual)):.3f} per UE-min", ""]
    (out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(hm))


if __name__ == "__main__":
    main()

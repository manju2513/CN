"""Compare Phase 2 v1 (original simulator) with v2 (sim_v2, command_delivery = bler_curve).

Read-only on results/phase2 (v1) and results/phase2_v2 (v2). Writes results/phase2_v2/V1_VS_V2.md plus CSVs in
results/phase2_v2/v1_vs_v2/:
  a) Task-A class balance per mechanism and ISD (counts, %, per UE-minute), v1 vs v2
  b) main tables (comparison table, per-class F1/recall, M4 ablations, generalisation, Task B, lead time)
  c) automatic checks of the v1 conclusions, evaluated on v1 and on v2
  d) v2 only: test scores with / without attempts of origin ltm_kept_candidates; TOO_LATE by coverage class
Rates per UE-minute use Phase 2's sampling window: attempts after the 2 s warm-up and before the last 3 s of an
episode, i.e. n_ues x (duration - 2 - 3) s per episode.

  cd hosim && python sim_v2/scripts/compare_v1_v2.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

HOSIM = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HOSIM / "scripts"))

from hosim.config import load_config  # noqa: E402
from phase2.data import load_phase2_config, load_raw, select_samples  # noqa: E402
from phase2.metrics import cost_matrix, summarize  # noqa: E402
from phase2.splits import main_split  # noqa: E402
from phase2_m4_report import load_run, score  # noqa: E402

V1, V2 = HOSIM / "results" / "phase2", HOSIM / "results" / "phase2_v2"
OUT = V2 / "v1_vs_v2"
SHORT = {"SUCCESS": "SUCC", "PING_PONG": "PP", "TOO_LATE": "TL", "TOO_EARLY": "TE", "WRONG_CELL": "WC"}


def ue_minutes(cfg, n_ues: int) -> pd.Series:
    """UE-minutes of Phase 2's sampling window per (mechanism, isd_m)."""
    rows = []
    default_isd = float(load_config().deployment.inter_site_distance_m)
    for src in cfg.data.sources:
        e = pd.read_csv(HOSIM / src["dir"] / "episodes.csv")
        if "isd_m" not in e:
            e["isd_m"] = default_isd
        e["ue_min"] = n_ues * (e.duration_s - float(cfg.data.get("warmup_s", 2.0)) - float(cfg.data.censor_margin_s)) / 60
        rows.append(e[["mechanism", "isd_m", "ue_min"]])
    return pd.concat(rows).groupby(["mechanism", "isd_m"]).ue_min.sum()


def balance(cfg, n_ues):
    raw = load_raw(cfg)
    s, _ = select_samples(raw, cfg)
    um = ue_minutes(cfg, n_ues)
    t = s.groupby(["mechanism", "isd_m", "y_label"]).size().unstack(fill_value=0)
    return s, raw, t, um


def fmt(v, ci=None, d=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.{d}f}" + (f" ± {ci:.{d}f}" if ci is not None and np.isfinite(ci) else "")


def pair_table(t1: pd.DataFrame, t2: pd.DataFrame, cols: list[str], names: dict[str, str] | None = None,
               d: int = 3, ci: bool = True) -> list[str]:
    hdr = "| Model | " + " | ".join(f"{c} v1 | {c} v2" for c in cols) + " |"
    out = [hdr, "|---|" + "---|" * (2 * len(cols))]
    for m in t1.index.union(t2.index, sort=False):
        cells = []
        for c in cols:
            for t in (t1, t2):
                if m in t.index and c in t.columns:
                    cells.append(fmt(t.loc[m, c], t.loc[m, c + "_ci"] if ci and c + "_ci" in t.columns else None, d))
                else:
                    cells.append("–")
        out.append(f"| {(names or {}).get(m, m)} | " + " | ".join(cells) + " |")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c1, c2 = load_phase2_config(HOSIM / "config" / "phase2.yaml"), load_phase2_config(HOSIM / "config" / "phase2_v2.yaml")
    classes = list(c2.data.classes)
    n_ues = int(load_config().mobility.n_ues)
    md = ["# Phase 2: v1 (original simulator) vs v2 (corrected command delivery, `bler_curve`)", "",
          "v1 = results/phase2 (unchanged). v2 = results/phase2_v2: same seeds, episodes, ISDs, parameter "
          "randomisation, splits, features, models, hyper-parameter search and seeds; only the simulator changed "
          "(sim_v2/SIM_V2_CHANGES.md). Mean ± 95 % CI over 5 seeds (training repetitions, fixed test environments).",
          "", "<!-- SUMMARY -->", ""]

    # ---------------------------------------------------------------- a) class balance
    s1, raw1, t1, um1 = balance(c1, n_ues)
    s2, raw2, t2, um2 = balance(c2, n_ues)
    rows = []
    for key in t1.index.union(t2.index):
        r = {"mechanism": key[0], "isd_m": key[1], "ue_min_v1": um1.get(key, np.nan), "ue_min_v2": um2.get(key, np.nan)}
        for v, t, um in (("v1", t1, um1), ("v2", t2, um2)):
            tot = t.loc[key].sum() if key in t.index else 0
            r[f"n_{v}"] = tot
            for c in classes:
                n = t.loc[key, c] if key in t.index and c in t.columns else 0
                r[f"{c}_n_{v}"], r[f"{c}_pct_{v}"], r[f"{c}_per_uemin_{v}"] = n, 100 * n / max(tot, 1), n / um.get(key, np.nan)
        rows.append(r)
    bal = pd.DataFrame(rows)
    bal.to_csv(OUT / "class_balance.csv", index=False)
    md += ["## a) Task-A class balance (attempts used by Phase 2)", "",
           f"Samples: v1 {len(s1):,}, v2 {len(s2):,}. Cells: count (% of the row) v1 → v2.", "",
           "| Mechanism | ISD | n v1 → v2 | " + " | ".join(classes) + " |", "|---|---|---|" + "---|" * len(classes)]
    for _, r in bal.iterrows():
        md.append(f"| {r.mechanism} | {r.isd_m:.0f} | {r.n_v1:,} → {r.n_v2:,} | " + " | ".join(
            f"{r[f'{c}_n_v1']:,} ({r[f'{c}_pct_v1']:.1f} %) → {r[f'{c}_n_v2']:,} ({r[f'{c}_pct_v2']:.1f} %)" for c in classes) + " |")
    md += ["", "Per UE-minute (Phase 2 sampling window) v1 → v2:", "",
           "| Mechanism | ISD | UE-min | " + " | ".join(classes) + " | all |", "|---|---|---|" + "---|" * (len(classes) + 1)]
    for _, r in bal.iterrows():
        md.append(f"| {r.mechanism} | {r.isd_m:.0f} | {r.ue_min_v2:.0f} | " + " | ".join(
            f"{r[f'{c}_per_uemin_v1']:.2f} → {r[f'{c}_per_uemin_v2']:.2f}" for c in classes) +
            f" | {r.n_v1 / r.ue_min_v1:.2f} → {r.n_v2 / r.ue_min_v2:.2f} |")
    # all ATTEMPT labels incl. the ones Phase 2 excludes
    def all_labels(raw, cfg):
        a = raw[(raw.event == "ATTEMPT") & (raw.t_s >= 2.0) & (raw.t_s <= raw.duration_s - float(cfg.data.censor_margin_s))]
        return a.groupby("mechanism").label.value_counts().unstack(fill_value=0)
    a1, a2 = all_labels(raw1, c1), all_labels(raw2, c2)
    labs = [c for c in a1.columns.union(a2.columns) if c not in classes]
    md += ["", "Attempts Phase 2 excludes (same time filter), v1 → v2:", "",
           "| Mechanism | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
    for m in a1.index.union(a2.index):
        md.append(f"| {m} | " + " | ".join(f"{a1.loc[m].get(c, 0):,} → {a2.loc[m].get(c, 0):,}" for c in labs) + " |")

    # ---------------------------------------------------------------- b) main tables
    ct1 = pd.read_csv(V1 / "comparison_table.csv", index_col=0)
    ct2 = pd.read_csv(V2 / "comparison_table.csv", index_col=0)
    names = ct1["name"].to_dict() | ct2["name"].to_dict()
    md += ["", "## b) Main results (test split)", "",
           "Macro-F1, balanced accuracy, F1, recall: uncalibrated argmax. Cost: cost-optimal decision on calibrated "
           "probabilities (bias + temperature on validation). ECE after calibration.", ""]
    md += pair_table(ct1, ct2, ["macro_f1", "macro_pr_auc", "cost_bayes"], names)
    md += [""] + pair_table(ct1, ct2, ["ece_cal", "balanced_acc", "macro_f1_3class"], names)
    md += ["", "Per-class F1 (no CI shown; CIs in the CSVs):", ""]
    md += pair_table(ct1, ct2, [f"f1_{c}" for c in classes], names, ci=False)
    md += ["", "Per-class recall:", ""]
    md += pair_table(ct1, ct2, [f"recall_{c}" for c in classes], names, ci=False)
    ab1 = pd.read_csv(V1 / "m4" / "ablation_summary.csv")
    ab2 = pd.read_csv(V2 / "m4" / "ablation_summary.csv")
    for model in ("history_xgb", "gru"):
        x1 = ab1[ab1.model == model].set_index("variant")
        x2 = ab2[ab2.model == model].set_index("variant")
        md += ["", f"M4 ablations, {'history-feature XGBoost' if model == 'history_xgb' else 'GRU window length'}:", ""]
        md += pair_table(x1, x2, ["macro_f1", "macro_pr_auc", "cost_bayes"])
    g1 = pd.read_csv(V1 / "generalization_table.csv")
    g2 = pd.read_csv(V2 / "generalization_table.csv")
    md += ["", "Generalisation (macro-F1 on the held-out condition's main-test rows):", "",
           "| Split | Model | in-dist v1 | held out v1 | in-dist v2 | held out v2 |", "|---|---|---|---|---|---|"]
    for (sp, m), _ in g2.groupby(["split", "model"], sort=False):
        def get(g, setting):
            r = g[(g.split == sp) & (g.model == m) & (g.setting == setting)]
            return fmt(r.macro_f1.iloc[0], r.macro_f1_ci.iloc[0]) if len(r) else "–"
        md.append(f"| {sp} | {m} | {get(g1, 'in_distribution')} | {get(g1, 'held_out')} | {get(g2, 'in_distribution')} | {get(g2, 'held_out')} |")
    tb1 = pd.read_csv(V1 / "taskb" / "summary.csv")
    tb2 = pd.read_csv(V2 / "taskb" / "summary.csv")
    md += ["", "Task B (LTM early warning), PR-AUC (prevalence in brackets):", "",
           "| Subset | H (s) | Model | v1 | v2 |", "|---|---|---|---|---|"]
    for subset in ("all", "pre_t310"):
        for (h, m), _ in tb2[tb2.subset == subset].groupby(["H", "model"]):
            def get(t):
                r = t[(t.subset == subset) & (t.H == h) & (t.model == m)]
                return f"{fmt(r.pr_auc.iloc[0], r.pr_auc_ci.iloc[0])} ({r.prevalence.iloc[0]:.3f})" if len(r) else "–"
            md.append(f"| {subset} | {h:g} | {m} | {get(tb1)} | {get(tb2)} |")
    ld1 = pd.read_csv(V1 / "m4" / "lead_time_distribution.csv", index_col=0)
    ld2 = pd.read_csv(V2 / "m4" / "lead_time_distribution.csv", index_col=0)
    md += ["", "Lead time from decision to failure, median (10 %–90 %) in s:", "", "| Class | v1 | v2 |", "|---|---|---|"]
    for c in ld1.index.union(ld2.index):
        f_ = lambda t: f"{t.loc[c, '50%']:.2f} ({t.loc[c, '10%']:.2f}–{t.loc[c, '90%']:.2f}), n {t.loc[c, 'count']:.0f}" if c in t.index else "–"
        md.append(f"| {c} | {f_(ld1)} | {f_(ld2)} |")

    # ---------------------------------------------------------------- c) conclusion checks
    def checks(ct, ab, gen, tb):
        r = {}
        h, sn = ct.loc["history_xgb"], ct.loc["snapshot_xgb"]
        r["History XGB > snapshot XGB (macro-F1, CIs disjoint)"] = (
            h.macro_f1 - h.macro_f1_ci > sn.macro_f1 + sn.macro_f1_ci, f"{h.macro_f1:.3f} vs {sn.macro_f1:.3f}")
        r["History XGB > snapshot XGB (macro PR-AUC)"] = (h.macro_pr_auc > sn.macro_pr_auc,
                                                         f"{h.macro_pr_auc:.3f} vs {sn.macro_pr_auc:.3f}")
        seq = ct.loc[[m for m in ("gru", "lstm", "tcn", "transformer") if m in ct.index]]
        r["No sequence model beats history XGB (macro-F1)"] = (seq.macro_f1.max() < h.macro_f1,
                                                              f"best seq {seq.macro_f1.max():.3f} vs {h.macro_f1:.3f}")
        cand = ct.drop(index=[m for m in ("majority", "best_constant") if m in ct.index])
        r["Natural class mix + calibration gives the lowest cost"] = (
            cand.cost_bayes.idxmin() in ("history_xgb_unweighted", "history_xgb_full_unweighted",
                                         "history_xgb_origin_unweighted", "gru_focal"),
            f"lowest: {cand.cost_bayes.idxmin()} {cand.cost_bayes.min():.3f}")
        r["Natural class mix gives the best macro PR-AUC"] = (
            cand.macro_pr_auc.idxmax() in ("history_xgb_unweighted", "gru_focal"),
            f"best: {cand.macro_pr_auc.idxmax()} {cand.macro_pr_auc.max():.3f}")
        r["Calibrated ECE <= 0.02 for every model"] = (cand.ece_cal.max() <= 0.02, f"max {cand.ece_cal.max():.3f}")
        x = ab[ab.model == "history_xgb"].set_index("variant")
        d = x.loc["window_0.2", "macro_f1"] - x.loc["full", "macro_f1"]
        r["Window length does not matter (0.2 s within 0.005 of 2 s, XGB)"] = (abs(d) <= 0.005, f"Δ {d:+.3f}")
        gw = ab[(ab.model == "gru")].set_index("variant").macro_f1
        r["GRU flat over window length (range <= 0.01)"] = (gw.max() - gw.min() <= 0.01, f"range {gw.max() - gw.min():.3f}")
        drops = (x.macro_f1 - x.loc["full", "macro_f1"]).drop("full")
        r["Largest ablation drop: without mechanism parameters"] = (drops.idxmin() == "no_mech_params",
                                                                    f"{drops.idxmin()} {drops.min():+.3f}")
        g = gen[(gen.split == "mechanism")].pivot_table(index="model", columns="setting", values="macro_f1")
        dd = g.held_out - g.in_distribution
        r["A3 → CHO/LTM transfer fails (Δ < −0.05 for every model)"] = ((dd < -0.05).all(),
                                                                       ", ".join(f"{m} {v:+.3f}" for m, v in dd.items()))
        g = gen[(gen.split == "density")].pivot_table(index="model", columns="setting", values="macro_f1")
        dd = g.held_out - g.in_distribution
        r["Density transfer fine (|Δ| <= 0.02 for every model)"] = ((dd.abs() <= 0.02).all(),
                                                                   ", ".join(f"{m} {v:+.3f}" for m, v in dd.items()))
        t = tb[(tb.subset == "pre_t310") & (tb.H == 2.0)].set_index("model")
        r["Task B pre-T310, H = 2 s: history XGB > snapshot XGB (PR-AUC)"] = (
            t.loc["history_xgb", "pr_auc"] > t.loc["snapshot_xgb", "pr_auc"],
            f"{t.loc['history_xgb', 'pr_auc']:.3f} vs {t.loc['snapshot_xgb', 'pr_auc']:.3f}")
        return r
    k1, k2 = checks(ct1, ab1, pd.read_csv(V1 / "m4" / "generalization_runs.csv").groupby(
        ["split", "model", "setting"]).macro_f1.mean().reset_index(), tb1), \
        checks(ct2, ab2, pd.read_csv(V2 / "m4" / "generalization_runs.csv").groupby(
            ["split", "model", "setting"]).macro_f1.mean().reset_index(), tb2)
    md += ["", "## c) Do the v1 conclusions hold in v2?", "", "| Conclusion | v1 | v2 |", "|---|---|---|"]
    yn = lambda b: "**holds**" if b else "**does not hold**"
    for key in k1:
        md.append(f"| {key} | {yn(k1[key][0])} ({k1[key][1]}) | {yn(k2[key][0])} ({k2[key][1]}) |")
    pd.DataFrame({"v1_holds": {k: v[0] for k, v in k1.items()}, "v1": {k: v[1] for k, v in k1.items()},
                  "v2_holds": {k: v[0] for k, v in k2.items()}, "v2": {k: v[1] for k, v in k2.items()}}).to_csv(OUT / "conclusions.csv")

    # ---------------------------------------------------------------- d) v2-only analyses
    cost = cost_matrix(c2, classes)
    nb, merge = int(c2.ece_bins), [classes.index(c) for c in c2.data.merged_failure_classes]
    y = s2.y.to_numpy()
    origin = s2.attempt_origin.fillna("trigger").to_numpy()
    mech = s2.mechanism.to_numpy()
    cache = V2 / "cache"
    models = {"snapshot_xgb": (cache / "xgb_runs", "snapshot_xgb_weighted_s{}.npz", "xgb"),
              "history_xgb": (cache / "ablation_runs", "full_s{}.npz", "xgb"),
              "history_xgb_unweighted": (cache / "xgb_runs", "history_xgb_none_s{}.npz", "xgb"),
              "gru": (cache / "seq_runs", "wce_gru_s{}.npz", "seq")}
    rows = []
    for m, (d, pat, kind) in models.items():
        for seed in range(int(c2.metrics.n_seeds)):
            p = d / pat.format(seed)
            if not p.exists():
                continue
            zv, zt, iv, it, _ = load_run(p, kind)
            subsets = {"all test attempts": np.ones(len(it), bool),
                       "without ltm_kept_candidates": origin[it] != "ltm_kept_candidates",
                       "LTM: all": mech[it] == "ltm",
                       "LTM: trigger only": (mech[it] == "ltm") & (origin[it] != "ltm_kept_candidates"),
                       "LTM: ltm_kept_candidates only": (mech[it] == "ltm") & (origin[it] == "ltm_kept_candidates")}
            for name, msk in subsets.items():
                if msk.sum() == 0:
                    continue
                met, _, _ = score(zv, zt, y[iv], y[it], classes, cost, nb, merge, msk)
                rows.append({"model": m, "subset": name, "seed": seed, "n": int(msk.sum()), **met})
    kept = pd.DataFrame(rows)
    md += ["", "## d) v2-only analyses", "",
           "### Attempts opened automatically after an LTM switch (`attempt_origin == ltm_kept_candidates`)", "",
           "Same trained v2 models (calibrated on the full validation split), test rows filtered. Not retrained.", ""]
    if len(kept):
        ks = summarize(kept, ["model", "subset"], ["macro_f1", "macro_pr_auc", "cost_bayes", "n"], float(c2.metrics.ci_level))
        ks.to_csv(OUT / "ltm_kept_candidates.csv", index=False)
        md += ["| Model | Subset | n | macro-F1 | macro PR-AUC | cost |", "|---|---|---|---|---|---|"]
        for _, r in ks.iterrows():
            md.append(f"| {r.model} | {r.subset} | {r.n:.0f} | {fmt(r.macro_f1, r.macro_f1_ci)} | "
                      f"{fmt(r.macro_pr_auc, r.macro_pr_auc_ci)} | {fmt(r.cost_bayes, r.cost_bayes_ci)} |")
    ltm = s2[s2.mechanism == "ltm"]
    ct = pd.crosstab(ltm.attempt_origin.fillna("trigger"), ltm.y_label)
    md += ["", "LTM class balance by origin (all Task-A samples, v2): count (% of the row)", "",
           "| Origin | " + " | ".join(classes) + " | n |", "|---|" + "---|" * (len(classes) + 1)]
    for o, r in ct.iterrows():
        md.append(f"| {o} | " + " | ".join(f"{r.get(c, 0):,} ({100 * r.get(c, 0) / r.sum():.1f} %)" for c in classes)
                  + f" | {r.sum():,} |")
    tl = s2[s2.y_label == "TOO_LATE"]
    cov = tl.groupby(["mechanism", tl.attempt_coverage.fillna("UNKNOWN")]).size().unstack(fill_value=0)
    for c in ("AVOIDABLE", "MARGINAL", "UNAVOIDABLE"):
        if c not in cov.columns:
            cov[c] = 0
    umm = um2.groupby(level=0).sum()
    md += ["", "### TOO_LATE attempts by coverage class (v2)", "",
           "AVOIDABLE: the best cell's 200 ms-averaged SINR stayed >= Qout over [T310 start − 200 ms, RLF]; "
           "UNAVOIDABLE: it never reached Qout; MARGINAL: in between (sim_v2/hosim/labeling.py).", "",
           "| Mechanism | TOO_LATE n | AVOIDABLE | MARGINAL | UNAVOIDABLE | other / unknown | TOO_LATE per UE-min | AVOIDABLE per UE-min |",
           "|---|---|---|---|---|---|---|---|"]
    for m, r in cov.iterrows():
        n = r.sum()
        other = n - r.AVOIDABLE - r.MARGINAL - r.UNAVOIDABLE
        md.append(f"| {m} | {n:,} | {r.AVOIDABLE:,} ({100 * r.AVOIDABLE / n:.1f} %) | {r.MARGINAL:,} ({100 * r.MARGINAL / n:.1f} %) | "
                  f"{r.UNAVOIDABLE:,} ({100 * r.UNAVOIDABLE / n:.1f} %) | {other:,} | {n / umm[m]:.2f} | {r.AVOIDABLE / umm[m]:.2f} |")
    cov.to_csv(OUT / "too_late_coverage.csv")
    (V2 / "V1_VS_V2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()

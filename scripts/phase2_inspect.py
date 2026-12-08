"""Phase 2, milestone 1: dataset inspection, leakage probe, splits, duplicate check, class balance.

  python scripts/phase2_inspect.py
Writes results/phase2/m1/{summary.md, class_balance.csv, leakage_probe.csv, split_counts.csv, duplicates.json}.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from phase2.data import ROOT, context_columns, load_phase2_config, load_raw, load_windows, select_samples
from phase2.splits import duplicate_report, generalization_splits, main_split, window_hashes


def md(df: pd.DataFrame) -> str:
    """Small markdown table without the optional `tabulate` dependency."""
    df = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def leakage_probe(s: pd.DataFrame, split: pd.Series, cols: list[str], seed: int) -> pd.DataFrame:
    """Macro-F1 of a depth-4 tree on ONE column (train -> test), against the same tree on the column with
    its values shuffled (n_perm times). A balanced tree that only mixes the frequent classes already scores
    well above the majority baseline, so the shuffled column is the reference: a non-feature column clearly
    above its shuffled copies carries label information a model could exploit."""
    tr, te = (split == "train").to_numpy(), (split == "test").to_numpy()
    y = s.y.to_numpy()
    rng = np.random.default_rng(seed)
    n_perm = 5

    def score(x):
        clf = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=seed).fit(x[tr], y[tr])
        return f1_score(y[te], clf.predict(x[te]), average="macro")

    out = []
    for c in cols:
        x = s[c]
        x = x.astype("category").cat.codes if x.dtype == object or str(x.dtype) in ("str", "string") else x
        x = x.fillna(-1).to_numpy(float).reshape(-1, 1)
        perm = [score(rng.permutation(x)) for _ in range(n_perm)]
        f = score(x)
        out.append({"column": c, "macro_f1_test": f, "shuffled_mean": np.mean(perm), "shuffled_max": np.max(perm),
                    "excess_over_shuffled_max": f - np.max(perm)})
    return pd.DataFrame(out).sort_values("excess_over_shuffled_max", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg_path = ap.parse_args().config
    cfg = load_phase2_config(cfg_path)
    out = ROOT / cfg.output_dir / "m1"
    out.mkdir(parents=True, exist_ok=True)
    classes = list(cfg.data.classes)

    raw = load_raw(cfg)
    s, filt = select_samples(raw, cfg)
    W, C = load_windows(s, dtype=np.float16)
    rep = ["# Phase 2 — milestone 1: dataset inspection\n"]

    # --- format -------------------------------------------------------------
    eps = raw.drop_duplicates(["source", "episode_id"])
    rep.append("## Format\n")
    rep.append(f"- Sources: {', '.join(cfg.data.sources[i]['name'] for i in range(len(cfg.data.sources)))}; "
               f"{len(eps)} episodes, {raw.seed.nunique()} distinct simulator seeds, ISD {sorted(raw.isd_m.unique())} m, "
               f"{eps.duration_s.iloc[0]:.0f} s each, 50 UEs.")
    rep.append(f"- Windows: {W.shape[1]} steps x {W.shape[2]} cells (serving + top-{W.shape[2]-1} by L3) x "
               f"{W.shape[3]} features (L1 RSRP, L3 RSRP, SINR); 10 ms sampling = {W.shape[1]*10/1000:.1f} s; "
               f"L3 updates every 40 ms (stair-steps), L1 is a 40 ms moving average sampled every 10 ms.")
    rep.append(f"- Non-finite values in selected windows: {int((~np.isfinite(W)).sum())}.")
    rep.append(f"- Context: speed_kmh, heading_rad, mechanism, {sum(c.startswith('p_') for c in s.columns)} "
               f"mechanism-parameter columns (NaN for other mechanisms' parameters).\n")
    rep.append("Rows kept by each filter (all decision events -> Task-A samples):\n")
    rep.append(md(pd.concat([pd.DataFrame([("all decision-event rows", len(raw))], columns=filt.columns), filt])))

    # --- labels ---------------------------------------------------------------
    att = raw[raw.event == cfg.data.decision_event]
    excl = att.label.value_counts().rename("count").to_frame()
    excl["used_as"] = [cfg.data.label_map.get(l, None) or "excluded" for l in excl.index]
    rep.append("\n## Labels of all ATTEMPT rows (before filtering)\n")
    rep.append(md(excl.rename_axis("phase1_label")))

    edges = [0, 10, 45, 90, 1000]
    s["speed_class"] = pd.cut(s.speed_kmh, edges, right=False, labels=["<10", "10-45", "45-90", ">=90"])
    bal = s.pivot_table(index=["mechanism", "speed_class"], columns="y_label", values="y", aggfunc="count",
                        fill_value=0, observed=True)[classes]
    bal.to_csv(out / "class_balance.csv")
    tot = s.pivot_table(index="mechanism", columns="y_label", values="y", aggfunc="count", fill_value=0)[classes]
    tot.loc["all"] = tot.sum()
    rep.append("\n## Task-A class counts (after filtering)\n")
    rep.append(md(tot.rename_axis("mechanism")))
    rep.append("\nBy mechanism and speed class:\n")
    rep.append(md(bal))
    rep.append(f"\nMerged 3-class variant: {s.y3_label.value_counts().to_dict()}")
    by_src = s.pivot_table(index="source", columns="y_label", values="y", aggfunc="count", fill_value=0)[classes]
    rep.append("\nBy source dataset:\n")
    rep.append(md(by_src.rename_axis("source")))

    # --- splits ---------------------------------------------------------------
    split = main_split(s, cfg)
    sc = s.assign(split=split).pivot_table(index="split", columns="y_label", values="y", aggfunc="count",
                                           fill_value=0)[classes]
    sc["groups"] = s.assign(split=split).groupby("split").env_group.nunique()
    sc.to_csv(out / "split_counts.csv")
    rep.append(f"\n## Main split (group = {cfg.split.group_by}, stratified by {list(cfg.split.stratify_by)})\n")
    rep.append(md(sc.rename_axis("split")))
    gen = generalization_splits(s, cfg, split)
    rows = []
    for name, g in gen.items():
        c = g.value_counts()
        rows.append({"split": name, **{k: int(c.get(k, 0)) for k in ["train", "val", "test", "unused"]}})
    rep.append("\nGeneralisation splits (rows):\n")
    rep.append(md(pd.DataFrame(rows)))

    # --- duplicates -------------------------------------------------------------
    h = window_hashes(W, C)
    dup = {"main": duplicate_report(s, split, h)}
    alt = main_split(s, load_phase2_config(cfg_path, overrides={"split": {"group_by": "episode"}}))
    dup["if grouped by episode instead of seed"] = duplicate_report(s, alt, h)
    alt = main_split(s, load_phase2_config(cfg_path, overrides={"split": {"group_by": "trajectory"}}))
    dup["if grouped by trajectory (seed+UE)"] = duplicate_report(s, alt, h)
    (out / "duplicates.json").write_text(json.dumps(dup, indent=2))
    rep.append("\n## Duplicate check\n")
    rep.append(md(pd.DataFrame(dup).T.rename_axis("split rule")))

    # --- leakage probe ------------------------------------------------------------
    probe_cols = ["t_s", "ue", "serving", "target", "window_valid_steps", "mobility_model", "speed_now_mps",
                  "speed_kmh", "heading_rad", "mechanism", "env_group"]
    probe_cols += [c for c in context_columns(s, cfg) if c.startswith("p_") and s[c].nunique() > 1]
    probe = leakage_probe(s, split, probe_cols, int(cfg.seed))
    probe["is_feature"] = probe.column.isin(context_columns(s, cfg))
    probe.to_csv(out / "leakage_probe.csv", index=False)
    rep.append("\n## Single-column leakage probe (depth-4 tree, macro-F1 on test)\n")
    rep.append(md(probe.round(3)))

    # --- run proposal ------------------------------------------------------------
    per_ep = s.groupby(["mechanism", "y_label"]).size().unstack(fill_value=0)[classes]
    n_ep = s.groupby("mechanism").apply(lambda g: g[["source", "episode_id"]].drop_duplicates().shape[0])
    rate = per_ep.div(n_ep, axis=0)
    rate.to_csv(out / "rate_per_episode.csv")
    rep.append("\n## Samples per 60 s episode (50 UEs)\n")
    rep.append(md(rate.round(1).rename_axis("mechanism")))
    need = int(cfg.data.min_class_count) / cfg.split.fractions.train
    rows = []
    for cls in classes:
        r = rate[cls].sum() / len(rate)
        rows.append({"class": cls, "per_episode_avg_over_mechanisms": round(r, 1),
                     "episodes_for_500_in_train": math.ceil(need / r) if r > 0 else "never"})
    rep.append(f"\nEpisodes needed (all mechanisms mixed) for {cfg.data.min_class_count} training samples "
               f"per class at a 70 % train share:\n")
    rep.append(md(pd.DataFrame(rows)))

    (out / "summary.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()

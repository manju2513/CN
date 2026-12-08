"""Summarise results_v2/*.csv (from validate_v2.py) into results_v2/VALIDATION_TABLES.md and figures."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).resolve().parent.parent / "results_v2"
RATIOS = ["success_ratio", "too_late_ratio", "too_early_ratio", "wrong_cell_ratio", "ping_pong_ratio"]
RATES = ["attempts_per_ue_min", "too_late_per_ue_min", "rlf_per_ue_min", "rlf_unavoidable_per_ue_min",
         "mro_too_late_per_ue_min", "mro_too_early_per_ue_min", "mro_wrong_cell_per_ue_min", "mean_sinr_dB"]
SHORT = {"success_ratio": "success", "too_late_ratio": "too-late", "too_early_ratio": "too-early",
         "wrong_cell_ratio": "wrong-cell", "ping_pong_ratio": "ping-pong", "attempts_per_ue_min": "attempts/UE-min",
         "too_late_per_ue_min": "too-late/UE-min", "rlf_per_ue_min": "RLF/UE-min",
         "rlf_unavoidable_per_ue_min": "unavoidable RLF/UE-min", "mro_too_late_per_ue_min": "MRO too-late/UE-min",
         "mro_too_early_per_ue_min": "MRO too-early/UE-min", "mro_wrong_cell_per_ue_min": "MRO wrong-cell/UE-min",
         "mean_sinr_dB": "mean SINR dB", "prep_released_ratio": "prep-released",
         "too_late_lateness_median_s": "TL trigger lateness s", "rlf_avoidable_per_ue_min": "avoidable RLF/UE-min",
         "rlf_marginal_per_ue_min": "marginal RLF/UE-min"}


def table(df: pd.DataFrame, by: list[str], cols: list[str], fmt: str = "{:.3f}") -> str:
    g = df.groupby(by, sort=False)[cols].agg(["mean", "sem"])
    head = "| " + " | ".join(by + [SHORT.get(c, c) for c in cols]) + " |"
    sep = "|" + "---|" * (len(by) + len(cols))
    lines = [head, sep]
    for idx, row in g.iterrows():
        idx = idx if isinstance(idx, tuple) else (idx,)
        cells = [str(i) for i in idx]
        for c in cols:
            m, s = row[(c, "mean")], row[(c, "sem")]
            cells.append("–" if not np.isfinite(m) else (fmt.format(m) + (f" ± {s:.3f}" if np.isfinite(s) and s > 0 else "")))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    md = ["# sim-v2 validation tables", "",
          "original = config/default.yaml; corrected = + config/corrected.yaml (command_delivery: bler_curve).",
          "Values: mean ± standard error over seeds. Ratios are per resolved attempt; rates per UE-minute.", ""]
    f = OUT / "mechanisms.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[d.group == "all"]
        md += ["## 1. Mechanisms x speed (3 seeds, 50 UEs, 60 s; 3 km/h 180 s)", "",
               "### Outcome ratios (per attempt)", "", table(d, ["mechanism", "speed", "config"], RATIOS + ["prep_released_ratio"]), "",
               "### Rates per UE-minute, SINR", "", table(d, ["mechanism", "speed", "config"], RATES), "",
               "### Avoidable vs unavoidable", "",
               table(d, ["mechanism", "speed", "config"], ["rlf_avoidable_per_ue_min", "rlf_marginal_per_ue_min",
                                                           "rlf_unavoidable_per_ue_min", "too_late_lateness_median_s"]), ""]
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
        for ax, m in zip(axs, ["a3", "cho", "ltm"]):
            for c, col in (("original", "#999999"), ("corrected", "#257de0")):
                s = d[(d.mechanism == m) & (d.config == c)].groupby("speed").too_late_ratio.mean()
                ax.plot(s.index, s.values, marker="o", color=col, label=f"{c}: too-late")
                s2 = d[(d.mechanism == m) & (d.config == c)].groupby("speed").success_ratio.mean()
                ax.plot(s2.index, s2.values, marker="s", ls="--", color=col, label=f"{c}: success")
            if m == "a3":
                for c, col in (("original", "#999999"), ("corrected", "#257de0")):
                    dd = d[(d.mechanism == m) & (d.config == c)].copy()
                    dd["fail"] = dd.too_late_ratio + dd.too_early_ratio + dd.wrong_cell_ratio
                    s3 = dd.groupby("speed").fail.mean()
                    ax.plot(s3.index, s3.values, marker="^", ls=":", color=col, label=f"{c}: all failures (TL+TE+WC)")
                ax.plot([3, 30, 60, 120], [0.038, 0.193, 0.349, 0.492], "k-", lw=1, marker="x",
                        label="TR 36.839 hotspot HOF, Set 2\n(TTT 160 ms, 3 dB; avg. of companies)")
            ax.set_title(m.upper(), loc="left")
            ax.set_xlabel("UE speed (km/h)")
            ax.grid(alpha=0.3)
        axs[0].set_ylabel("share of attempts")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        fig.savefig(OUT / "mechanisms_v2.png", dpi=130)
    for part, title in (("load", "2. Load and inter-site shadowing correlation (A3, default speed mix, 5 seeds)"),
                        ("ablation", "3. Ablations (A3, default speed mix, 5 seeds)")):
        f = OUT / f"{part}.csv"
        if f.exists():
            d = pd.read_csv(f)
            d = d[d.group == "all"]
            md += [f"## {title}", "", table(d, ["variant", "config"], RATIOS), "",
                   table(d, ["variant", "config"], RATES), ""]
    f = OUT / "sweep.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[d.group == "all"]
        md += ["## 4. A3 TTT and offset sweeps (2 seeds)", "",
               table(d, ["sweep", "speed", "value", "config"], ["success_ratio", "too_late_ratio", "ping_pong_ratio",
                                                                "attempts_per_ue_min", "rlf_per_ue_min"]), ""]
    (OUT / "VALIDATION_TABLES.md").write_text("\n".join(md), encoding="utf-8")
    print("written", OUT / "VALIDATION_TABLES.md")


if __name__ == "__main__":
    main()

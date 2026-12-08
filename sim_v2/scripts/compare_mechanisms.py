"""A3 vs CHO vs LTM at default parameters, per UE speed (milestone 3).

All UEs in a run share one speed; `--seeds` x 50 UEs x `--duration` s (3 km/h runs 3x longer).
Writes results/sanity/mechanisms.csv and mechanisms.png.
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hosim.experiment import run_many

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "sanity"
SPEEDS = [3, 30, 60, 120]
MECHS = [("a3", "Legacy A3"), ("cho", "CHO"), ("ltm", "LTM")]
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = [
    ("hof_ratio", "HOF / executed handovers"),
    ("rlf_per_ue_min", "RLF per UE-minute"),
    ("too_late_ratio", "too-late / attempts"),
    ("ping_pong_ratio", "ping-pong / attempts"),
    ("interruption_ms_per_ue_s", "HO interruption (ms per UE-s)"),
    ("total_interruption_ms_per_ue_s", "HO interruption + RLF/HOF outage (ms per UE-s)"),
    ("mean_throughput_Mbps", "mean throughput (Mbit/s)"),
    ("reserved_cells_avg", "reserved target cells per UE"),
    ("signalling_per_ue_s", "signalling msgs per UE-s (MR + prep + RRC + L1 rep.)"),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--duration", type=float, default=60.0)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for m, _ in MECHS:
        for v in SPEEDS:
            ov = {"handover": {"mechanism": m}, "mobility": {"speed_kmh_choices": [v], "speed_kmh_probs": [1.0]},
                  "sim": {"duration_s": a.duration * (3 if v <= 3 else 1)}}
            jobs += [{"tag": {"mechanism": m, "speed": v}, "overrides": ov, "seed": s} for s in range(a.seeds)]
    df = run_many(jobs)
    df["signalling_per_ue_s"] = df[["mr_per_ue_s", "prep_per_ue_s", "rrc_reconfig_per_ue_s", "l1_reports_per_ue_s"]].sum(axis=1)
    df.to_csv(OUT / "mechanisms.csv", index=False)
    d = df[df.group == "all"]
    g = d.groupby(["mechanism", "speed"])[[k for k, _ in PANELS]].agg(["mean", "sem"])

    fig, axs = plt.subplots(3, 3, figsize=(13, 10))
    x = np.arange(len(SPEEDS))
    w = 0.26
    for ax, (k, name) in zip(axs.ravel(), PANELS):
        for i, (m, label) in enumerate(MECHS):
            mu = [g.loc[(m, v), (k, "mean")] for v in SPEEDS]
            se = [g.loc[(m, v), (k, "sem")] for v in SPEEDS]
            ax.bar(x + (i - 1) * w, mu, w - 0.03, yerr=se, color=COLORS[i], label=label, capsize=2,
                   error_kw={"elinewidth": 1, "ecolor": INK2})
        ax.set_xticks(x, [f"{v} km/h" for v in SPEEDS])
        ax.set_title(name, loc="left", fontsize=9, color=INK)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"A3 vs CHO vs LTM at default parameters; mean ± s.e. over {a.seeds} seeds, 50 UEs",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "mechanisms.png", dpi=130)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(d.groupby(["speed", "mechanism"])[[k for k, _ in PANELS]].mean().astype(float).round(3))


if __name__ == "__main__":
    main()

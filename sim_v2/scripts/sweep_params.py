"""A3 sanity sweep: TTT and A3 offset at 3, 30, 60 and 120 km/h.

All UEs in a run share one speed (default mobility-model mix). Each point: `--seeds` runs,
50 UEs; 3 km/h runs last 3x longer so they see enough handovers.
Writes results/sanity/a3_sweep.csv and a3_sweep.png.

Usage: python scripts/sweep_params.py [--seeds 3] [--duration 60] [--tag default] [--set handover.command_delivery=always]
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from hosim.config import deep_merge
from hosim.experiment import run_many

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "sanity"
SPEEDS = [3, 30, 60, 120]
TTTS = [40, 160, 320, 640, 1280]
OFFSETS = [0.0, 2.0, 4.0, 6.0, 8.0]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("ping_pong_ratio", "ping-pong / attempts"), ("too_late_ratio", "too-late / attempts"),
           ("too_early_ratio", "too-early + wrong-cell / attempts"), ("rlf_per_ue_min", "RLF per UE-minute"),
           ("ho_per_ue_s", "handovers per UE-second")]


def parse_set(items: list[str]) -> dict:
    out: dict = {}
    for it in items:
        key, val = it.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def jobs_for(seeds: int, duration: float, extra: dict) -> list[dict]:
    jobs = []
    for v in SPEEDS:
        base = {"mobility": {"speed_kmh_choices": [v], "speed_kmh_probs": [1.0]},
                "sim": {"duration_s": duration * (3 if v <= 3 else 1)}}
        base = deep_merge(base, extra)
        for ttt in TTTS:
            ov = deep_merge(base, {"handover": {"a3": {"time_to_trigger_ms": ttt}}})
            jobs += [{"tag": {"sweep": "ttt", "speed": v, "value": ttt}, "overrides": ov, "seed": s} for s in range(seeds)]
        for off in OFFSETS:
            ov = deep_merge(base, {"handover": {"a3": {"a3_offset_dB": off}}})
            jobs += [{"tag": {"sweep": "offset", "speed": v, "value": off}, "overrides": ov, "seed": s} for s in range(seeds)]
    return jobs


def plot(df: pd.DataFrame, path: pathlib.Path, title: str) -> None:
    d = df[df.group == "all"].copy()
    d["too_early_ratio"] = d["too_early_ratio"] + d["wrong_cell_ratio"]
    g = d.groupby(["sweep", "speed", "value"])[[m for m, _ in METRICS]].agg(["mean", "sem"])
    fig, axs = plt.subplots(2, len(METRICS), figsize=(3.4 * len(METRICS), 6.4), sharex="row")
    for r, (sweep, xlabel) in enumerate((("ttt", "time-to-trigger (ms)"), ("offset", "A3 offset (dB), hysteresis 1 dB"))):
        for c, (m, name) in enumerate(METRICS):
            ax = axs[r, c]
            for i, v in enumerate(SPEEDS):
                s = g.loc[(sweep, v)]
                ax.errorbar(s.index, s[(m, "mean")], yerr=s[(m, "sem")], color=SERIES[i], lw=2, marker="o", ms=4,
                            capsize=2, label=f"{v} km/h")
            if sweep == "ttt":
                ax.set_xscale("log")
                ax.set_xticks(TTTS, [str(t) for t in TTTS])
            ax.set_title(name, loc="left", color=INK, fontsize=9)
            ax.set_xlabel(xlabel, color=INK2, fontsize=8)
            ax.grid(True, color=GRID, lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8)
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--tag", default="default")
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. handover.command_delivery=always")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    extra = parse_set(a.set)
    df = run_many(jobs_for(a.seeds, a.duration, extra))
    df.to_csv(OUT / f"a3_sweep_{a.tag}.csv", index=False)
    label = ", ".join(a.set) if a.set else "default config"
    plot(df, OUT / f"a3_sweep_{a.tag}.png",
         f"Legacy A3 sweep ({label}); mean ± s.e. over {a.seeds} seeds, 50 UEs; TTT sweep at offset 2 dB, "
         f"offset sweep at TTT 160 ms")
    t = df[df.group == "all"].groupby(["sweep", "speed", "value"])[
        ["ping_pong_ratio", "too_late_ratio", "too_early_ratio", "wrong_cell_ratio", "rlf_per_ue_min", "ho_per_ue_s", "attempts"]
    ].mean().astype(float).round(3)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 100)
    print(t)


if __name__ == "__main__":
    main()

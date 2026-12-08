"""Which modelling factor drives radio link failures under legacy A3? (milestone 2 diagnostic)

Each variant changes ONE thing from the default config; 2 seeds x 60 s x 50 UEs.
Output: results/m2/ablation.csv and a printed summary.
"""

from __future__ import annotations

import pathlib

import pandas as pd

from hosim.experiment import run_many

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "m2"

VARIANTS = {
    "default (cmd: per transmission)": {},
    "cmd: T310 not running (old default)": {"handover": {"command_delivery": "t310_not_running"}},
    "cmd: source SINR >= Qout": {"handover": {"command_delivery": "source_sinr_above_qout"}},
    "cmd: always delivered": {"handover": {"command_delivery": "always"}},
    "LOS: all NLOS (no LOS flips)": {"channel": {"los": {"mode": "all_nlos"}}},
    "no fast fading": {"channel": {"fast_fading": {"enabled": False}}},
    "no shadowing": {"channel": {"shadowing": {"enabled": False}}},
    "no Manhattan UEs": {"mobility": {"model_mix": {"straight_line": 0.5, "random_waypoint": 0.5, "manhattan": 0.0}}},
    "load 0.5": {"deployment": {"cell_load": 0.5}},
    "shadowing decorrelation x5 (50/65 m)": {"channel": {"shadowing": {"decorrelation_distance_m": {
        "UMi_street_canyon": {"LOS": 50.0, "NLOS": 65.0}}}}},
    "Qout/Qin -10/-8 dB": {"rlf": {"sinr_qout_dB": -10.0, "sinr_qin_dB": -8.0}, "handover": {"hof_sinr_threshold_dB": -10.0}},
}
COLS = ["rlf_per_ue_min", "too_late_ratio", "too_early_ratio", "ping_pong_ratio", "hof_ratio", "ho_per_ue_s",
        "mean_sinr_dB"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [{"tag": {"variant": name}, "overrides": ov, "seed": seed}
            for name, ov in VARIANTS.items() for seed in (1, 2)]
    df = run_many(jobs)
    df.to_csv(OUT / "ablation.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    for group in ["all", ">90 km/h", "10-45 km/h"]:
        t = df[df.group == group].groupby("variant", sort=False)[COLS].mean().astype(float).round(3)
        print(f"\n=== {group} ===\n{t}")


if __name__ == "__main__":
    main()

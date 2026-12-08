"""sim-v2 validation: rerun the Phase 1 experiments for the ORIGINAL and the CORRECTED configuration.

Configurations
  original   config/default.yaml unchanged (command_delivery: per_transmission)
  corrected  config/default.yaml + config/corrected.yaml (command_delivery: bler_curve)

Parts (each writes results_v2/<part>.csv; nothing in results/ is touched)
  mechanisms  A3 / CHO / LTM x speed 3/30/60/120 km/h          (--seeds, 3 km/h runs 3x longer)
  load        default speed mix, A3: cell_load 1.0 / 0.75 / 0.5, inter-site shadowing corr. 0.5
  ablation    default speed mix, A3: one change at a time (5 seeds)
  sweep       A3 TTT and offset sweeps x speed                    (--sweep-seeds)

Usage: python scripts/validate_v2.py [--parts mechanisms,load,ablation,sweep] [--seeds 3] [--sweep-seeds 2]
"""

from __future__ import annotations

import argparse
import pathlib

import pandas as pd
import yaml

from hosim.config import deep_merge
from hosim.experiment import run_many

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results_v2"
CORRECTED = ROOT / "config" / "corrected.yaml"
CONFIGS = {"original": {}, "corrected": yaml.safe_load(CORRECTED.read_text(encoding="utf-8"))}
SPEEDS = [3, 30, 60, 120]


def speed_ov(v: float, duration: float = 60.0) -> dict:
    return {"mobility": {"speed_kmh_choices": [v], "speed_kmh_probs": [1.0]},
            "sim": {"duration_s": duration * (3 if v <= 3 else 1)}}


def part_mechanisms(seeds: int) -> list[dict]:
    jobs = []
    for cname, cov in CONFIGS.items():
        for m in ("a3", "cho", "ltm"):
            for v in SPEEDS:
                ov = deep_merge(deep_merge(cov, speed_ov(v)), {"handover": {"mechanism": m}})
                jobs += [{"tag": {"config": cname, "mechanism": m, "speed": v}, "overrides": ov, "seed": s}
                         for s in range(seeds)]
    return jobs


def part_load(seeds: int) -> list[dict]:
    variants = {"load 1.0": {}, "load 0.75": {"deployment": {"cell_load": 0.75}},
                "load 0.5": {"deployment": {"cell_load": 0.5}},
                "inter-site shadowing corr 0.5": {"channel": {"shadowing": {"inter_site_correlation": 0.5}}}}
    return [{"tag": {"config": c, "variant": n}, "overrides": deep_merge(cov, ov), "seed": s}
            for c, cov in CONFIGS.items() for n, ov in variants.items() for s in range(1, seeds + 1)]


def part_ablation(seeds: int) -> list[dict]:
    variants = {
        "baseline": {},
        "cmd: always delivered": {"handover": {"command_delivery": "always"}},
        "no fast fading": {"channel": {"fast_fading": {"enabled": False}}},
        "no shadowing": {"channel": {"shadowing": {"enabled": False}}},
        "LOS: all NLOS": {"channel": {"los": {"mode": "all_nlos"}}},
        "LOS transition 30 m": {"channel": {"los": {"transition_distance_m": 30.0}}},
        "L3 filter k=1": {"measurement": {"l3": {"filter_coefficient_k": 1}}},
    }
    return [{"tag": {"config": c, "variant": n}, "overrides": deep_merge(cov, ov), "seed": s}
            for c, cov in CONFIGS.items() for n, ov in variants.items() for s in range(1, seeds + 1)]


def part_sweep(seeds: int) -> list[dict]:
    jobs = []
    for c, cov in CONFIGS.items():
        for v in SPEEDS:
            base = deep_merge(cov, speed_ov(v))
            for ttt in (40, 160, 320, 640, 1280):
                ov = deep_merge(base, {"handover": {"a3": {"time_to_trigger_ms": ttt}}})
                jobs += [{"tag": {"config": c, "sweep": "ttt", "speed": v, "value": ttt}, "overrides": ov, "seed": s}
                         for s in range(seeds)]
            for off in (0.0, 2.0, 4.0, 6.0, 8.0):
                ov = deep_merge(base, {"handover": {"a3": {"a3_offset_dB": off}}})
                jobs += [{"tag": {"config": c, "sweep": "offset", "speed": v, "value": off}, "overrides": ov, "seed": s}
                         for s in range(seeds)]
    return jobs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parts", default="mechanisms,load,ablation,sweep")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--ablation-seeds", type=int, default=5)
    p.add_argument("--sweep-seeds", type=int, default=2)
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    builders = {"mechanisms": (part_mechanisms, a.seeds), "load": (part_load, a.ablation_seeds),
                "ablation": (part_ablation, a.ablation_seeds), "sweep": (part_sweep, a.sweep_seeds)}
    for part in a.parts.split(","):
        fn, n = builders[part]
        jobs = fn(n)
        print(f"{part}: {len(jobs)} runs", flush=True)
        df = run_many(jobs, workers=a.workers)
        df.to_csv(OUT / f"{part}.csv", index=False)
        print(f"{part}: written {OUT / (part + '.csv')}", flush=True)


if __name__ == "__main__":
    main()

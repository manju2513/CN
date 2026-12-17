"""Phase 5 seed blocks and the development seed inventory.

Final test seeds:  final_test_base + scenario_stride * scenario_index + e   (e < final_test_episodes)
Tuning seeds:      tuning_base     + scenario_stride * scenario_index + e   (per-scenario baselines on new scenarios)
Timing seeds:      timing_base     + scenario_stride * k + e                (M0 runtime measurement only)
Legacy seeds:      legacy_base + e

Development inventory: every simulator seed that Phases 1-4 used, from two sources that must agree:
  observed  seeds found in result files (episode indexes, episode CSVs, job-cache JSONs)
  formulas  the Phase 3 seed formulas (tuning, agent training, evaluation, normaliser, validation) at their
            maximum extent in config/phase3.yaml + phase4.yaml, and the sim_v2 default seed.
"""

from __future__ import annotations

import glob
import json
import pathlib

import numpy as np
import pandas as pd

from controller.simpath import ROOT


def final_test_seeds(p5, sc: dict, n: int | None = None) -> list[int]:
    s = p5.seeds
    k = int(s.final_test_episodes) if n is None else int(n)
    if k > int(s.final_test_episodes):
        raise ValueError(f"only {s.final_test_episodes} final-test episodes per scenario are frozen")
    return [int(s.final_test_base) + int(s.scenario_stride) * int(sc["index"]) + e for e in range(k)]


def tuning_seeds(p5, sc: dict) -> list[int]:
    s = p5.seeds
    return [int(s.tuning_base) + int(s.scenario_stride) * int(sc["index"]) + e for e in range(int(s.tuning_episodes))]


def timing_seeds(p5, k: int, n: int) -> list[int]:
    s = p5.seeds
    return [int(s.timing_base) + int(s.scenario_stride) * int(k) + e for e in range(int(n))]


def legacy_seeds(p5) -> list[int]:
    return [int(p5.seeds.legacy_base) + e for e in range(int(p5.seeds.legacy_episodes))]


def block_ranges(p5, n_scenarios: int) -> dict[str, tuple[int, int]]:
    """Inclusive [lo, hi] of every Phase 5 block."""
    s = p5.seeds
    st = int(s.scenario_stride)
    return {"final_test": (int(s.final_test_base), int(s.final_test_base) + st * (n_scenarios - 1) + int(s.final_test_episodes) - 1),
            "tuning": (int(s.tuning_base), int(s.tuning_base) + st * (n_scenarios - 1) + int(s.tuning_episodes) - 1),
            "timing": (int(s.timing_base), int(s.timing_base) + st * (n_scenarios - 1) + int(s.final_test_episodes) - 1),
            "legacy": (int(s.legacy_base), int(s.legacy_base) + int(s.legacy_episodes) - 1)}


# ------------------------------------------------------------------ development inventory
def observed_seeds() -> dict[str, set[int]]:
    """Seeds found in result files, by source."""
    out: dict[str, set[int]] = {"episode_indexes": set(), "episode_csvs": set(), "job_caches": set()}
    roots = [ROOT / "results", ROOT / "sim_v2" / "results_v2"]
    for r in roots:
        for f in glob.glob(str(r / "**" / "episodes.csv"), recursive=True) + \
                glob.glob(str(r / "**" / "index.csv"), recursive=True):
            try:
                d = pd.read_csv(f)
            except Exception:
                continue
            if "seed" in d.columns:
                out["episode_indexes"] |= set(d["seed"].dropna().astype(np.int64).tolist())
        for f in glob.glob(str(r / "**" / "*episodes*.csv"), recursive=True):
            try:
                d = pd.read_csv(f, usecols=lambda c: c in ("seed", "eval_seed"))
            except Exception:
                continue
            for c in d.columns:
                out["episode_csvs"] |= set(d[c].dropna().astype(np.int64).tolist())
    for d in glob.glob(str(ROOT / "results" / "**" / "job_cache*"), recursive=True):
        for f in glob.glob(str(pathlib.Path(d) / "**" / "*.json"), recursive=True):
            try:
                r = json.loads(pathlib.Path(f).read_text())
            except Exception:
                continue
            if isinstance(r, dict) and r.get("seed") is not None:
                try:
                    out["job_caches"].add(int(r["seed"]))
                except (TypeError, ValueError):
                    pass
    return out


def formula_ranges(p3, p4, n_phase3_scenarios: int) -> dict[str, tuple[int, int]]:
    """Inclusive seed ranges implied by the Phase 3 / 4 seed formulas at their maximum extent."""
    from controller.train import SEED_STRIDE, TRAIN_OFFSET
    s = p3.seeds
    rounds = [int(p3.m3.agents[k].rounds) for k in p3.m3.agents.keys()] + [int(p3.training.rounds)]
    max_rounds = max(rounds) + int(p4.m4.transfer.finetune_rounds) + int(p4.m4.transfer.eps_round_offset)
    n_ep = int(p3.training.episodes_per_round)
    n_seeds = max(int(s.n_training_seeds), int(p4.two_stage.n_seeds))
    tb, st = int(s.train_base), 1000
    return {
        "p3_tuning": (tb, tb + st * (n_phase3_scenarios - 1) + int(p3.tuning_episodes_per_scenario) - 1),
        "p3_p4_agent_training": (tb + TRAIN_OFFSET, tb + TRAIN_OFFSET + SEED_STRIDE * (n_seeds - 1) + max_rounds * n_ep - 1),
        "p3_p4_evaluation": (int(s.eval_base), int(s.eval_base) + st * (n_phase3_scenarios - 1) + int(p3.evaluation.episodes_per_scenario) - 1),
        "p3_normaliser": (int(s.normalizer_base), int(s.normalizer_base) + int(p3.state.normalizer.fit_episodes) - 1),
        "p3_validation": (int(s.validation_base), int(s.validation_base) + st * (n_phase3_scenarios - 1) + int(p3.training.validation_episodes) - 1),
    }


def overlap_report(final: set[int], observed: dict[str, set[int]], ranges: dict[str, tuple[int, int]],
                   extra: dict[str, set[int]], dev_max: int) -> dict:
    """-> {"ok": bool, "checks": [...]} every check must find zero shared seeds."""
    checks = []
    for name, s in {**observed, **extra}.items():
        shared = sorted(final & s)
        checks.append({"against": name, "n_dev_seeds": len(s), "min": min(s) if s else None,
                       "max": max(s) if s else None, "n_shared": len(shared), "examples": shared[:5]})
    for name, (lo, hi) in ranges.items():
        shared = sorted(x for x in final if lo <= x <= hi)
        checks.append({"against": name, "range": [lo, hi], "n_shared": len(shared), "examples": shared[:5]})
    all_dev = set().union(*observed.values(), *extra.values()) if (observed or extra) else set()
    above = sorted(x for x in all_dev if x >= dev_max)
    checks.append({"against": f"all observed development seeds < development_max ({dev_max})",
                   "n_above": len(above), "examples": above[:5]})
    form_above = {k: v for k, v in ranges.items() if v[1] >= dev_max}
    checks.append({"against": "formula ranges < development_max", "n_above": len(form_above),
                   "examples": list(form_above)[:5]})
    ok = all(c.get("n_shared", 0) == 0 and c.get("n_above", 0) == 0 for c in checks) and min(final) >= dev_max
    return {"ok": ok, "final_min": min(final), "final_max": max(final), "checks": checks}

"""Phase 5 milestone 0: freeze the method list and create the final test set.

  python scripts/phase5_freeze.py [--workers 11]

Writes
  results/phase5/manifest.json             frozen methods (every checkpoint / settings file with SHA-256 and the git
                                           commit that last changed it, agent configs, frozen shield thresholds),
                                           configs (SHA-256), the final-test seed list per scenario, other seed blocks
  results/phase5/final_test/fingerprints.csv   one row per final-test environment: trajectory SHA-256, UE speeds
  results/phase5/final_test/trajectories.npz   UE positions every trajectory_sample_s (git-ignored; regenerable)
  results/phase5/m0/seed_check.md / .json  overlap check of the final-test seeds against every development seed
Nothing here runs an evaluation episode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import controller  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from controller.config import load_phase3_config  # noqa: E402
from controller.evaluate import scenarios as p3_scenarios  # noqa: E402
from controller.evaluate import eval_seeds as p3_eval_seeds, tuning_seeds as p3_tuning_seeds  # noqa: E402
from joint.config import load_phase4_config  # noqa: E402
from phase5 import seeds as S  # noqa: E402
from phase5.config import load_phase5_config  # noqa: E402
from phase5.matrix import all_scenarios, design, job_p3  # noqa: E402

TRAJ_SAMPLE_S = 1.0     # stored trajectory resolution (the fingerprint uses every simulator step)


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def file_entry(rel: str) -> dict:
    p = ROOT / rel
    if not p.exists():
        raise FileNotFoundError(rel)
    return {"path": rel, "sha256": sha256(p), "git_commit": git("log", "-1", "--format=%H", "--", rel) or None,
            "tracked": bool(git("ls-files", rel))}


def method_mechs(p5, m) -> list[str]:
    return [x for x in p5.freeze.mechs if "mechs" not in m or x in list(m.mechs)]


def learned_entries(p5, p4, name: str, m, label_data) -> dict:
    from train_joint import shield_spec, val_probs
    out = {}
    for mech in method_mechs(p5, m):
        runs = []
        for j in p5.freeze.training_seeds:
            a_rel = str(m.agent).format(mech=mech, seed=j)
            d = torch.load(ROOT / a_rel, map_location="cpu", weights_only=False)
            assert d["mech"] == mech, (a_rel, d["mech"])
            e = {"training_seed": int(j), "agent": file_entry(a_rel), "acfg": d["acfg"], "agent_cfg": d["agent"]["cfg"],
                 "normalizer_sha256": hashlib.sha256(json.dumps(d["normalizer"], sort_keys=True, default=float)
                                                     .encode()).hexdigest(),
                 "final_round": int(d["curve"][-1]["round"]) if d.get("curve") else None}
            if "predictor" in m:
                p_rel = str(m.predictor).format(mech=mech, seed=j)
                e["predictor"] = file_entry(p_rel)
                if "shield" in m:
                    pdict = torch.load(ROOT / p_rel, map_location="cpu", weights_only=False)
                    data = label_data(mech)
                    sh = shield_spec(p4, mech, val_probs(pdict, data, str(p4.predictor.controller_calibration)),
                                     data.val.y, float(p5.freeze.shield_false_block_rate))
                    rules = list(m.shield.rules)
                    if "early" not in rules:
                        sh["thresholds"]["theta_early"] = float("inf")
                    if "late" not in rules:
                        sh["thresholds"]["theta_late"] = float("inf")
                    e["shield"] = {"rules": rules, **sh}
            runs.append(e)
        out[mech] = runs
    return out


def baseline_entries(p5, name: str, m) -> dict:
    out = {}
    for mech in method_mechs(p5, m):
        e: dict = {"kind": str(m.kind)}
        for key in ("dev_choice", "settings"):
            if key in m:
                rel = str(m[key]).format(mech=mech)
                e[key] = {**file_entry(rel), "content": json.loads((ROOT / rel).read_text())}
        if m.get("per_scenario"):
            e["per_scenario"] = ("re-tuned on Phase 5 TUNING seeds for every evaluated scenario, with the Phase 3 "
                                 "procedure and search space (config/phase3.yaml baselines); dev_choice = the Phase 3 "
                                 "choice on the Phase 3 scenarios, kept for reference")
        out[mech] = e
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    from train_joint import phase3_config
    p5, p4 = load_phase5_config(), load_phase4_config()
    p3 = load_phase3_config()
    p3m = phase3_config(p4)
    assert int(p5.matrix.n_ues) == int(p3.scenarios.n_ues), "matrix.n_ues must equal the Phase 3 n_ues"
    out = ROOT / p5.output_dir
    (out / "m0").mkdir(parents=True, exist_ok=True)
    (out / "final_test").mkdir(parents=True, exist_ok=True)
    workers = a.workers or int(p5.timing.workers)
    t0 = time.time()

    # ---------------------------------------------------------------- methods
    from joint.data import load_label_data
    from joint.predictor import FeatureScaler
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    scaler = FeatureScaler.from_dict(base["scaler"])
    cache: dict = {}

    def label_data(mech):
        if mech not in cache:
            cache[mech] = load_label_data(p4, scaler, mech if str(p4.joint.label_rows) == "mechanism" else None)
        return cache[mech]

    methods = {}
    for name, m in p5.freeze.methods.items():
        if m.family == "learned":
            methods[name] = {"family": "learned", "harness": str(m.harness),
                             **({"shield_rules": list(m.shield.rules)} if "shield" in m else {}),
                             "runs": learned_entries(p5, p4, name, m, label_data)}
        else:
            methods[name] = {"family": "baseline", "by_mech": baseline_entries(p5, name, m)}
        print(f"  {name}: frozen ({time.time() - t0:.0f} s)", flush=True)

    # ---------------------------------------------------------------- final test set
    scen = all_scenarios(p5)
    final = {sc["name"]: S.final_test_seeds(p5, sc) for sc in scen}
    final_all = {s for v in final.values() for s in v}
    assert len(final_all) == len(scen) * int(p5.seeds.final_test_episodes)
    jobs = [{"p3": job_p3(p3.to_dict(), sc), "scenario": sc, "seed": s, "sample_s": TRAJ_SAMPLE_S}
            for sc in scen for s in final[sc["name"]]]
    # development trajectories for the fingerprint check: every Phase 3 / 4 evaluation, tuning and validation seed
    dev_jobs = [{"p3": p3.to_dict(), "scenario": {**sc, "sim_overrides": {}}, "seed": s, "sample_s": TRAJ_SAMPLE_S}
                for sc in p3_scenarios(p3) for s in p3_eval_seeds(p3, sc) + p3_tuning_seeds(p3, sc)]
    from phase5.traj import trajectory_job
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(trajectory_job, jobs, chunksize=4))
        dev = list(ex.map(trajectory_job, dev_jobs, chunksize=4))
    fp = pd.DataFrame([{"scenario": r["scenario"], "scenario_index": next(s["index"] for s in scen if s["name"] == r["scenario"]),
                        "seed": r["seed"], "fingerprint": r["fingerprint"],
                        "mean_speed_kmh": float(np.mean(r["speed_kmh"]))} for r in res])
    fp.to_csv(out / "final_test" / "fingerprints.csv", index=False)
    np.savez_compressed(out / "final_test" / "trajectories.npz",
                        **{f"{r['scenario']}__{r['seed']}": r["pos"] for r in res},
                        **{f"speed__{r['scenario']}__{r['seed']}": r["speed_kmh"] for r in res})
    dev_fp = {r["fingerprint"] for r in dev}
    traj_check = {"n_final": len(res), "n_unique_final": int(fp.fingerprint.nunique()),
                  "n_dev_checked": len(dev), "n_shared_with_dev": int(fp.fingerprint.isin(dev_fp).sum())}
    print(f"  trajectories: {traj_check} ({time.time() - t0:.0f} s)", flush=True)

    # ---------------------------------------------------------------- overlap check
    obs = S.observed_seeds()
    ranges = S.formula_ranges(p3, p4, len(p3_scenarios(p3)))
    extra = {"sim_v2 default seed": {int(p5.seeds.default_sim_seed)}}
    rep = S.overlap_report(final_all, obs, ranges, extra, int(p5.seeds.development_max))
    blocks = S.block_ranges(p5, len(scen))
    # Phase 5 blocks must not overlap each other either
    bl = sorted(blocks.items(), key=lambda kv: kv[1][0])
    rep["phase5_blocks_disjoint"] = all(bl[i][1][1] < bl[i + 1][1][0] for i in range(len(bl) - 1))
    rep["trajectories"] = traj_check
    rep["ok"] = bool(rep["ok"] and rep["phase5_blocks_disjoint"]
                     and traj_check["n_unique_final"] == traj_check["n_final"]
                     and traj_check["n_shared_with_dev"] == 0)
    (out / "m0" / "seed_check.json").write_text(json.dumps(rep, indent=1, default=int))
    lines = ["# Phase 5 M0: final-test seed overlap check", "",
             f"Final-test seeds: {len(final_all)} ({len(scen)} scenarios x {p5.seeds.final_test_episodes}), "
             f"{rep['final_min']}..{rep['final_max']}. Result: **{'PASS' if rep['ok'] else 'FAIL'}**.", "",
             "| Checked against | Development seeds / range | Shared with final test |", "|---|---|---|"]
    for c in rep["checks"]:
        if "range" in c:
            lines.append(f"| {c['against']} (formula) | {c['range'][0]}..{c['range'][1]} | {c['n_shared']} |")
        elif "n_dev_seeds" in c:
            lines.append(f"| {c['against']} (observed) | {c['n_dev_seeds']} seeds, {c['min']}..{c['max']} | {c['n_shared']} |")
        else:
            lines.append(f"| {c['against']} | — | {c['n_above']} above |")
    lines += ["", "Phase 5 seed blocks (inclusive): " + ", ".join(f"{k} {v[0]}..{v[1]}" for k, v in blocks.items())
              + f"; disjoint: {rep['phase5_blocks_disjoint']}.", "",
              f"Trajectories: {traj_check['n_final']} final-test environments, {traj_check['n_unique_final']} distinct "
              f"trajectory fingerprints; {traj_check['n_dev_checked']} Phase 3/4 evaluation and tuning environments "
              f"regenerated, {traj_check['n_shared_with_dev']} shared fingerprints."]
    (out / "m0" / "seed_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---------------------------------------------------------------- manifest
    cfgs = {k: file_entry(v) for k, v in {"phase5": "config/phase5.yaml", "phase4": "config/phase4.yaml",
                                          "phase3": "config/phase3.yaml", "sim_v2_default": "sim_v2/config/default.yaml",
                                          "sim_v2_corrected": "sim_v2/config/corrected.yaml"}.items()}
    manifest = {
        "phase": 5, "milestone": 0, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "freeze_tag": str(p5.freeze.tag),
        "repo_head_when_built": git("rev-parse", "HEAD"),
        "note": ("The freeze commit is the one tagged freeze_tag (it contains this file). Checkpoint entries give the "
                 "commit that last changed each file; SHA-256 values are what every Phase 5 run must load."),
        "configs": cfgs,
        "simulator": {"package_dir": str(p3.simulator.package_dir), "overrides": p3.simulator.overrides.to_dict()},
        "predictor_for_two_stage_and_shield_data": file_entry(str(p4.predictor.controller_model)),
        "methods": methods,
        "hypotheses": p5.stats.hypotheses.to_dict(),
        "matrix": {"selected_design": str(p5.matrix.selected_design),
                   "scenarios": [{k: v for k, v in sc.items()} for sc in scen],
                   "designs": {d: {mech: {"n_scenarios": len(v["scenarios"]), "episodes": v["episodes"]}
                                   for mech, v in design(p5, d).items()} for d in p5.matrix.designs.keys()}},
        "seeds": {"final_test": final, "blocks": blocks,
                  "rule": "final_test_base + scenario_stride * scenario_index + e",
                  "check": {"ok": rep["ok"], "report": "results/phase5/m0/seed_check.md"}},
        "trajectories": {"fingerprints": "results/phase5/final_test/fingerprints.csv",
                         "fingerprints_sha256": sha256(out / "final_test" / "fingerprints.csv"),
                         "sample_s": TRAJ_SAMPLE_S},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    print(f"manifest: {out / 'manifest.json'} ({time.time() - t0:.0f} s); seed check {'PASS' if rep['ok'] else 'FAIL'}")
    if not rep["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

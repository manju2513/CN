"""Phase 5 milestone 0: measure episode cost on this machine and estimate the runtime of each matrix design.

  python scripts/phase5_timing.py [--workers 11]

Runs one episode of every frozen method type (learned via the joint harness and via the Phase 3 harness, shielded,
static, MRO, predictor rule, Huang, base-paper DQN) on each config timing.scenarios entry, for every mechanism,
on TIMING seeds (development side; nothing is evaluated or reported from these episodes except wall time).
All episodes run together in one pool of `workers` processes, as the real runs will.
Writes results/phase5/m0/timing.csv and results/phase5/m0/runtime_estimate.md.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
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

from joint.config import load_phase4_config  # noqa: E402
from phase5 import seeds as S  # noqa: E402
from phase5.config import load_phase5_config  # noqa: E402
from phase5.matrix import MIXED, all_scenarios, design, job_p3, scenario_name, sim_overrides  # noqa: E402

# method -> timing class used for the estimate (methods not timed directly cost like their class)
TIMING_CLASS = {"dw": "dw", "two_stage": "dw", "dw_shield": "dw_shield", "dqn_nopred": "dqn_nopred",
                "base_paper_fix": "base_paper_fix", "default": "default", "oracle_static": "default",
                "bayes_opt": "default", "mro": "mro", "predictor_rule": "predictor_rule", "huang": "huang"}


def run_one(job: dict) -> dict:
    t0 = time.time()
    if job["harness"] == "joint":
        from joint.rollout import joint_episode_job
        r = joint_episode_job(job)
    else:
        from controller.evaluate import episode_job
        r = episode_job(job)
    return {"method": job["method"], "mech": job["mech"], "scenario": job["scenario"]["name"],
            "episode_wall_s": r["wall_s"], "job_wall_s": time.time() - t0,
            "policy_ms_per_decision": r["policy_ms_per_decision"], "decisions_per_ue_s": r["decisions_per_ue_s"]}


def joint_spec(run: dict, name: str) -> dict:
    from joint.trainer import runtime_dict
    d = torch.load(ROOT / run["agent"]["path"], map_location="cpu", weights_only=False)
    pdict = torch.load(ROOT / run["predictor"]["path"], map_location="cpu", weights_only=False)
    s = {"name": name, "kind": "joint_weights", "agent_cfg": d["agent"]["cfg"],
         "weights": {k: v.numpy() for k, v in d["agent"]["net"].items()}, "normalizer": d["normalizer"],
         "eps": 0.0, "seed": 0,
         "predictor": runtime_dict(pdict, {k: v.numpy() for k, v in pdict["state_dict"].items()})}
    if "shield" in run:
        s["shield"] = {"thresholds": run["shield"]["thresholds"], "timing_params": run["shield"]["timing_params"]}
    return s


def baseline_spec(name: str, e: dict) -> dict:
    k = e["kind"]
    if k == "fixed":
        return {"name": name, "kind": "fixed"}
    if k == "static":
        ch = e["dev_choice"]["content"]
        return {"name": name, "kind": "static", "params": {"all": ch[sorted(ch)[0]]}}
    if k == "mro":
        return {"name": name, "kind": "mro", "mode": "per_cell_periodic", "settings": e["settings"]["content"]}
    return {"name": name, "kind": k, "settings": e["settings"]["content"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    from train_joint import phase3_config
    p5, p4 = load_phase5_config(), load_phase4_config()
    p3m = phase3_config(p4).to_dict()
    man = json.loads((ROOT / p5.freeze.manifest).read_text())
    workers = a.workers or int(p5.timing.workers)
    out = ROOT / p5.output_dir / "m0"

    tscen = []
    for k, t in enumerate(p5.timing.scenarios):
        t = t.to_dict() if hasattr(t, "to_dict") else dict(t)
        v = t["speed_kmh"]
        mixed = str(v) == MIXED
        tscen.append({"index": k, "name": scenario_name(v, t["isd_m"], t["cell_load"], t["mobility"]),
                      "speed_kmh": None if mixed else float(v), "isd_m": float(t["isd_m"]),
                      "sim_overrides": sim_overrides(float(t["cell_load"]), str(t["mobility"]))})
    timed = sorted(set(TIMING_CLASS.values()))
    jobs = []
    for mech in p5.timing.mechs:
        for name in timed:
            m = man["methods"][name]
            if m["family"] == "learned":
                if mech not in m["runs"]:
                    continue
                run = m["runs"][mech][0]
                harness = m["harness"]
                spec = joint_spec(run, name) if harness == "joint" else {"name": name, "kind": "agent",
                                                                         "path": str(ROOT / run["agent"]["path"])}
            else:
                if mech not in m["by_mech"]:
                    continue
                harness, spec = "phase3", baseline_spec(name, m["by_mech"][mech])
            for sc in tscen:
                for s in S.timing_seeds(p5, sc["index"], int(p5.timing.episodes_per_cell)):
                    jobs.append({"harness": harness, "method": name, "mech": mech, "scenario": sc, "spec": spec,
                                 "seed": s, "p3": job_p3(p3m, sc)})
    jobs.sort(key=lambda j: -{"ltm": 3, "cho": 2, "a3": 1}[j["mech"]])     # longest first
    print(f"timing: {len(jobs)} episodes on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(run_one, jobs))
    total = time.time() - t0
    df = pd.DataFrame(rows)
    df.to_csv(out / "timing.csv", index=False)
    eff = df.job_wall_s.sum() / workers
    print(f"batch wall {total:.0f} s; sum of episode walls / workers {eff:.0f} s", flush=True)

    # ---------------------------------------------------------------- estimate
    per = df.groupby(["mech", "method"]).job_wall_s.mean()          # s per episode with `workers` running in parallel
    def cost(mech, cls):
        return float(per.get((mech, cls), np.nan)) / workers         # effective machine-seconds per episode
    from controller.config import load_phase3_config
    p3 = load_phase3_config()
    grid = {mech: math.prod(len(v) for v in p3.baselines.static_grid[mech].to_dict().values()) for mech in p5.freeze.mechs}
    bo = int(p3.baselines.bayes_opt.n_init) + int(p3.baselines.bayes_opt.n_iter)
    tune_ep = int(p5.seeds.tuning_episodes)
    n_seeds = len(p5.freeze.training_seeds)
    lines = ["# Phase 5 M0: runtime estimate", "",
             f"Measured on this PC: {len(df)} episodes (every method type x {len(tscen)} new-condition scenarios x 3 "
             f"mechanisms) in one pool of {workers} workers: batch wall {total / 60:.1f} min. Effective cost per "
             "episode = mean episode wall time under full load / workers.", "",
             "| Mech | Method (timing class) | Episode wall s (11 in parallel) | Effective s / episode | ms / decision |",
             "|---|---|---|---|---|"]
    for (mech, meth), g in df.groupby(["mech", "method"]):
        lines.append(f"| {mech} | {meth} | {g.job_wall_s.mean():.0f} | {g.job_wall_s.mean() / workers:.1f} | "
                     f"{g.policy_ms_per_decision.mean():.2f} |")
    est_rows = []
    for dname in p5.matrix.designs.keys():
        dz = design(p5, dname)
        tot_eval = tot_tune = 0.0
        n_eval = n_tune = 0
        for mech, v in dz.items():
            n_env = len(v["scenarios"]) * v["episodes"]
            for name, m in p5.freeze.methods.items():
                if "mechs" in m and mech not in list(m.mechs):
                    continue
                k = n_seeds if m.family == "learned" else 1
                n_eval += n_env * k
                tot_eval += n_env * k * cost(mech, TIMING_CLASS[name])
            n_t = len(v["scenarios"]) * (grid[mech] + bo) * tune_ep
            n_tune += n_t
            tot_tune += n_t * cost(mech, "default")
        est_rows.append({"design": dname, "eval_episodes": n_eval, "eval_h": tot_eval / 3600,
                         "tuning_episodes": n_tune, "tuning_h": tot_tune / 3600,
                         "total_h": (tot_eval + tot_tune) / 3600})
    est = pd.DataFrame(est_rows)
    est.to_csv(out / "runtime_estimate.csv", index=False)
    lines += ["", "| Design | Final-test episodes | Hours | Per-scenario baseline tuning episodes (grid + BO) | Hours | Total hours |",
              "|---|---|---|---|---|---|"]
    for r in est_rows:
        lines.append(f"| {r['design']} | {r['eval_episodes']} | {r['eval_h']:.1f} | {r['tuning_episodes']} | "
                     f"{r['tuning_h']:.1f} | {r['total_h']:.1f} |")
    (out / "runtime_estimate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

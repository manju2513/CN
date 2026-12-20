"""Phase 5 milestone 2: sensitivity re-runs of the frozen methods (config/phase5_m2.yaml).

  python scripts/phase5_m2.py [--smoke] [--workers N]

For each mechanism, speed, mobility model and setting: the final-test seeds of the matching nominal M1 scenario
(ISD 150 m, load 1.0), so every perturbed environment is paired with the same nominal environment (same UE
trajectories; RNG streams are named). The nominal cells reuse M1's cached episodes (same cache key). The frozen
methods, their files and BO's nominal tuned settings are those of M1 (checked against the manifests first).
--smoke: 1 scenario, 2 settings, 1 seed, training seed 0, development-side timing seeds; outputs in
results/phase5_smoke (never mixed with the real run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import phase5_m1 as M1  # noqa: E402
from hosim.config import deep_merge  # noqa: E402
from phase5 import seeds as S  # noqa: E402
from phase5.episode import run_cached  # noqa: E402
from phase5.matrix import all_scenarios, job_p3  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "phase5_m2.yaml").read_text(encoding="utf-8"))
    sens, m2 = cfg["sensitivity"], cfg["m2"]
    st = M1.Setup(a.smoke)                     # same frozen setup as M1 (p3 config, manifest, BO settings)
    out = ROOT / ("results/phase5_smoke/m2" if a.smoke else m2["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    st.logf = out / "run_log.txt"
    workers = a.workers or int(m2["workers"])
    n = M1.verify_manifest(st.man)
    mt = json.loads((ROOT / "results/phase5/manifest_tuning.json").read_text())
    for mech, e in mt["chosen"].items():
        if M1.sha256(ROOT / e["path"]) != e["sha256"]:
            raise RuntimeError(f"BO settings changed since M1: {e['path']}")
    st.out = ROOT / "results/phase5/m1"                # BO settings tuned in M1 (also in smoke mode)
    specs, plan = M1.build_specs(st)
    plan = [p for p in plan if p[0] in sens["methods"] and p[2] in sens["mechs"]]
    by_name = {sc["name"]: sc for sc in all_scenarios(st.p5)}
    mob = {"random_waypoint": "rwp", "manhattan": "manh"}
    scen = [by_name[f"v{v}_isd{sens['isd_m']}_load{sens['cell_load']:g}_{mob[m]}"]
            for m in sens["mobility"] for v in sens["speeds_kmh"]]
    settings = sens["settings"]
    episodes = int(sens["episodes"])
    if a.smoke:
        scen, settings, episodes = scen[:1], dict(list(settings.items())[:2]), 1
    cfg_hash = hashlib.sha256(json.dumps(st.p3d, sort_keys=True, default=str).encode()).hexdigest()[:16]
    q = float(st.p5.m1.throughput_low_percentile)
    jobs = []
    for sname, ov in settings.items():
        ovh = hashlib.sha256(json.dumps(ov, sort_keys=True).encode()).hexdigest()[:12]
        for name, harness, mech, j, sid, fk in plan:
            for sc in scen:
                sc2 = {**sc, "sim_overrides": deep_merge(sc["sim_overrides"], ov)}
                if "deployment" in ov and "cell_load" in ov["deployment"]:
                    sc2["cell_load"] = float(ov["deployment"]["cell_load"])
                for e, s in enumerate(S.final_test_seeds(st.p5, sc, episodes)):
                    key = f"p5|{name}|{mech}|{j}|{fk}|{cfg_hash}|{sc['name']}|{s}"     # = M1 key when nominal
                    if ov:
                        key += f"|m2|{sname}|{ovh}"
                    jobs.append({"harness": harness, "method": name, "mech": mech, "train_seed": j, "scenario": sc2,
                                 "seed": s, "spec_id": sid, "rank": e, "throughput_q": q, "setting": sname,
                                 "key": key})
    jobs.sort(key=lambda x: (x["rank"], x["scenario"]["index"], x["setting"], x["mech"], x["method"], x["train_seed"]))

    def materialize(jb):
        return {**jb, "spec": specs[jb["spec_id"]], "p3": job_p3(st.p3d, jb["scenario"])}

    head = M1.git_head()
    st.log(f"M2 sensitivity: {n} frozen files match; {len(scen)} scenarios x {len(settings)} settings x {episodes} "
           f"seeds; methods {sens['methods']}; {len(jobs)} episodes; git {head}")
    cache = ROOT / ("results/phase5_smoke/job_cache/eval" if a.smoke else m2["cache_dir"])
    rows = run_cached(jobs, workers, cache, st.log, "m2", materialize)
    df = pd.DataFrame(rows)
    df["setting"] = [jb["setting"] for jb in jobs]          # M1-cached nominal rows predate the column
    df["git_head_at_aggregation"] = head
    df["phase5_m2_config_sha256"] = M1.sha256(ROOT / "config" / "phase5_m2.yaml")
    df["manifest_sha256"] = M1.sha256(ROOT / "results" / "phase5" / "manifest.json")
    df.to_csv(out / "sensitivity_episodes.csv", index=False)
    st.log(f"sensitivity_episodes.csv: {len(df)} rows")
    st.log("done")


if __name__ == "__main__":
    main()

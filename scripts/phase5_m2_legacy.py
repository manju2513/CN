"""Phase 5 milestone 2: base-paper Table I legacy scenario (config/phase5_m2.yaml `legacy`), A3 only.

  python scripts/phase5_m2_legacy.py [--smoke] [--workers N]

Frozen methods as in M1 (checked against the manifest); seeds from the Phase 5 legacy block (990000+).
--smoke: 1 speed, 1 seed, training seed 0, outputs and cache under results/phase5_smoke.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import phase5_m1 as M1  # noqa: E402
from phase5 import seeds as S  # noqa: E402
from phase5.episode import run_cached  # noqa: E402
from phase5.matrix import job_p3  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "phase5_m2.yaml").read_text(encoding="utf-8"))
    lg, m2 = cfg["legacy"], cfg["m2"]
    st = M1.Setup(a.smoke)
    out = ROOT / ("results/phase5_smoke/m2" if a.smoke else m2["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    st.logf = out / "legacy_run_log.txt"
    n = M1.verify_manifest(st.man)
    st.out = ROOT / "results/phase5/m1"
    specs, plan = M1.build_specs(st)
    plan = [p for p in plan if p[0] in lg["methods"] and p[2] == lg["mech"]]
    seeds = S.legacy_seeds(st.p5)
    speeds = lg["speeds_kmh"]
    if a.smoke:
        speeds, seeds = speeds[:1], [700990]             # development-side timing block
    scen = [{"index": i, "name": f"legacy_v{v}", "speed_kmh": float(v), "speed": str(float(v)),
             "isd_m": float(lg["scenario_overrides"]["deployment"]["inter_site_distance_m"]),
             "cell_load": float(lg["scenario_overrides"]["deployment"]["cell_load"]), "mobility": "line+manh",
             "sim_overrides": lg["scenario_overrides"]} for i, v in enumerate(speeds)]
    cfg_hash = hashlib.sha256(json.dumps(st.p3d, sort_keys=True, default=str).encode()).hexdigest()[:16]
    ovh = hashlib.sha256(json.dumps(lg["scenario_overrides"], sort_keys=True).encode()).hexdigest()[:12]
    q = float(st.p5.m1.throughput_low_percentile)
    jobs = [{"harness": h, "method": name, "mech": mech, "train_seed": j, "scenario": sc, "seed": s, "spec_id": sid,
             "rank": e, "throughput_q": q, "setting": "legacy_table1",
             "key": f"p5|legacy|{name}|{mech}|{j}|{fk}|{cfg_hash}|{ovh}|{sc['name']}|{s}"}
            for name, h, mech, j, sid, fk in plan for sc in scen for e, s in enumerate(seeds)]
    jobs.sort(key=lambda x: (x["rank"], x["scenario"]["index"], x["method"], x["train_seed"]))

    def materialize(jb):
        return {**jb, "spec": specs[jb["spec_id"]], "p3": job_p3(st.p3d, jb["scenario"])}

    head = M1.git_head()
    st.log(f"M2 legacy: {n} frozen files match; speeds {speeds}; seeds {seeds}; {len(jobs)} episodes; git {head}")
    cache = ROOT / ("results/phase5_smoke/job_cache/eval" if a.smoke else m2["cache_dir"])
    rows = run_cached(jobs, a.workers or int(m2["workers"]), cache, st.log, "legacy", materialize)
    df = pd.DataFrame(rows)
    df["git_head_at_aggregation"] = head
    df["phase5_m2_config_sha256"] = M1.sha256(ROOT / "config" / "phase5_m2.yaml")
    df.to_csv(out / "legacy_episodes.csv", index=False)
    st.log(f"legacy_episodes.csv: {len(df)} rows")
    st.log("done")


if __name__ == "__main__":
    main()

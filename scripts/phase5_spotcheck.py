"""Phase 5 reproducibility spot check: re-run a seeded random sample of M1 final-test episodes from scratch
(no cache) and compare every KPI with results/phase5/m1/episodes.csv.

usage: python scripts/phase5_spotcheck.py [--n 24] [--workers 11]
Exit code 1 if any re-run episode differs. Output: results/phase5/m4/spotcheck.csv
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from controller import simpath  # noqa: E402,F401
import phase5_m1 as M1  # noqa: E402
from phase5.episode import episode_job  # noqa: E402
from phase5.matrix import job_p3  # noqa: E402

CHECK = ["total_cost_per_ue_min", "hof_per_ue_min", "rlf_av_avoidable_per_ue_min", "ping_pong_per_ue_min",
         "ho_per_ue_s", "throughput_p5_Mbps"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ep = pd.read_csv(ROOT / "results/phase5/m1/episodes.csv")
    sample = ep.groupby(["mech", "method"]).sample(1, random_state=a.seed)         # one episode per method/mech
    sample = sample.sample(min(a.n, len(sample)), random_state=a.seed).reset_index(drop=True)
    st = M1.Setup(False)
    specs, plan = M1.build_specs(st)
    jobs = []
    for _, r in sample.iterrows():
        sc = next(x for x in st.design[r.mech]["scenarios"] if x["name"] == r.scenario)
        name, harness, mech, j, sid, fk = next(p for p in plan if p[0] == r.method and p[2] == r.mech and
                                              p[3] == int(r.train_seed))
        jobs.append({"harness": harness, "method": name, "mech": mech, "train_seed": j, "scenario": sc,
                     "seed": int(r.seed), "spec": specs[sid], "p3": job_p3(st.p3d, sc),
                     "throughput_q": float(st.p5.m1.throughput_low_percentile)})
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(episode_job, jobs))
    rows = []
    for (_, r), x in zip(sample.iterrows(), res):
        d = {"mech": r.mech, "method": r.method, "train_seed": int(r.train_seed), "scenario": r.scenario,
             "seed": int(r.seed)}
        ok = True
        for k in CHECK:
            same = bool(np.isclose(x[k], r[k], rtol=0, atol=1e-9, equal_nan=True))
            d[f"{k}_m1"], d[f"{k}_rerun"] = r[k], x[k]
            ok &= same
        d["identical"] = ok
        rows.append(d)
    out = pd.DataFrame(rows)
    (ROOT / "results/phase5/m4").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "results/phase5/m4/spotcheck.csv", index=False)
    print(f"{len(out)} episodes re-run in {time.time() - t0:.0f} s; identical: {int(out.identical.sum())}/{len(out)}")
    sys.exit(0 if out.identical.all() else 1)


if __name__ == "__main__":
    main()

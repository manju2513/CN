"""[sim-v2b] Relabel-only replay: avoidability class of every RLF in the v2 Task-A datasets.

Replays every episode of the given dataset folders from its stored seed, mechanism, ISD and parameters
(episodes.csv), with the decision-window recorder off, and writes the new per-RLF avoidability class
(hosim.labeling.avoidability). The datasets themselves are never touched.

Before writing, it checks that the replay reproduces the dataset exactly: every ATTEMPT row of index.csv must
come back with the same label and the same (old-rule) coverage class. A mismatch aborts that dataset.

  cd sim_v2 && PYTHONPATH=. python scripts/relabel_avoidability.py            # all Task-A folders
Writes results_v2/avoidability/<dataset>_{attempts,rlfs}.csv and check.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from hosim.config import load_config
from hosim.simulator import Simulator

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATASETS = ["dataset", "dataset_randomized", "p2_isd150_default", "p2_isd150_rand", "p2_isd100_default",
            "p2_isd100_rand", "p2_isd200_default", "p2_isd200_rand"]
OVERRIDES = {"handover": {"command_delivery": "bler_curve"}}        # as results_v2/gen_logs/run_generation.sh
TTT_KEY = {"a3": "time_to_trigger_ms", "cho": "exec_time_to_trigger_ms", "ltm": "ltm_time_to_trigger_ms"}


def replay(job: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config(overrides=[OVERRIDES, {"deployment": {"inter_site_distance_m": job["isd_m"]},
                                             "logging": {"record_windows": False}}])
    params = json.loads(job["params"]) if isinstance(job["params"], str) and job["params"] else {}
    sim = Simulator(cfg, seed=int(job["seed"]), mechanism=job["mechanism"])
    if params:
        sim.mechanism.set_params(**params)
    sim.run(float(job["duration_s"]))
    _, att, rlfs, _ = sim.results()
    mech = job["mechanism"]
    ttt = float(params.get(TTT_KEY[mech], cfg.handover[mech][TTT_KEY[mech]]))
    for df in (att, rlfs):
        df.insert(0, "episode_id", int(job["episode_id"]))
        df["mechanism_ep"], df["isd_m"], df["ttt_ms"] = mech, float(job["isd_m"]), ttt
        df["prep_s"], df["exec_s"] = sim._av_prep_s, sim._av_exec_s
    return att, rlfs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    out = ROOT / "results_v2" / "avoidability"
    out.mkdir(parents=True, exist_ok=True)
    checks = []
    t0 = time.time()
    for name in a.datasets:
        d = ROOT / "results_v2" / name
        eps = pd.read_csv(d / "episodes.csv")
        jobs = eps[["episode_id", "mechanism", "seed", "duration_s", "isd_m", "params"]].to_dict("records")
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(replay, jobs))
        att = pd.concat([r[0] for r in res], ignore_index=True)
        rlfs = pd.concat([r[1] for r in res], ignore_index=True)

        idx = pd.read_csv(d / "index.csv", usecols=["episode_id", "event", "attempt_id", "label", "attempt_coverage"])
        idx = idx[idx.event == "ATTEMPT"].drop_duplicates(["episode_id", "attempt_id"])
        m = idx.merge(att[["episode_id", "attempt_id", "label", "rlf_coverage_class"]],
                      on=["episode_id", "attempt_id"], how="left", suffixes=("_dataset", "_replay"))
        missing = int(m.label_replay.isna().sum())
        label_diff = int((m.label_dataset != m.label_replay).sum())
        cov_diff = int((m.attempt_coverage.fillna("") != m.rlf_coverage_class.fillna("")).sum())
        checks.append({"dataset": name, "episodes": len(eps), "attempts_in_index": len(idx),
                       "missing_in_replay": missing, "label_mismatch": label_diff, "old_coverage_mismatch": cov_diff,
                       "rlfs": len(rlfs)})
        print(f"{name}: {len(eps)} episodes, {len(idx)} attempts checked, missing {missing}, label mismatch "
              f"{label_diff}, old-coverage mismatch {cov_diff} ({time.time() - t0:.0f} s)", flush=True)
        if missing or label_diff or cov_diff:
            print(f"  replay does not reproduce {name}; nothing written for it", flush=True)
            continue
        keep = ["episode_id", "attempt_id", "ue", "t_trigger_s", "mechanism", "label", "t_end_s", "origin",
                "rlf_coverage_class", "rlf_avoidability", "rlf_avail_s", "trigger_lateness_s", "isd_m", "ttt_ms",
                "prep_s", "exec_s"]
        att[att.rlf_avoidability.fillna("") != ""][keep].to_csv(out / f"{name}_attempts.csv", index=False)
        rlfs.to_csv(out / f"{name}_rlfs.csv", index=False)
    chk = pd.DataFrame(checks)
    if (out / "check.csv").exists():                     # keep rows of datasets not replayed in this call
        old = pd.read_csv(out / "check.csv")
        chk = pd.concat([old[~old.dataset.isin(chk.dataset)], chk], ignore_index=True)
    chk.to_csv(out / "check.csv", index=False)
    print(chk.to_string(index=False))


if __name__ == "__main__":
    main()

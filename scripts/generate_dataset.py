"""Generate the labelled decision-point dataset and its class-balance report.

  python scripts/generate_dataset.py                       # settings from config `dataset`
  python scripts/generate_dataset.py --episodes 2 --duration 30 --randomize --out results/dataset_small

Writes <out>/episodes.csv, <out>/index.csv, <out>/shards/*.npz and <out>/class_balance.{csv,txt}.
"""

from __future__ import annotations

import argparse
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yaml

from hosim.config import load_config
from hosim.dataset import _episode_job, build_jobs

ROOT = pathlib.Path(__file__).resolve().parent.parent
LABEL_ORDER = ["SUCCESS", "TOO_LATE", "TOO_EARLY", "WRONG_CELL", "PING_PONG", "RLF_SOURCE_REEST_SOURCE",
               "FAILURE_REEST_TARGET", "PREV_HO_FAILURE", "PREP_RELEASED", "UNRESOLVED", "NONE"]


def class_balance(index: pd.DataFrame, speed_edges: list[float]) -> tuple[pd.DataFrame, str]:
    att = index[index.event == "ATTEMPT"].copy()            # one row per attempt = the prediction unit
    lab = [f"{a}-{b}" for a, b in zip(speed_edges[:-1], speed_edges[1:])]
    att["speed_class_kmh"] = pd.cut(att.speed_kmh, speed_edges, right=False, labels=lab)
    tab = att.pivot_table(index=["mechanism", "speed_class_kmh"], columns="label", values="sample_id",
                          aggfunc="count", fill_value=0, observed=True)
    tab = tab[[c for c in LABEL_ORDER if c in tab.columns]]
    share = att.groupby("mechanism").label.value_counts(normalize=True).unstack(fill_value=0)
    share = share[[c for c in LABEL_ORDER if c in share.columns]]
    rlf = index[index.event == "RLF"].groupby("mechanism").rlf_label.value_counts().unstack(fill_value=0)
    ev = index.groupby(["mechanism", "event"]).size().unstack(fill_value=0)
    txt = ("Samples per decision event\n" + ev.to_string() +
           "\n\nATTEMPT labels (one row per handover attempt) by mechanism and speed class\n" + tab.to_string() +
           "\n\nATTEMPT label shares per mechanism\n" + share.round(3).to_string() +
           "\n\nRLF samples by RLF class\n" + rlf.to_string() + "\n")
    return tab.reset_index(), txt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None)
    p.add_argument("--episodes", type=int, default=None, help="episodes per mechanism")
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--randomize", action="store_true", help="draw global parameters per episode")
    p.add_argument("--base-seed", type=int, default=None, help="first simulator seed (dataset.base_seed)")
    p.add_argument("--episode-offset", type=int, default=0, help="first episode id (keeps ids unique across batches)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="config override, e.g. deployment.inter_site_distance_m=100 (YAML value)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args()

    ds_over = {}
    if a.episodes is not None:
        ds_over["episodes_per_mechanism"] = a.episodes
    if a.duration is not None:
        ds_over["duration_s"] = a.duration
    if a.randomize:
        ds_over["randomize_params"] = True
    if a.base_seed is not None:
        ds_over["base_seed"] = a.base_seed
    sim_over: dict = {}
    for item in a.set:
        key, val = item.split("=", 1)
        node = sim_over
        *path, leaf = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    cfg = load_config(overrides=[sim_over, {"dataset": ds_over}])
    out = pathlib.Path(a.out) if a.out else ROOT / cfg.dataset.out_dir
    out.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs(cfg, out, overrides=sim_over, episode_offset=a.episode_offset)
    if a.workers == 1:
        res = [_episode_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(_episode_job, jobs))
    index = pd.concat([r[0] for r in res if len(r[0])], ignore_index=True)
    episodes = pd.DataFrame([r[1] for r in res])
    episodes.to_csv(out / "episodes.csv", index=False)
    index.to_csv(out / "index.csv", index=False)
    if bool(cfg.dataset.write_parquet):
        index.to_parquet(out / "index.parquet", index=False)

    per = sorted((out / "shards").glob("*_periodic.csv"))
    if per:
        pidx = pd.concat([pd.read_csv(f) for f in per], ignore_index=True)
        pidx.to_csv(out / "periodic_index.csv", index=False)
        for f in per:
            f.unlink()
        print(f"periodic snapshots: {len(pidx)}")
    tab, txt = class_balance(index, [float(x) for x in cfg.metrics.speed_class_edges_kmh])
    tab.to_csv(out / "class_balance.csv", index=False)
    size_mb = sum(f.stat().st_size for f in (out / "shards").glob("*.npz")) / 1e6
    head = (f"{len(episodes)} episodes x {cfg.mobility.n_ues} UEs x {cfg.dataset.duration_s} s; "
            f"{len(index)} samples; shards {size_mb:.1f} MB; randomize_params={cfg.dataset.randomize_params}\n\n")
    (out / "class_balance.txt").write_text(head + txt, encoding="utf-8")
    print(head + txt)


if __name__ == "__main__":
    main()

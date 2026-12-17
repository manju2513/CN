"""Phase 5 milestone 1: run every frozen method on the final test set over the selected design.

  python scripts/phase5_m1.py --step tune     per-scenario BO re-tuning on TUNING seeds -> manifest_tuning.json
  python scripts/phase5_m1.py --step eval     final-test episodes of every frozen method -> m1/episodes.csv
  python scripts/phase5_m1.py --step all      tune, then eval
  [--smoke]  wiring check: 1 scenario per mechanism, 1 episode, training seed 0, BO 2+1 iterations, on the
             development-side timing seeds (700000+) and tuning seeds 600000+, outputs under results/phase5_smoke

Both steps resume from their episode caches. Before anything runs, every frozen file is checked against its
SHA-256 in results/phase5/manifest.json (a mismatch stops the run). Rows record the git commit, the config hashes
and the seeds. BO is tuned for every scenario of the design before any final-test episode is run; the tuned
settings (and their SHA-256) are fixed in manifest_tuning.json first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import controller  # noqa: E402,F401
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from hosim.config import Cfg, deep_merge  # noqa: E402
from joint.config import load_phase4_config  # noqa: E402
from phase5 import seeds as S  # noqa: E402
from phase5.config import load_phase5_config  # noqa: E402
from phase5.episode import run_cached  # noqa: E402
from phase5.matrix import design, job_p3  # noqa: E402

SMOKE = {"output_dir": "results/phase5_smoke", "m1": {"cache_dir": "results/phase5_smoke/job_cache",
                                                      "out_dir": "results/phase5_smoke/m1"},
         "freeze": {"training_seeds": [0]},
         "seeds": {"final_test_base": 700000, "tuning_base": 600000}}   # smoke never touches final-test seeds
                                                                     #   (700000+: the M0 timing block)
SMOKE_P3 = {"baselines": {"bayes_opt": {"n_init": 2, "n_iter": 1}}}


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def verify_manifest(man: dict) -> int:
    n = 0
    for m in man["methods"].values():
        files = ([r[k] for runs in m["runs"].values() for r in runs for k in ("agent", "predictor") if k in r]
                 if m["family"] == "learned" else
                 [e[k] for e in m["by_mech"].values() for k in ("dev_choice", "settings") if k in e])
        for f in files:
            if sha256(ROOT / f["path"]) != f["sha256"]:
                raise RuntimeError(f"frozen file changed since the freeze: {f['path']}")
            n += 1
    return n


class Setup:
    def __init__(self, smoke: bool):
        from train_joint import phase3_config
        self.p5 = load_phase5_config(overrides=SMOKE if smoke else None)
        self.p4 = load_phase4_config()
        self.smoke = smoke
        p3 = phase3_config(self.p4)
        ov = {"output_dir": str(self.p5.output_dir)}           # BO episode cache: <output_dir>/job_cache
        if smoke:
            ov = deep_merge(ov, SMOKE_P3)
        self.p3 = Cfg(deep_merge(p3.to_dict(), ov))
        self.p3d = self.p3.to_dict()
        self.man = json.loads((ROOT / "results" / "phase5" / "manifest.json").read_text())
        self.out = ROOT / self.p5.m1.out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "tuning").mkdir(exist_ok=True)
        self.design = design(self.p5, str(self.p5.matrix.selected_design))
        if smoke:
            self.design = {m: {"scenarios": v["scenarios"][:1], "episodes": 1} for m, v in self.design.items()}
        self.workers = int(self.p5.m1.workers)
        self.logf = self.out / "run_log.txt"

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ------------------------------------------------------------------ tuning
def step_tune(st: Setup) -> None:
    from phase5.tuning import retune_bo
    entries = {}
    for mech, v in st.design.items():
        f = st.out / "tuning" / f"bo_{mech}_chosen.json"
        if not f.exists():
            st.log(f"BO re-tuning {mech}: {len(v['scenarios'])} scenarios x {st.p5.seeds.tuning_episodes} tuning seeds "
                   f"x {int(st.p3.baselines.bayes_opt.n_init) + int(st.p3.baselines.bayes_opt.n_iter)} evaluations")
            t0 = time.time()
            hist, chosen = retune_bo(st.p5, st.p3, mech, v["scenarios"], st.workers)
            hist.to_csv(st.out / "tuning" / f"bo_{mech}_history.csv", index=False)
            f.write_text(json.dumps(chosen, indent=1))
            st.log(f"BO {mech} done in {(time.time() - t0) / 3600:.2f} h")
        entries[mech] = {"path": str(f.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(f),
                         "n_scenarios": len(json.loads(f.read_text()))}
    mt = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "git_head": git_head(),
          "design": str(st.p5.matrix.selected_design), "method": "bayes_opt",
          "procedure": "baselines.static.bayes_opt unchanged (phase5/tuning.py); config/phase3.yaml baselines.bayes_opt",
          "bayes_opt": st.p3.baselines.bayes_opt.to_dict(),
          "tuning_seeds": "tuning_base + scenario_stride * scenario_index + e, e < tuning_episodes",
          "chosen": entries}
    (st.out.parent / "manifest_tuning.json").write_text(json.dumps(mt, indent=1))
    st.log(f"manifest_tuning.json written: {entries}")


# ------------------------------------------------------------------ evaluation
def build_specs(st: Setup) -> tuple[dict, list[tuple]]:
    """-> (spec table {spec_id: spec}, [(method, harness, mech, train_seed, spec_id, files_key)])."""
    from joint.trainer import runtime_dict
    man = st.man
    specs, plan = {}, []
    tuned = {}
    for mech in st.design:
        f = st.out / "tuning" / f"bo_{mech}_chosen.json"
        if not f.exists():
            raise FileNotFoundError(f"{f}: run --step tune first (BO must be tuned before the final test)")
        tuned[mech] = (json.loads(f.read_text()), sha256(f))
    for name, m in man["methods"].items():
        for mech in st.design:
            if m["family"] == "learned":
                for r in m["runs"].get(mech, []):
                    j = r["training_seed"]
                    if j not in [int(x) for x in st.p5.freeze.training_seeds]:
                        continue
                    sid = f"{name}|{mech}|{j}"
                    fk = r["agent"]["sha256"] + "|" + r.get("predictor", {}).get("sha256", "")
                    if m["harness"] == "joint":
                        d = torch.load(ROOT / r["agent"]["path"], map_location="cpu", weights_only=False)
                        pdict = torch.load(ROOT / r["predictor"]["path"], map_location="cpu", weights_only=False)
                        sp = {"name": f"{name}_seed{j}", "kind": "joint_weights", "agent_cfg": d["agent"]["cfg"],
                              "weights": {k: v.numpy() for k, v in d["agent"]["net"].items()},
                              "normalizer": d["normalizer"], "eps": 0.0, "seed": 0,
                              "predictor": runtime_dict(pdict, {k: v.numpy() for k, v in pdict["state_dict"].items()})}
                        if "shield" in r:
                            sp["shield"] = {"thresholds": r["shield"]["thresholds"],
                                            "timing_params": r["shield"]["timing_params"]}
                            fk += "|" + json.dumps(sp["shield"], sort_keys=True, default=str)
                    else:
                        sp = {"name": f"{name}_seed{j}", "kind": "agent", "path": str(ROOT / r["agent"]["path"])}
                    specs[sid] = sp
                    plan.append((name, m["harness"], mech, j, sid, fk))
            else:
                e = m["by_mech"].get(mech)
                if e is None:
                    continue
                sid = f"{name}|{mech}"
                if e["kind"] == "fixed":
                    sp, fk = {"name": name, "kind": "fixed"}, "fixed"
                elif e["kind"] == "static":
                    sp = {"name": name, "kind": "static", "params": tuned[mech][0]}
                    fk = tuned[mech][1]
                elif e["kind"] == "mro":
                    sp = {"name": name, "kind": "mro", "mode": "per_cell_periodic", "settings": e["settings"]["content"]}
                    fk = e["settings"]["sha256"]
                else:
                    sp = {"name": name, "kind": e["kind"], "settings": e["settings"]["content"]}
                    fk = e["settings"]["sha256"]
                specs[sid] = sp
                plan.append((name, "phase3", mech, -1, sid, fk))
    return specs, plan


def step_eval(st: Setup) -> None:
    specs, plan = build_specs(st)
    cfg_hash = hashlib.sha256(json.dumps(st.p3d, sort_keys=True, default=str).encode()).hexdigest()[:16]
    q = float(st.p5.m1.throughput_low_percentile)
    jobs = []
    for name, harness, mech, j, sid, fk in plan:
        v = st.design[mech]
        for sc in v["scenarios"]:
            for e, s in enumerate(S.final_test_seeds(st.p5, sc, v["episodes"])):
                jobs.append({"harness": harness, "method": name, "mech": mech, "train_seed": j, "scenario": sc,
                             "seed": s, "spec_id": sid, "rank": e, "throughput_q": q,
                             "key": f"p5|{name}|{mech}|{j}|{fk}|{cfg_hash}|{sc['name']}|{s}"})
    # environments in seed-rank order (all e = 0 first), so a partial run already covers every scenario
    w = {"ltm": 0, "cho": 1, "a3": 2}
    jobs.sort(key=lambda x: (x["rank"], x["scenario"]["index"], w[x["mech"]], x["method"], x["train_seed"]))

    def materialize(jb):
        return {**jb, "spec": specs[jb["spec_id"]], "p3": job_p3(st.p3d, jb["scenario"])}

    head = git_head()
    st.log(f"final-test evaluation: design {st.p5.matrix.selected_design}, {len(jobs)} episodes; git {head}")
    rows = run_cached(jobs, st.workers, ROOT / st.p5.m1.cache_dir / "eval", st.log, "final-test", materialize)
    df = pd.DataFrame(rows)
    df["git_head_at_aggregation"] = head
    df["phase5_config_sha256"] = sha256(ROOT / "config" / "phase5.yaml")
    df["manifest_sha256"] = sha256(ROOT / "results" / "phase5" / "manifest.json")
    df.to_csv(st.out / "episodes.csv", index=False)
    st.log(f"episodes.csv: {len(df)} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["tune", "eval", "all"], required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    st = Setup(a.smoke)
    if a.workers:
        st.workers = a.workers
    n = verify_manifest(st.man)
    st.log(f"start {a.step}{' (smoke)' if a.smoke else ''}: {n} frozen files match the manifest; design "
           + ", ".join(f"{m} {len(v['scenarios'])} scenarios x {v['episodes']}" for m, v in st.design.items()))
    if a.step in ("tune", "all"):
        step_tune(st)
    if a.step in ("eval", "all"):
        step_eval(st)
    st.log("done")


if __name__ == "__main__":
    main()

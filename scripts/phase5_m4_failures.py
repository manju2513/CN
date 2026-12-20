"""Phase 5 M4: failure analysis on example final-test environments.

1. Picks example environments from the M1 final-test episodes (environment = scenario x seed; learned methods
   averaged over training seeds), by rules fixed in config/phase5_m4.yaml `failures.cases`.
2. Re-runs each picked environment for the compared methods (training seed 0) and keeps every handover attempt
   and RLF with its label, so the traces can be read event by event. The re-run reproduces the M1 cost of that
   episode exactly (checked against episodes.csv; the check is written to failure_cases.csv).
3. Permutation importance of the frozen two-stage predictor's feature groups on the Phase 2 test rows (drop in
   macro-F1 when a group is shuffled), optional analysis requested by the spec.

Outputs: results/phase5/m4/failure_cases.csv, failure_events.parquet, failure_examples.md,
         permutation_importance.csv
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from controller import simpath  # noqa: E402,F401
import phase5_m1 as M1  # noqa: E402
from phase5.matrix import job_p3  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "config/phase5_m4.yaml"))["failures"]
OUT = ROOT / "results/phase5/m4"


def trace_job(job: dict) -> dict:
    import torch
    from controller.rollout import run_episode
    from hosim.config import Cfg
    p3 = Cfg(job["p3"])
    torch.set_num_threads(1)
    mech, sc, spec = job["mech"], job["scenario"], job["spec"]
    if job["harness"] == "joint":
        from joint.rollout import build_joint_policy
        policy, builder, actions = build_joint_policy(spec, p3, mech)
        mode = "per_ue_event"
    else:
        from controller.evaluate import _no_state_builder, build_episode
        policy, builder, actions = build_episode(spec, p3, mech, sc)
        if builder is None:
            _no_state_builder(policy)
        mode = spec.get("mode", "per_ue_event")
    res = run_episode(p3, policy, builder, actions, job["seed"], mech, mode, sc["speed_kmh"], sc["isd_m"])
    env = res["env"]
    _, att, rlfs, _ = getattr(env, "final_results", None) or env.sim.results()
    warm = float(env.cfg.sim.warmup_s)
    keep_a = [c for c in att.columns if att[c].dtype != object or c in ("label", "avoidability")]
    a = att[att.t_trigger_s >= warm][keep_a].copy()
    a["kind"] = "attempt"
    r = rlfs[rlfs.t_s >= warm].copy() if len(rlfs) else pd.DataFrame()
    if len(r):
        r = r[[c for c in r.columns if r[c].dtype != object or c in ("label", "avoidability")]]
        r["kind"] = "rlf"
    ev = pd.concat([a, r], ignore_index=True)
    shield = dict(policy.stats) if hasattr(policy, "stats") else {}
    return {"case": job["case"], "method": job["method"], "cost": res["total_cost_per_ue_min"],
            "events": ev.to_dict("list"), "shield": shield}


def pick_cases(ep: pd.DataFrame) -> list[dict]:
    env = ep.groupby(["mech", "method", "scenario", "seed"]).agg(
        cost=("total_cost_per_ue_min", "mean"), speed=("speed", "first"),
        shield=("shield_intervention_rate", "mean")).reset_index()
    wide = env.pivot_table(index=["mech", "scenario", "seed"], columns="method", values="cost").reset_index()
    sh = env[env.method == "dw_shield"].set_index(["mech", "scenario", "seed"]).shield
    cases = []
    for c in CFG["cases"]:
        w = wide[wide.mech == c["mech"]].copy()
        if "speed" in c:
            w = w[w.scenario.str.startswith(f"v{c['speed']}_")]
        if c["rule"] == "shield_rate":
            w["score"] = sh.loc[list(zip(w.mech, w.scenario, w.seed))].to_numpy()
        else:
            a, b = c["rule"].split("_minus_")
            w["score"] = w[a] - w[b]                                 # absolute gap, cost per UE-min
        w = w.dropna(subset=["score"]).sort_values("score", ascending=c.get("ascending", True))
        row = w.iloc[0]
        cases.append({"case": c["name"], "why": c["why"], "mech": c["mech"], "scenario": row.scenario,
                      "seed": int(row.seed), "score": float(row.score)})
    return cases


def permutation_importance() -> pd.DataFrame:
    import torch
    from joint.config import load_phase4_config
    from joint.predictor import FeatureScaler, MLPPredictor, load_task_a
    p4 = load_phase4_config()
    s, X, y, classes, _ = load_task_a(p4)
    d = torch.load(ROOT / CFG["importance_predictor"], map_location="cpu", weights_only=False)
    split = np.load(ROOT / p4.predictor.reference_runs.format(seed=0), allow_pickle=True)
    te = split["test_idx"] if "test_idx" in split.files else None
    if te is None:
        raise KeyError(f"no test_idx in {list(split.files)}")
    Xt, yt = X.iloc[te], y[te]
    m = MLPPredictor(len(d["columns"]), list(d["hidden"]), len(classes), float(d["dropout"]))
    m.load_state_dict(d["state_dict"])
    m.eval()
    sc = FeatureScaler.from_dict(d["scaler"])
    yi = pd.Series(yt).map({c: i for i, c in enumerate(classes)}).to_numpy() if yt.dtype == object else yt

    def f1(Xd):
        with torch.no_grad():
            p = m(torch.from_numpy(sc.transform(Xd.to_numpy()))).argmax(1).numpy()
        return float(np.mean([2 * np.sum((p == c) & (yi == c)) / max(np.sum(p == c) + np.sum(yi == c), 1)
                              for c in range(len(classes)) if (yi == c).any()]))
    base = f1(Xt)
    rng = np.random.default_rng(0)
    rows = []
    for g, pref in CFG["importance_groups"].items():
        cols = [c for c in Xt.columns if any(c.startswith(p) for p in pref)]
        drops = []
        for _ in range(int(CFG["importance_repeats"])):
            Xp = Xt.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]
            drops.append(base - f1(Xp))
        rows.append({"group": g, "n_features": len(cols), "macro_f1_drop_mean": float(np.mean(drops)),
                     "macro_f1_drop_std": float(np.std(drops)), "base_macro_f1": base, "n_test": len(yt)})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ep = pd.read_csv(ROOT / "results/phase5/m1/episodes.csv")
    cases = pick_cases(ep)
    st = M1.Setup(False)
    specs, plan = M1.build_specs(st)
    jobs = []
    for c in cases:
        sc = next(x for x in st.design[c["mech"]]["scenarios"] if x["name"] == c["scenario"])
        for name, harness, mech, j, sid, fk in plan:
            if mech == c["mech"] and name in CFG["methods"] and j in (-1, int(CFG["train_seed"])):
                jobs.append({"case": c["case"], "harness": harness, "method": name, "mech": mech, "train_seed": j,
                             "scenario": sc, "seed": c["seed"], "spec": specs[sid], "p3": job_p3(st.p3d, sc)})
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(CFG["workers"])) as ex:
        res = list(ex.map(trace_job, jobs))
    print(f"{len(jobs)} trace episodes in {time.time() - t0:.0f} s")
    evs, rows = [], []
    for jb, r in zip(jobs, res):
        e = pd.DataFrame(r["events"])
        e["case"], e["method"] = r["case"], r["method"]
        evs.append(e)
        m1 = ep[(ep.method == r["method"]) & (ep.mech == jb["mech"]) & (ep.scenario == jb["scenario"]["name"]) &
                (ep.seed == jb["seed"]) &
                (ep.train_seed == jb["train_seed"])].total_cost_per_ue_min
        rows.append({**next(c for c in cases if c["case"] == r["case"]), "method": r["method"],
                     "cost_rerun": r["cost"], "cost_m1": float(m1.iloc[0]) if len(m1) else np.nan,
                     **{f"shield_{k}": v for k, v in r["shield"].items()}})
    pd.concat(evs, ignore_index=True).to_parquet(OUT / "failure_events.parquet", index=False)
    cdf = pd.DataFrame(rows)
    cdf["rerun_matches_m1"] = np.isclose(cdf.cost_rerun, cdf.cost_m1, rtol=0, atol=1e-9)
    cdf.to_csv(OUT / "failure_cases.csv", index=False)
    print(cdf[["case", "method", "cost_rerun", "cost_m1", "rerun_matches_m1"]].to_string())
    permutation_importance().to_csv(OUT / "permutation_importance.csv", index=False)


if __name__ == "__main__":
    main()

"""Phase 3 milestone 1 sanity runs (per-UE event mode unless stated).

  python scripts/phase3_m1_sanity.py [--episodes 3] [--workers 11]

1. Fit the state normaliser per mechanism on training-side episodes (seeds.normalizer_base + e; fixed and random
   policy alternating), with the XGBoost predictor in the state. Saved to results/phase3/m1/normalizer_<mech>.json.
2. Fixed parameters (the "no change" action: configured defaults) and a uniformly random agent, per mechanism,
   on training seeds (seeds.train_base + e): decisions, transitions, delayed-credit bookkeeping, KPIs, cost.
3. Predictor at Phase 3 decision points: calibration against the outcome each decision was charged with, and
   XGBoost vs GRU probabilities on the same decisions.
4. Per-cell periodic mode: fixed and random on one episode (A3).
Writes results/phase3/m1/{sanity.md, sanity_runs.csv, predictor_at_decisions.csv, normalizer_*.json}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import controller  # noqa: F401
from controller.actions import ActionSpace
from controller.config import load_phase3_config
from controller.predictors import CLASSES, load_predictor
from controller.rollout import FixedPolicy, RandomPolicy, run_episode
from controller.simpath import ROOT
from controller.state import Normalizer, StateBuilder

KPI = ["attempts_per_ue_min", "too_late_per_ue_min", "too_early_per_ue_min", "wrong_cell_per_ue_min",
       "ping_pong_per_ue_min", "rlf_per_ue_min", "ho_per_ue_s", "mean_tos_s", "mean_throughput_Mbps",
       "total_interruption_ms_per_ue_s", "mr_per_ue_s", "prep_per_ue_s", "reserved_cells_avg"]


def job(j: dict) -> dict:
    p3 = load_phase3_config(overrides={"state": {"predictor": j["predictor"], "use_predictor": True}})
    import torch
    torch.set_num_threads(int(p3.compute.torch_threads))
    acts = ActionSpace(p3, j["mech"])
    sb = StateBuilder(p3, acts, load_predictor(p3))
    if j.get("norm"):
        sb.norm = Normalizer.from_dict(j["norm"])
    pol = FixedPolicy(acts) if j["policy"] == "fixed" else RandomPolicy(acts, j["seed"] + 7)
    res = run_episode(p3, pol, sb, acts, j["seed"], j["mech"], j["mode"], normalise=j.get("norm") is not None,
                      store_raw_state=True)
    trs = res["transitions"]
    raw = np.stack([t.raw for t in trs]) if trs else np.zeros((0, sb.dim))
    out = {k: v for k, v in res.items() if k not in ("transitions", "env")}
    out.update(job=j["name"], mech=j["mech"], policy=j["policy"], mode=j["mode"], predictor=j["predictor"],
               seed=j["seed"], raw=raw, rewards=np.array([t.reward for t in trs]),
               outcomes=[t.outcomes for t in trs], keys=[(t.agent, round(t.t_s, 4)) for t in trs],
               n_actions=acts.n, state_dim=sb.dim)
    return out


def run(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(job, jobs))


def _auc(score: np.ndarray, pos: np.ndarray) -> float:
    """One-vs-rest ROC AUC (ranking quality, independent of calibration)."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(pos, score)) if 0 < pos.sum() < len(pos) else float("nan")


def ci(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--mechs", nargs="+", default=["a3", "ltm", "cho"])
    a = ap.parse_args()
    p3 = load_phase3_config()
    out = ROOT / p3.output_dir / "m1"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. normaliser on training-side episodes
    nf = int(p3.state.normalizer.fit_episodes)
    jobs = [{"name": "normfit", "mech": m, "policy": "fixed" if e % 2 == 0 else "random", "mode": "per_ue_event",
             "predictor": "xgb", "seed": int(p3.seeds.normalizer_base) + e} for m in a.mechs for e in range(nf)]
    res = run(jobs, a.workers)
    norms = {}
    for m in a.mechs:
        X = np.concatenate([r["raw"] for r in res if r["mech"] == m])
        norms[m] = Normalizer(float(p3.state.normalizer.std_floor)).fit(X).to_dict()
        (out / f"normalizer_{m}.json").write_text(json.dumps({**norms[m], "n_states": int(len(X)),
                                                              "seeds": [j["seed"] for j in jobs if j["mech"] == m]}))
    print(f"normaliser fitted ({time.time() - t0:.0f} s)", flush=True)

    # 2-4. sanity episodes
    seeds = [int(p3.seeds.train_base) + e for e in range(a.episodes)]
    jobs = [{"name": "main", "mech": m, "policy": pol, "mode": "per_ue_event", "predictor": "xgb", "seed": s,
             "norm": norms[m]} for m in a.mechs for pol in ("fixed", "random") for s in seeds]
    jobs += [{"name": "torch_same_decisions", "mech": "a3", "policy": "fixed", "mode": "per_ue_event",
              "predictor": "torch", "seed": s} for s in seeds]
    jobs += [{"name": "per_cell", "mech": "a3", "policy": pol, "mode": "per_cell_periodic", "predictor": "xgb",
              "seed": seeds[0], "norm": norms["a3"]} for pol in ("fixed", "random")]
    res = run(jobs, a.workers)
    print(f"sanity episodes done ({time.time() - t0:.0f} s)", flush=True)

    rows = []
    for r in res:
        d = {k: r[k] for k in ("job", "mech", "mode", "policy", "predictor", "seed", "n_decisions", "n_transitions",
                               "unresolved", "orphan_events", "unknown_labels", "outcome_cost_per_ue_min",
                               "wall_s", "policy_ms_per_decision", "n_actions", "state_dim")}
        d["reward_per_decision"] = float(r["rewards"].mean()) if len(r["rewards"]) else np.nan
        d["decisions_with_outcome"] = float(np.mean([len(o) > 0 for o in r["outcomes"]])) if r["outcomes"] else np.nan
        d.update({k: r["kpis"].get(k, np.nan) for k in KPI})
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sanity_runs.csv", index=False)

    # predictor at decision points: decisions charged with exactly one 5-class outcome
    pr = []
    for r in res:
        if r["job"] != "main":
            continue
        for x, o in zip(r["raw"], r["outcomes"]):
            if len(o) == 1 and o[0] in CLASSES:
                pr.append({"mech": r["mech"], "policy": r["policy"], "y": CLASSES.index(o[0]),
                           **{f"p_{c}": x[i] for i, c in enumerate(CLASSES)}})
    P = pd.DataFrame(pr)
    P.to_csv(out / "predictor_at_decisions.csv", index=False)
    cal = []
    for (m, pol), g in P.groupby(["mech", "policy"]):
        pp = g[[f"p_{c}" for c in CLASSES]].to_numpy()
        y = g.y.to_numpy()
        base = np.bincount(y, minlength=5) / len(y)
        nll = float(-np.log(np.clip(pp[np.arange(len(y)), y], 1e-9, 1)).mean())
        nll_base = float(-np.log(np.clip(base[y], 1e-9, 1)).mean())
        cal.append({"mech": m, "policy": pol, "n": len(y), **{f"freq_{c}": base[i] for i, c in enumerate(CLASSES)},
                    **{f"meanp_{c}": pp[:, i].mean() for i, c in enumerate(CLASSES)},
                    "nll": nll, "nll_base_rate": nll_base,
                    **{f"auc_{c}": _auc(pp[:, i], y == i) for i, c in enumerate(CLASSES)}})
    cal = pd.DataFrame(cal)

    # XGBoost vs GRU on identical decisions (fixed policy, same seeds -> same trajectory and decisions)
    cmp = []
    for s in seeds:
        rx = next(r for r in res if r["job"] == "main" and r["mech"] == "a3" and r["policy"] == "fixed" and r["seed"] == s)
        rt = next(r for r in res if r["job"] == "torch_same_decisions" and r["seed"] == s)
        same = rx["keys"] == rt["keys"]
        px, pt = rx["raw"][:, :5], rt["raw"][:, :5]
        cmp.append({"seed": s, "same_decisions": same, "n": len(px),
                    **({f"corr_{c}": float(np.corrcoef(px[:, i], pt[:, i])[0, 1]) for i, c in enumerate(CLASSES)}
                       if same else {}),
                    "xgb_ms": rx["policy_ms_per_decision"], "torch_ms": rt["policy_ms_per_decision"]})
    cmp = pd.DataFrame(cmp)

    main_df = df[df.job == "main"]
    agg = (main_df.groupby(["mech", "policy"])
           .agg({**{k: ci for k in ["outcome_cost_per_ue_min", "reward_per_decision", "too_late_per_ue_min",
                                    "ping_pong_per_ue_min", "too_early_per_ue_min", "wrong_cell_per_ue_min",
                                    "rlf_per_ue_min", "ho_per_ue_s"]},
                 "n_decisions": "mean", "n_transitions": "mean", "unresolved": "sum", "orphan_events": "sum",
                 "unknown_labels": "sum", "decisions_with_outcome": "mean", "wall_s": "mean",
                 "policy_ms_per_decision": "mean"}).reset_index())

    def md(t):
        t = t.copy()
        for c in t.columns:
            if t[c].dtype.kind == "f":
                t[c] = t[c].map(lambda v: f"{v:.3f}")
        return "\n".join(["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
                         + ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)])

    pc = df[df.job == "per_cell"][["policy", "n_decisions", "n_transitions", "unresolved", "orphan_events",
                                    "outcome_cost_per_ue_min", "reward_per_decision", "wall_s"]]
    text = ["# Phase 3 milestone 1: sanity runs", "",
            f"{a.episodes} training-seed episodes per (mechanism, policy), 60 s decisions + tail, 50 UEs, ISD 150 m, "
            "speed mix as Phase 1. Per-UE event-triggered mode, XGBoost predictor in the state. Mean ± 95 % CI over "
            "episodes (few episodes: indicative only).", "",
            "## Fixed parameters vs random agent", "", md(agg), "",
            "`outcome_cost_per_ue_min`: Phase 2 outcome costs charged to decisions, per UE-minute. "
            "`decisions_with_outcome`: share of decisions charged with at least one outcome (the rest led to no "
            "handover and no failure: reward = penalties only). `orphan_events`: outcome events of UEs that had "
            "not been asked for a decision yet.", "",
            "## Predictor at Phase 3 decision points", "",
            "Decisions charged with exactly one 5-class outcome. The predictor was trained at attempt instants "
            "(measurement report / first preparation); decision points come earlier (watch condition), so its "
            "calibration is checked here: mean predicted probability vs observed frequency, and NLL vs the "
            "base-rate NLL.", "", md(cal), "",
            "XGBoost vs GRU on identical decisions (A3, fixed policy, same seeds): correlation of probabilities "
            "and inference time per decision (whole state build incl. predictor, CPU, one process).", "", md(cmp), "",
            "## Per-cell periodic mode (A3, one episode)", "", md(pc), ""]
    (out / "sanity.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

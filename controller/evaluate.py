"""Evaluation harness shared by every controller and baseline.

Scenarios: every (UE speed, ISD) pair of config `scenarios` (all UEs at one speed). Seeds:
  evaluation  seeds.eval_base  + 1000 * scenario_index + e,  e < evaluation.episodes_per_scenario
  tuning      seeds.train_base + 1000 * scenario_index + e,  e < tuning_episodes_per_scenario
so baselines are tuned and agents trained on seeds that evaluation never uses.

A controller is a picklable spec dict {"name", "kind", ...}; `build_policy` turns it into a policy inside the
worker process. Kinds: fixed, random, static (params per scenario), mro, predictor_rule, agent (a trained
checkpoint). Metrics per episode are in METRICS; `aggregate` gives mean ± CI over episodes per scenario,
and `aggregate_over_scenarios` gives per-speed / overall figures as the mean of per-scenario means with the
standard errors combined (scenario-to-scenario spread is not noise, so episodes are not pooled).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd
from scipy import stats

from controller.actions import ActionSpace
from controller.config import load_phase3_config
from hosim.config import Cfg

METRICS = ["total_cost_per_ue_min", "ping_pong_per_ue_min", "too_late_per_ue_min", "too_early_per_ue_min",
           "wrong_cell_per_ue_min", "hof_per_ue_min", "rlf_per_ue_min", "ho_per_ue_s", "mean_tos_s",
           "mean_throughput_Mbps", "total_interruption_ms_per_ue_s", "signalling_per_ue_s", "reserved_cells_avg",
           "attempts_per_ue_min", "decisions_per_ue_s", "policy_ms_per_decision"]


def scenarios(p3) -> list[dict]:
    out = []
    for isd in p3.scenarios.isd_m:
        for v in p3.scenarios.speeds_kmh:
            out.append({"index": len(out), "name": f"v{int(v)}_isd{int(isd)}", "speed_kmh": float(v),
                        "isd_m": float(isd)})
    return out


def eval_seeds(p3, sc: dict) -> list[int]:
    return [int(p3.seeds.eval_base) + 1000 * sc["index"] + e for e in range(int(p3.evaluation.episodes_per_scenario))]


def tuning_seeds(p3, sc: dict) -> list[int]:
    return [int(p3.seeds.train_base) + 1000 * sc["index"] + e for e in range(int(p3.tuning_episodes_per_scenario))]


def build_policy(spec: dict, p3, mech: str, sc: dict, actions: ActionSpace):
    """-> (policy, state builder or None)."""
    from controller.rollout import FixedPolicy, RandomPolicy
    k = spec["kind"]
    if k == "fixed":
        return FixedPolicy(actions), None
    if k == "random":
        return RandomPolicy(actions, int(spec.get("seed", 0))), None
    if k == "static":
        from baselines.static import StaticPolicy
        params = spec["params"][sc["name"]] if sc["name"] in spec["params"] else spec["params"]["all"]
        return StaticPolicy(params), None
    if k == "steer":
        from baselines.static import SteerPolicy
        return SteerPolicy(actions, spec["params"][sc["name"]] if sc["name"] in spec["params"] else spec["params"]["all"]), None
    if k == "mro":
        from baselines.mro import MroPolicy
        return MroPolicy(p3, mech, actions, **spec["settings"]), None
    if k == "predictor_rule":
        from baselines.predictor_rule import PredictorRulePolicy
        return PredictorRulePolicy(p3, mech, actions, **spec["settings"]), None
    if k == "huang":
        from baselines.huang import HuangPolicy
        return HuangPolicy(p3, mech, actions, **spec["settings"]), None
    if k == "agent":
        from controller.train import load_agent_policy
        return load_agent_policy(spec["path"], p3, mech)
    raise ValueError(k)


def build_episode(spec: dict, p3, mech: str, sc: dict):
    """-> (policy, builder or None, action space) for one episode."""
    if spec["kind"] == "agent_weights":
        from controller.train import build_agent_policy
        return build_agent_policy(spec, p3, mech)
    if spec["kind"] == "agent":
        import torch
        from controller.train import make_components
        d = torch.load(spec["path"], map_location="cpu", weights_only=False)
        actions, _ = make_components(d["acfg"], p3, mech, with_predictor=False)
        pol, builder = build_policy(spec, p3, mech, sc, actions)
        return pol, builder, actions
    actions = ActionSpace(p3, mech)
    pol, builder = build_policy(spec, p3, mech, sc, actions)
    return pol, builder, actions


def _no_state_builder(policy):
    policy.needs_state = False
    return policy


def episode_job(job: dict) -> dict:
    import torch
    from controller.rollout import run_episode
    p3 = Cfg(job["p3"]) if "p3" in job else load_phase3_config(overrides=job.get("p3_overrides"))
    torch.set_num_threads(int(p3.compute.torch_threads))
    mech, sc, spec = job["mech"], job["scenario"], job["spec"]
    policy, builder, actions = build_episode(spec, p3, mech, sc)
    if builder is None:
        _no_state_builder(policy)
    mode = spec.get("mode", "per_ue_event")
    res = run_episode(p3, policy, builder, actions, job["seed"], mech, mode, sc["speed_kmh"], sc["isd_m"])
    k = res["kpis"]
    T = float(p3.control.episode.duration_s)
    row = {"controller": spec["name"], "mech": mech, "scenario": sc["name"], "speed_kmh": sc["speed_kmh"],
           "isd_m": sc["isd_m"], "seed": job["seed"], "total_cost_per_ue_min": res["total_cost_per_ue_min"],
           "hof_per_ue_min": res["hof_per_ue_min"],
           "signalling_per_ue_s": sum(float(k.get(c, 0.0) or 0.0) for c in
                                      ("mr_per_ue_s", "prep_per_ue_s", "rrc_reconfig_per_ue_s", "l1_reports_per_ue_s")),
           "decisions_per_ue_s": res["n_decisions"] / (float(p3.scenarios.n_ues) * T),
           "policy_ms_per_decision": res["policy_ms_per_decision"], "reward_sum": res["reward_sum"],
           "unresolved": res["unresolved"], "wall_s": res["wall_s"]}
    for m in METRICS:
        if m not in row:
            row[m] = float(k.get(m, np.nan))
    if job.get("keep_transitions"):
        row["transitions"] = res["transitions"]
    return row


class DeadlineReached(RuntimeError):
    """The time budget (env PHASE3_DEADLINE, epoch seconds) ran out; finished work is cached / checkpointed."""


def deadline_passed(margin_s: float = 0.0) -> bool:
    d = os.environ.get("PHASE3_DEADLINE")
    return bool(d) and time.time() + margin_s >= float(d)


def default_workers() -> int:
    return int(os.environ.get("PHASE3_WORKERS") or max(1, (os.cpu_count() or 2) - 1))


def _job_key(job: dict) -> str:
    """Content hash of an episode job (incl. the resolved config): same key = same episode result."""
    return hashlib.sha1(json.dumps(job, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _cache_dir(p3) -> pathlib.Path | None:
    if p3 is None or not bool(p3.compute.get("job_cache", True)):
        return None
    from controller.simpath import ROOT
    return ROOT / p3.output_dir / "job_cache"


def run_jobs(jobs: list[dict], workers: int | None = None, p3=None, progress: str | None = None) -> list[dict]:
    """Run episode jobs in worker processes; results in job order.

    p3: the resolved config, sent with every job (so in-memory overrides reach the workers); without it workers
    load config/phase3.yaml. With p3, finished episodes are cached in <output_dir>/job_cache/<key>.json (except
    jobs that return transitions: training is checkpointed per round instead), so an interrupted stage resumes
    at episode granularity. No new job starts once env PHASE3_DEADLINE has passed: DeadlineReached is raised
    after the running ones finish. `progress`: label for progress lines with an ETA (every ~10 % of the jobs).
    """
    if p3 is not None:
        d = p3.to_dict()
        jobs = [{**j, "p3": d} if "p3" not in j else j for j in jobs]
    cache = _cache_dir(p3)
    out: list = [None] * len(jobs)
    todo = []
    for i, j in enumerate(jobs):
        f = cache / f"{_job_key(j)}.json" if cache and not j.get("keep_transitions") else None
        if f is not None and f.exists():
            out[i] = json.loads(f.read_text())
        else:
            todo.append((i, f))
    n0, t0 = len(jobs) - len(todo), time.time()
    step = max(1, len(jobs) // 10)

    def done(i, f, r):
        out[i] = r
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(r, default=float))
        k = sum(x is not None for x in out)
        if progress and (k % step == 0 or k == len(jobs)) and k > n0:
            rate = (time.time() - t0) / (k - n0)
            print(f"  [{progress}] {k}/{len(jobs)} episodes, {rate:.1f} s/episode, "
                  f"ETA {rate * (len(jobs) - k) / 60:.1f} min", flush=True)

    workers = workers or default_workers()
    if workers == 1:
        for i, f in todo:
            if deadline_passed():
                raise DeadlineReached(progress or "run_jobs")
            done(i, f, episode_job(jobs[i]))
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        queue, running = list(todo), {}
        while queue or running:
            while queue and len(running) < workers and not deadline_passed():
                i, f = queue.pop(0)
                running[ex.submit(episode_job, jobs[i])] = (i, f)
            if not running:
                break
            fin, _ = wait(running, return_when=FIRST_COMPLETED)
            for fu in fin:
                i, f = running.pop(fu)
                done(i, f, fu.result())
        if queue:
            raise DeadlineReached(progress or "run_jobs")
    return out


def _with_weights_hash(spec: dict) -> dict:
    """Agent specs carry the SHA-1 of their weights file, so the episode cache key changes when an agent is
    retrained at the same path (otherwise cached episodes of the old weights would be reused)."""
    if spec.get("kind") != "agent" or "weights_sha1" in spec:
        return spec
    from controller.simpath import ROOT
    f = pathlib.Path(spec["path"])
    f = f if f.is_absolute() else ROOT / f
    return {**spec, "weights_sha1": hashlib.sha1(f.read_bytes()).hexdigest()}


def evaluate(specs: list[dict], p3, mech: str, scen: list[dict] | None = None, seeds_fn=eval_seeds,
             workers: int | None = None) -> pd.DataFrame:
    scen = scen or scenarios(p3)
    specs = [_with_weights_hash(sp) for sp in specs]
    jobs = [{"mech": mech, "scenario": sc, "spec": sp, "seed": s} for sp in specs for sc in scen
            for s in seeds_fn(p3, sc)[: sp.get("episodes")]]
    return pd.DataFrame(run_jobs(jobs, workers, p3, progress=f"evaluate {mech}"))


def _ci(x: np.ndarray, level: float) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def aggregate(df: pd.DataFrame, by: list[str], level: float = 0.95, metrics=METRICS) -> pd.DataFrame:
    """Mean and CI half-width (t-interval over episodes, or over whatever rows `df` holds) per group."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["n"] = len(g)
        for m in metrics:
            if m in g:
                r[m] = float(g[m].mean())
                r[m + "_ci"] = _ci(g[m].to_numpy(), level)
        rows.append(r)
    return pd.DataFrame(rows)


def aggregate_over_scenarios(df: pd.DataFrame, by: list[str], level: float = 0.95, metrics=METRICS) -> pd.DataFrame:
    """Per group in `by`: mean over its scenarios of the per-scenario episode means; CI half-width from the
    combined standard error sqrt(sum_s var_s / n_s) / S with a t quantile on sum_s (n_s - 1) dof."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        sc = g.groupby("scenario")
        r["n"], r["n_scenarios"] = len(g), sc.ngroups
        for m in metrics:
            if m not in g:
                continue
            mu, var, n = sc[m].mean(), sc[m].var(ddof=1), sc[m].count()
            r[m] = float(mu.mean())
            dof = int((n - 1).sum())
            se = float(np.sqrt((var / n).sum())) / len(mu)
            r[m + "_ci"] = float(stats.t.ppf(0.5 + level / 2, dof) * se) if dof > 0 and np.isfinite(se) else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def fmt_table(agg: pd.DataFrame, keys: list[str], metrics: list[str], digits: int = 3) -> str:
    cols = keys + metrics
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in agg.iterrows():
        cells = [str(r[k]) for k in keys]
        for m in metrics:
            v, c = r.get(m, np.nan), r.get(m + "_ci", np.nan)
            cells.append(f"{v:.{digits}f}" + (f" ± {c:.{digits}f}" if np.isfinite(c) else ""))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

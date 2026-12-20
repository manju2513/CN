"""One Phase 5 evaluation episode of any frozen method, and a cached process-pool runner.

Both harnesses build the policy with the unchanged Phase 3 / Phase 4 code:
  joint   joint.rollout.build_joint_policy (Q-network + its own MLP predictor; optional shield)
  phase3  controller.evaluate.build_episode (Phase 3 agents and every baseline)
and call controller.rollout.run_episode directly, so that the row can add what Phase 5 needs beyond the Phase 3 /
Phase 4 episode rows: RLFs by avoidability class for every method, the low percentile of per-UE throughput, and
the scenario factors (load, mobility, speed label).

Job: {"harness", "method", "mech", "train_seed" (-1 for baselines), "scenario", "seed", "spec", "p3", "key"}.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

SKIP_KPIS = {"n_ues", "ue_seconds"}


def _throughput_percentile(env, q: float) -> float:
    acc = env.sim.acc
    obs = np.asarray(acc.observed_s, float)
    m = obs > 0
    if not m.any():
        return float("nan")
    per_ue = np.asarray(acc.throughput_bit, float)[m] / obs[m] / 1e6
    return float(np.percentile(per_ue, q))


def episode_job(job: dict) -> dict:
    import torch
    from controller import simpath  # noqa: F401
    from controller.rollout import run_episode
    from hosim.config import Cfg
    p3 = Cfg(job["p3"])
    torch.set_num_threads(int(p3.compute.torch_threads))
    mech, sc, spec = job["mech"], job["scenario"], job["spec"]
    t0 = time.time()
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
    k = res["kpis"]
    T = float(p3.control.episode.duration_s)
    row = {"method": job["method"], "mech": mech, "train_seed": int(job["train_seed"]), "scenario": sc["name"],
           "scenario_index": int(sc["index"]), "speed": sc["speed"], "isd_m": sc["isd_m"],
           "cell_load": sc["cell_load"], "mobility": sc["mobility"], "seed": int(job["seed"]),
           "setting": job.get("setting", "nominal"),
           "total_cost_per_ue_min": res["total_cost_per_ue_min"], "hof_per_ue_min": res["hof_per_ue_min"],
           "signalling_per_ue_s": sum(float(k.get(c, 0.0) or 0.0) for c in
                                      ("mr_per_ue_s", "prep_per_ue_s", "rrc_reconfig_per_ue_s", "l1_reports_per_ue_s")),
           "decisions_per_ue_s": res["n_decisions"] / (float(p3.scenarios.n_ues) * T),
           "policy_ms_per_decision": res["policy_ms_per_decision"], "unresolved": res["unresolved"],
           f"throughput_p{job['throughput_q']:g}_Mbps": _throughput_percentile(res["env"], float(job["throughput_q"])),
           "episode_wall_s": time.time() - t0}
    for m, v in k.items():
        if m in SKIP_KPIS or m in row:
            continue
        try:
            row[m] = float(v)
        except (TypeError, ValueError):
            pass
    if hasattr(policy, "stats"):                       # shield: intervention counts per decision
        st = policy.stats
        n = max(st["decisions"], 1)
        row.update(shield_intervention_rate=st["interventions"] / n, shield_late_fired_rate=st["late_fired"] / n,
                   shield_early_fired_rate=st["early_fired"] / n, shield_fallback_rate=st["fallback"] / n)
    return row


def cache_file(cache_dir: pathlib.Path, key: str) -> pathlib.Path:
    return cache_dir / (hashlib.sha1(key.encode()).hexdigest()[:24] + ".json")


def run_cached(jobs: list[dict], workers: int, cache_dir: pathlib.Path, log=print, label: str = "eval",
               materialize=None) -> list[dict]:
    """Run jobs (each with a unique "key") in a process pool; each finished episode is written to
    cache_dir/<sha1(key)>.json at once, so an interrupted run resumes at episode granularity.
    materialize(job) -> full job, called only when the job is submitted (keeps large specs / configs out of the
    queued job list)."""
    materialize = materialize or (lambda j: j)
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = [cache_file(cache_dir, j["key"]) for j in jobs]
    out: list = [json.loads(f.read_text()) if f.exists() else None for f in files]
    todo = [i for i, r in enumerate(out) if r is None]
    n0, t0 = len(jobs) - len(todo), time.time()
    step = max(1, len(jobs) // 50)
    log(f"[{label}] {len(jobs)} episodes, {n0} cached, {len(todo)} to run on {workers} workers")

    def done(i, r):
        r = {**r, "key_sha1": files[i].stem, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        out[i] = r
        files[i].write_text(json.dumps(r, default=float))
        k = sum(x is not None for x in out)
        if (k - n0) % step == 0 or k == len(jobs):
            rate = (time.time() - t0) / max(k - n0, 1)
            log(f"[{label}] {k}/{len(jobs)} episodes, {rate:.1f} s/episode, ETA {rate * (len(jobs) - k) / 3600:.1f} h")

    if workers == 1:
        for i in todo:
            done(i, episode_job(materialize(jobs[i])))
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        queue, running = list(todo), {}
        while queue or running:
            while queue and len(running) < workers:
                i = queue.pop(0)
                running[ex.submit(episode_job, materialize(jobs[i]))] = i
            fin, _ = wait(running, return_when=FIRST_COMPLETED)
            for fu in fin:
                done(running.pop(fu), fu.result())
    return out

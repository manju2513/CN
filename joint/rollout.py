"""Rollout workers for joint training: the policy is the run's current Q-network AND current predictor (spec kind
"joint_weights"); every transition keeps its scaled predictor inputs (joint.features.FeatureStateBuilder).

Episode rows are those of controller.evaluate.episode_job (same KPIs); jobs run in a process pool like
controller.evaluate.run_jobs (no episode cache: training is checkpointed per round).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from controller.actions import ActionSpace
from controller.agents import AgentPolicy, QNet
from controller.evaluate import METRICS, DeadlineReached, deadline_passed, default_workers
from controller.state import Normalizer
from hosim.config import Cfg, deep_merge


def predictor_from_spec(d: dict, p3):
    from joint.runtime import MlpTorchPredictor
    m = p3.predictors.mlp
    d = {**d, "state_dict": {k: torch.as_tensor(v) for k, v in d["state_dict"].items()}}
    return MlpTorchPredictor(d, m.reference, str(m.calibration), True)


def build_joint_policy(spec: dict, p3, mech: str):
    from joint.features import FeatureStateBuilder
    pp3 = Cfg(deep_merge(p3.to_dict(), {"state": {"predictor": "mlp", "use_predictor": True}}))
    actions = ActionSpace(pp3, mech)
    builder = FeatureStateBuilder(pp3, actions, predictor_from_spec(spec["predictor"], pp3))
    builder.set_normalizer(Normalizer.from_dict(spec["normalizer"]))
    c = spec["agent_cfg"]
    net = QNet(c["state_dim"], c["n_actions"], c["hidden"], c["dueling"])
    net.load_state_dict({k: torch.as_tensor(v) for k, v in spec["weights"].items()})
    net.eval()
    return AgentPolicy(net, spec["eps"], spec["seed"]), builder, actions


def joint_episode_job(job: dict) -> dict:
    from controller.rollout import run_episode
    p3 = Cfg(job["p3"])
    torch.set_num_threads(int(p3.compute.torch_threads))
    mech, sc, spec = job["mech"], job["scenario"], job["spec"]
    policy, builder, actions = build_joint_policy(spec, p3, mech)
    res = run_episode(p3, policy, builder, actions, job["seed"], mech, "per_ue_event", sc["speed_kmh"], sc["isd_m"],
                      store_raw_state=bool(job.get("keep_transitions")))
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
        for t in res["transitions"]:          # raw = [raw state | predictor inputs]: keep the inputs only
            t.raw = np.asarray(t.raw[builder.dim:], np.float32)
        row["transitions"] = res["transitions"]
    return row


def run_joint_jobs(jobs: list[dict], workers: int | None, p3) -> list[dict]:
    d = p3.to_dict()
    jobs = [{**j, "p3": d} for j in jobs]
    if deadline_passed():
        raise DeadlineReached("run_joint_jobs")
    workers = workers or default_workers()
    if workers == 1:
        return [joint_episode_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(joint_episode_job, jobs))

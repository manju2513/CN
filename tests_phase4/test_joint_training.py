"""Joint training: (1) paired evaluation runs every method on identical environments (the Phase 3 evaluation
episodes the reference used); (2) an E2E gradient step with the predictor unfrozen changes the predictor
through the RL loss alone (lambda = 0) and through the CE term, and a frozen predictor never changes."""

import importlib.util
import pathlib
import shutil

import numpy as np
import pytest
import torch

from controller.evaluate import eval_seeds, scenarios
from controller.simpath import ROOT
from tests_phase4.conftest import load_train_joint


def _evaluate_joint():
    spec = importlib.util.spec_from_file_location("evaluate_joint", ROOT / "scripts" / "evaluate_joint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_evaluation_uses_identical_environments(p3_mlp, tmp_path):
    ej = _evaluate_joint()
    runs = []
    for k, m in enumerate(["dw", "e2e_lam1"]):
        d = tmp_path / m / "ltm" / f"seed{k}"
        d.mkdir(parents=True)
        (d / "final.pt").write_bytes(b"agent" + bytes([k]))
        (d / "predictor.pt").write_bytes(b"pred" + bytes([k]))
        runs.append({"method": m, "seed": k, "dir": d})
    ej.ROOT = tmp_path.parent                     # predictor paths are written relative to ROOT
    n_ep = 3
    jobs = ej.m2_jobs(p3_mlp, "ltm", runs, n_ep)
    envs = {}
    for j in jobs:
        envs.setdefault(j["spec"]["name"], []).append((j["scenario"]["name"], j["seed"]))
    expected = [(sc["name"], s) for sc in scenarios(p3_mlp) for s in eval_seeds(p3_mlp, sc)[:n_ep]]
    assert len(envs) == 2
    for name, e in envs.items():
        assert e == expected, name
    # each agent runs with its own predictor; everything else in the per-job config is the shared one
    paths = {j["spec"]["name"]: j["p3"]["predictors"]["mlp"]["path"] for j in jobs}
    assert len(set(paths.values())) == 2
    for j in jobs:
        a, b = dict(j["p3"]), p3_mlp.to_dict()
        a["predictors"], b["predictors"] = {**a["predictors"], "mlp": None}, {**b["predictors"], "mlp": None}
        assert a == b


@pytest.fixture()
def e2e_run(p3_mlp, tmp_path):
    """A JointTrainRun on a copy of the smoke stage-A checkpoint (skip if the smoke run was not made)."""
    tj = load_train_joint()
    from hosim.config import Cfg, deep_merge
    from joint.config import load_phase4_config
    p4 = load_phase4_config()
    p4 = Cfg(deep_merge(p4.to_dict(), {k: v for k, v in p4.smoke.to_dict().items() if k != "phase3"}))
    src = tj.two_stage_dirs(p4, "ltm", 0)[0]
    if not (src / "ckpt.pt").exists():
        pytest.skip("smoke stage-A checkpoint missing (train_joint.py --step two_stage --smoke)")
    out = tmp_path / "run"
    shutil.copytree(src, out)
    (out / "final.pt").unlink(missing_ok=True)
    from joint.data import LabelData, Rows
    rng = np.random.default_rng(0)
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    nf = len(base["scaler"]["mean"])
    rows = Rows(rng.normal(size=(64, nf)).astype(np.float32), None, rng.integers(0, 5, 64), np.arange(64))
    labels = LabelData(rows, rows, rows, None, ["a"] * 5, np.ones((5, 5)), 10)

    def make(lam, trainable=True):
        from joint.trainer import JointTrainRun
        m = {**tj.e2e_mcfg(p4, lam), "trainable": trainable}
        r = JointTrainRun(tj.two_stage_acfg(p4, p3_mlp, 2), p3_mlp, "ltm", out, 0, base, m, labels, lambda *_: None)
        if trainable:                         # stored predictor inputs for every replayed transition
            n = r.replay.size
            r.F[:n] = rng.normal(size=(n, nf))
            r.F2[:n] = rng.normal(size=(n, nf))
            r.hasf[:n], r.hasf2[:n] = True, True
        return r
    return make


def _pred_params(r):
    return [p.detach().clone() for p in r.pred.model.parameters()]


def test_e2e_step_updates_predictor_through_rl_loss(e2e_run):
    r = e2e_run(0.0)
    before = _pred_params(r)
    td, ce, gn = r.joint_update(64)
    assert np.isfinite(td) and ce == 0.0 and gn > 0
    assert any(not torch.equal(a, b) for a, b in zip(before, r.pred.model.parameters()))


def test_e2e_ce_term_adds_gradient(e2e_run):
    r0, r1 = e2e_run(0.0), e2e_run(1.0)
    r1.pred.model.load_state_dict(r0.pred.model.state_dict())
    r1.rng.bit_generator.state = r0.rng.bit_generator.state
    _, ce0, g0 = r0.joint_update(64)
    _, ce1, g1 = r1.joint_update(64)
    assert ce0 == 0.0 and ce1 > 0 and g1 != g0


def test_frozen_predictor_never_changes(e2e_run):
    r = e2e_run(0.0, trainable=False)
    before = _pred_params(r)
    for p in r.pred.model.parameters():
        assert not p.requires_grad
    r.agent.update(r.replay.sample(64, r.rng))
    assert all(torch.equal(a, b) for a, b in zip(before, r.pred.model.parameters()))

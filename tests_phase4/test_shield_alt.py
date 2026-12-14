"""Safety shield on toy probabilities (masks the right actions, thresholds hit the false-block rate, never blocks
"no change", falls back to it) and one ALT cycle (predictor phase changes the predictor and its calibration,
stored replay probabilities are recomputed only where inputs are stored, the Q-network then trains)."""

import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from controller.actions import ActionSpace
from controller.predictors import CLASSES
from controller.simpath import ROOT
from joint import shield as js
from tests_phase4.conftest import load_train_joint

TL, WC, PP, TE, OK = (CLASSES.index(c) for c in ("TOO_LATE", "WRONG_CELL", "PING_PONG", "TOO_EARLY", "SUCCESS"))


def _ltm(p3_mlp):
    a = ActionSpace(p3_mlp, "ltm")
    params = {"ltm_offset_dB": 4.0, "ltm_time_to_trigger_ms": 160.0}
    return a, params


def test_action_directions_follow_effective_change(p3_mlp):
    a, params = _ltm(p3_mlp)
    later, earlier = js.action_directions(a, params, 0, ["ltm_offset_dB", "ltm_time_to_trigger_ms"])
    for i, (d_off, d_ttt) in enumerate(a.table):
        assert later[i] == (d_off > 0 or d_ttt > 0)
        assert earlier[i] == (d_off < 0 or d_ttt < 0)
    noop = a.noop_index()
    assert not later[noop] and not earlier[noop]
    # at the top of the offset range and the end of the TTT list nothing can move later
    top = {"ltm_offset_dB": 8.0, "ltm_time_to_trigger_ms": 640.0}
    later, _ = js.action_directions(a, top, 0, ["ltm_offset_dB", "ltm_time_to_trigger_ms"])
    assert not later.any()


def test_shield_masks_the_right_actions(p3_mlp):
    a, params = _ltm(p3_mlp)
    later, earlier = js.action_directions(a, params, 0, ["ltm_offset_dB", "ltm_time_to_trigger_ms"])
    noop = a.noop_index()
    th = {"theta_late": 0.5, "theta_early": 0.4}
    late_risk = np.zeros((1, 5))
    late_risk[0, [OK, TL, WC]] = [0.3, 0.5, 0.2]               # P(TL) + P(WC) = 0.7 > 0.5
    early_risk = np.zeros((1, 5))
    early_risk[0, [OK, PP, TE]] = [0.5, 0.4, 0.1]              # P(PP) + P(TE) = 0.5 > 0.4
    calm = np.zeros((1, 5))
    calm[0, OK] = 1.0
    for P, exp_ok in ((late_risk, ~later), (early_risk, ~earlier), (calm, np.ones(a.n, bool))):
        l, e = js.risk_scores(P)
        ok, fl, fe, fb = js.allowed_mask(l[0], e[0], later, earlier, th, noop)
        np.testing.assert_array_equal(ok, exp_ok)
        assert ok[noop] and not fb
    both = np.zeros((1, 5))
    both[0, [TL, PP]] = [0.55, 0.45]
    l, e = js.risk_scores(both)
    ok, fl, fe, fb = js.allowed_mask(l[0], e[0], later, earlier, th, noop)
    assert fl and fe and ok[noop] and not (ok & (later | earlier)).any()
    # fallback: every action blocked -> "no change" only
    ok, *_, fb = js.allowed_mask(1.0, 1.0, np.ones(a.n, bool), np.ones(a.n, bool), th, noop)
    assert fb and ok.sum() == 1 and ok[noop]


def test_thresholds_hit_false_block_rate():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(5), size=20000)
    y = rng.integers(0, 5, size=20000)
    th = js.fit_thresholds(P, y, 0.1)
    late, early = js.risk_scores(P)
    assert abs((late[~np.isin(y, [TL, WC])] > th["theta_late"]).mean() - 0.1) < 0.005
    assert abs((early[~np.isin(y, [PP, TE])] > th["theta_early"]).mean() - 0.1) < 0.005


def test_shielded_policy_never_picks_blocked_action(p3_mlp):
    from controller.agents import QNet
    from controller.state import Normalizer
    a, params = _ltm(p3_mlp)
    dim = 5 + 8
    net = QNet(dim, a.n, [16])
    later, _ = js.action_directions(a, params, 0, ["ltm_offset_dB", "ltm_time_to_trigger_ms"])
    with torch.no_grad():                                      # make the best action a "later" one
        net.q.bias.zero_()
        net.q.bias[int(np.flatnonzero(later)[0])] = 100.0
    norm = Normalizer(1e-3)
    norm.mean, norm.std = np.zeros(dim, np.float32), np.ones(dim, np.float32)
    S = np.zeros((4, dim), np.float32)
    S[:, TL] = 0.9
    reqs = [{"params": params} for _ in range(4)]
    tp = ["ltm_offset_dB", "ltm_time_to_trigger_ms"]
    off = js.ShieldedPolicy(net, 0.0, 0, a, norm, {"theta_late": 2.0, "theta_early": 2.0}, tp)
    assert all(later[x] for x in off.act(S, reqs)) and off.stats["interventions"] == 0
    on = js.ShieldedPolicy(net, 0.0, 0, a, norm, {"theta_late": 0.5, "theta_early": 2.0}, tp)
    assert not any(later[x] for x in on.act(S, reqs)) and on.stats["interventions"] == 4
    expl = js.ShieldedPolicy(net, 1.0, 0, a, norm, {"theta_late": 0.5, "theta_early": 2.0}, tp)
    assert not any(later[x] for x in expl.act(np.repeat(S, 50, axis=0), reqs * 50))


@pytest.fixture()
def alt_run(p3_mlp, tmp_path):
    tj = load_train_joint()
    from hosim.config import Cfg, deep_merge
    from joint.config import load_phase4_config
    from joint.data import LabelData, Rows
    p4 = load_phase4_config()
    p4 = Cfg(deep_merge(p4.to_dict(), {k: v for k, v in p4.smoke.to_dict().items() if k != "phase3"}))
    src = tj.two_stage_dirs(p4, "ltm", 0)[0]
    if not (src / "ckpt.pt").exists():
        pytest.skip("smoke stage-A checkpoint missing (train_joint.py --step two_stage --smoke)")
    out = tmp_path / "run"
    shutil.copytree(src, out)
    (out / "final.pt").unlink(missing_ok=True)
    rng = np.random.default_rng(0)
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    cols = list(base["columns"])
    n = 400
    F = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
    for c in cols:
        if c.startswith("ctx__mech_"):
            F[c] = float(c == "ctx__mech_ltm")
    F["ctx__p_ltm_offset_dB"], F["ctx__p_ltm_time_to_trigger_ms"] = 4.0, 160.0
    rows = Rows(rng.normal(size=(n, len(cols))).astype(np.float32), F, rng.integers(0, 5, n), np.arange(n))
    labels = LabelData(rows, rows, rows, rng.dirichlet(np.ones(5), n).astype(np.float32), list(CLASSES),
                       np.ones((5, 5)), 10)
    from joint.trainer import JointTrainRun
    r = JointTrainRun(tj.two_stage_acfg(p4, p3_mlp, 2), p3_mlp, "ltm", out, 0, base, tj.alt_mcfg(p4), labels,
                      lambda *_: None)
    k = r.replay.size // 2                                     # only the second half has stored inputs
    r.F[k:r.replay.size] = rng.normal(size=(r.replay.size - k, len(cols)))
    r.hasf[k:r.replay.size] = True
    return r, k


def test_alt_cycle(alt_run):
    r, k = alt_run
    before = [p.detach().clone() for p in r.pred.model.parameters()]
    T0, s_old = r.cal["T"], r.replay.s.copy()
    info = r.alt_predictor_phase(5)
    assert info["alt_pred_steps"] == 5 and np.isfinite(info["alt_pred_loss"]) and info["alt_regret_mean"] >= 0
    assert any(not torch.equal(a, b) for a, b in zip(before, r.pred.model.parameters()))
    assert r.cal["T"] != T0 and float(r.pred.cal_T) == pytest.approx(r.cal["T"])
    assert not any(p.requires_grad for p in r.pred.model.parameters())     # fixed during the controller phase
    r.refresh_replay_probs()
    n = r.replay.size
    np.testing.assert_array_equal(r.replay.s[:k], s_old[:k])                # no stored inputs: unchanged
    np.testing.assert_array_equal(r.replay.s[k:n, 5:], s_old[k:n, 5:])      # only the probability columns move
    assert not np.allclose(r.replay.s[k:n, :5], s_old[k:n, :5])
    p = r.replay.s[k:n, :5] * r.sd.numpy() + r.mu.numpy()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-4)
    assert r._payload()["calibration"][r.cal_name]["T"] == r.cal["T"]

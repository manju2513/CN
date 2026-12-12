"""Milestone 2: baselines, DQN agent, evaluation harness."""

import numpy as np
import pandas as pd
import pytest
import torch

from controller.actions import ActionSpace
from controller.agents import DQNAgent
from controller.config import load_phase3_config, sim_config
from controller.evaluate import aggregate, eval_seeds, scenarios, tuning_seeds
from controller.state import StateBuilder

P3 = load_phase3_config()


def test_evaluation_and_tuning_seeds_are_disjoint_and_per_scenario():
    sc = scenarios(P3)
    ev = {s for x in sc for s in eval_seeds(P3, x)}
    tu = {s for x in sc for s in tuning_seeds(P3, x)}
    assert not ev & tu
    assert len(ev) == len(sc) * int(P3.evaluation.episodes_per_scenario)
    assert len(sc) == len(P3.scenarios.speeds_kmh) * len(P3.scenarios.isd_m)


def test_static_policy_sets_global_params_before_warmup_and_never_changes_them():
    from baselines.static import StaticPolicy
    from hosim.env import EventDecisionEnv
    pol = StaticPolicy({"a3_offset_dB": 5.0, "time_to_trigger_ms": 320})
    env = EventDecisionEnv(sim_config(P3, 30, 150), "a3", "per_ue_event", 0.0, duration_s=1.0, tail_s=0.0)
    env.reset(1, pol.initial_params)
    p = env.sim.mechanism.get_params(0)
    assert p["a3_offset_dB"] == 5.0 and p["time_to_trigger_ms"] == 320
    assert pol.act(None, [{"agent": 0}, {"agent": 1}]) == [None, None]


def _mro(**kw):
    from baselines.mro import MroPolicy
    a = ActionSpace(P3, "a3")
    pol = MroPolicy(P3, "a3", a, **{"period_s": 1.0, "offset_step_dB": 1.0, "ttt_steps": 1, **kw})
    pol.reset_episode(0)
    return pol


def test_mro_moves_later_after_early_outcomes_and_earlier_after_late_ones():
    pol = _mro()
    req = lambda c, t, off=3.0, ttt=160.0: {"agent": c, "t_s": t, "params": {"a3_offset_dB": off,
                                                                            "time_to_trigger_ms": ttt}}
    assert pol.act(None, [req(0, 0.0), req(1, 0.0)]) == [None, None]          # first call starts the period
    pol.observe([{"type": "defining", "attempt_id": 1, "agent": 0}, {"type": "label", "attempt_id": 1, "label": "PING_PONG"},
                 {"type": "defining", "attempt_id": 2, "agent": 1}, {"type": "label", "attempt_id": 2, "label": "TOO_LATE"},
                 {"type": "rlf_no_attempt", "label": "TOO_LATE_NO_HO", "agent": 1}])
    assert pol.act(None, [req(0, 0.5), req(1, 0.5)]) == [None, None]          # period not over yet
    out = pol.act(None, [req(0, 1.0), req(1, 1.0)])
    assert out[0] == {"a3_offset_dB": 4.0, "time_to_trigger_ms": 256.0}
    assert out[1] == {"a3_offset_dB": 2.0, "time_to_trigger_ms": 128.0}
    assert pol.act(None, [req(0, 2.0)]) == [None]                             # counters were reset


def test_mro_clips_to_the_action_range_and_ignores_wrong_cell():
    pol = _mro(offset_step_dB=2.0)
    pol.act(None, [{"agent": 0, "t_s": 0.0, "params": {}}])
    pol.observe([{"type": "defining", "attempt_id": 1, "agent": 0}, {"type": "label", "attempt_id": 1, "label": "TOO_EARLY"},
                 {"type": "defining", "attempt_id": 2, "agent": 0}, {"type": "label", "attempt_id": 2, "label": "WRONG_CELL"}])
    out = pol.act(None, [{"agent": 0, "t_s": 1.0, "params": {"a3_offset_dB": 7.5, "time_to_trigger_ms": 1280.0}}])
    assert out == [{"a3_offset_dB": 8.0, "time_to_trigger_ms": 1280.0}]


def test_base_paper_absolute_actions_cover_hom_and_ttt():
    from baselines.base_paper import AbsoluteActions
    a = AbsoluteActions(P3, "a3")
    assert a.n == len(a.hom) * len(a.ttt)
    assert a.decode(0, {}) == {"a3_offset_dB": float(a.hom[0]), "time_to_trigger_ms": a.ttt[0]}
    assert a.decode(a.n - 1, {}) == {"a3_offset_dB": float(a.hom[-1]), "time_to_trigger_ms": a.ttt[-1]}
    with pytest.raises(ValueError):
        a.decode(a.n, {})
    with pytest.raises(ValueError):
        AbsoluteActions(P3, "cho")


def test_dqn_target_uses_next_state_and_gamma():
    ag = DQNAgent(2, 2, [], gamma=0.5, lr=0.0, target_update_steps=10**9)
    with torch.no_grad():                                  # linear Q: Q(s) = W s
        ag.net.q.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]])); ag.net.q.bias.zero_()
        ag.target.load_state_dict(ag.net.state_dict())
    b = {"s": np.array([[1.0, 0.0]], np.float32), "a": np.array([0]), "r": np.array([1.0], np.float32),
         "s2": np.array([[0.0, 4.0]], np.float32), "done": np.array([False])}
    # y = 1 + 0.5 * max(Q_target(s2)) = 1 + 0.5 * 4 = 3; Q(s, 0) = 1 -> Huber(1 - 3, delta 1) = 1.5
    assert ag.update(b) == pytest.approx(1.5)
    b["done"] = np.array([True])                           # terminal: y = r = 1 -> loss 0
    assert ag.update(b) == pytest.approx(0.0)


def test_double_dqn_selects_with_online_and_evaluates_with_target():
    ag = DQNAgent(1, 2, [], gamma=1.0, lr=0.0, double=True, target_update_steps=10**9)
    with torch.no_grad():
        ag.net.q.weight.copy_(torch.tensor([[1.0], [0.0]])); ag.net.q.bias.zero_()   # online prefers action 0
        ag.target.q.weight.copy_(torch.tensor([[0.0], [5.0]])); ag.target.q.bias.zero_()
    b = {"s": np.array([[0.0]], np.float32), "a": np.array([1]), "r": np.array([0.0], np.float32),
         "s2": np.array([[1.0]], np.float32), "done": np.array([False])}
    # a* = argmax online(s2) = 0, y = Q_target(s2, 0) = 0; Q(s, 1) = 0 -> loss 0 (plain DQN would give y = 5)
    assert ag.update(b) == pytest.approx(0.0)


def test_target_network_is_copied_every_n_steps():
    ag = DQNAgent(2, 3, [8], gamma=0.9, lr=0.1, target_update_steps=2)
    b = {"s": np.ones((4, 2), np.float32), "a": np.array([0, 1, 2, 0]), "r": np.ones(4, np.float32),
         "s2": np.ones((4, 2), np.float32), "done": np.zeros(4, bool)}
    t0 = [p.clone() for p in ag.target.parameters()]
    ag.update(b)
    assert all(torch.equal(a, b_) for a, b_ in zip(t0, ag.target.parameters()))
    ag.update(b)
    assert all(torch.equal(a, b_) for a, b_ in zip(ag.net.parameters(), ag.target.parameters()))


def test_aggregate_gives_mean_and_t_interval():
    df = pd.DataFrame({"c": ["x"] * 4, "total_cost_per_ue_min": [1.0, 2.0, 3.0, 4.0]})
    r = aggregate(df, ["c"], 0.95, metrics=["total_cost_per_ue_min"]).iloc[0]
    assert r.total_cost_per_ue_min == 2.5
    assert r.total_cost_per_ue_min_ci == pytest.approx(3.182446 * np.std([1, 2, 3, 4], ddof=1) / 2, rel=1e-5)


def test_overall_aggregate_averages_scenarios_and_ignores_between_scenario_spread():
    from controller.evaluate import aggregate_over_scenarios
    df = pd.DataFrame({"c": ["x"] * 4, "scenario": ["a", "a", "b", "b"], "total_cost_per_ue_min": [1.0, 3.0, 101.0, 103.0]})
    r = aggregate_over_scenarios(df, ["c"], 0.95, metrics=["total_cost_per_ue_min"]).iloc[0]
    assert r.total_cost_per_ue_min == 52.0
    se = np.sqrt(2 / 2 + 2 / 2) / 2                         # var 2 in each scenario, n 2, S 2
    assert r.total_cost_per_ue_min_ci == pytest.approx(stats_t(0.975, 2) * se)


def stats_t(q, dof):
    from scipy import stats
    return stats.t.ppf(q, dof)


def test_fast_history_features_are_bit_identical_to_phase2():
    from controller import fastfeat
    rng = np.random.default_rng(3)
    for n in (1, 3, 40):
        W = rng.normal(-90, 8, size=(n, 12, 4, 3)).astype(np.float32)
        W[rng.random(W.shape) < 0.15] = np.nan                       # gaps (unreported cells / steps)
        W[0, :, 2, :] = np.nan                                       # an all-NaN series
        tc = rng.integers(-1, 4, n)
        a = fastfeat.ORIGINAL(W, tc, 4, 0.05)
        b = fastfeat.history_features(W, tc, 4, 0.05)
        assert list(a) == list(b)
        for k in a:
            assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k], equal_nan=True), k


def test_bandit_is_a_one_step_value_model(tmp_path):
    from controller.train import TrainRun
    norm = {"mean": [0.0], "std": [1.0]}
    acfg = {"algo": "bandit", "state": "main", "actions": "main", "use_predictor": False, "hidden": [8], "gamma": 0.9}
    r = TrainRun(acfg, P3, "a3", tmp_path / "b", 0, norm, log=lambda m: None)
    assert r.agent.gamma == 0.0 and not r.agent.double and not r.agent.net.dueling
    acfg = {**acfg, "algo": "dqn", "double": True, "dueling": True, "use_predictor": True}
    r = TrainRun(acfg, P3, "a3", tmp_path / "d", 0, norm, log=lambda m: None)
    assert r.agent.gamma == 0.9 and r.agent.double and r.agent.net.dueling
    assert r.agent.cfg["state_dim"] == StateBuilder(P3, ActionSpace(P3, "a3"), shape_only=True).dim   # with p_* inputs


def test_huang_lowers_the_exec_offset_on_predicted_failure_and_relaxes_back(monkeypatch):
    from baselines.huang import HuangPolicy
    pol = HuangPolicy(P3, "cho", ActionSpace(P3, "cho"), threshold=0.5, step_dB=1.0)
    probs = iter([0.9, 0.9, 0.1, 0.1, 0.1])
    monkeypatch.setattr(pol.pred, "predict_proba_requests",
                        lambda reqs: np.array([[0, 0, next(probs), 0, 0] for _ in reqs], float))
    cur = 2.0
    seen = []
    for _ in range(5):
        a = pol.act(None, [{"params": {"exec_offset_dB": cur}}])[0]
        cur = a["exec_offset_dB"] if a else cur
        seen.append(cur)
    assert seen == [1.0, 0.0, 1.0, 2.0, 2.0]                        # never above the configured default (2 dB)
    with pytest.raises(ValueError):
        HuangPolicy(P3, "a3", ActionSpace(P3, "a3"), 0.5, 1.0)


def test_n_step_transitions():
    import numpy as np
    from controller.credit import Transition
    from controller.train import n_step_transitions
    s = [np.full(2, k, np.float32) for k in range(5)]
    # agent 7: decisions at t = 0, 1, 2 (rewards -1, -2, -3), last one done; agent 8: one decision; order shuffled
    ch = [Transition(s[2], 2, -3.0, None, True, 7, 2.0), Transition(s[0], 0, -1.0, s[1], False, 7, 0.0),
          Transition(s[4], 1, -5.0, None, True, 8, 0.5), Transition(s[1], 1, -2.0, s[2], False, 7, 1.0)]
    one = n_step_transitions(ch, 1, 0.9)
    assert [x[2] for x in one] == [-3.0, -1.0, -5.0, -2.0]
    out = {(x[0][0], x[3] is None): x for x in n_step_transitions(ch, 2, 0.5)}
    a0 = out[(0.0, False)]
    assert a0[2] == -1.0 + 0.5 * -2.0 and np.array_equal(a0[3], s[2]) and not a0[4]
    a1 = out[(1.0, True)]                                  # truncated by the agent's last decision
    assert a1[2] == -2.0 + 0.5 * -3.0 and a1[4]
    assert out[(2.0, True)][2] == -3.0 and out[(4.0, True)][2] == -5.0
    assert len(out) == 4


def test_time_discount_does_not_depend_on_number_of_decisions(tmp_path):
    import numpy as np
    from controller.credit import DelayedCredit
    from controller.agents import DQNAgent
    from controller.config import load_phase3_config
    from controller.replay import ReplayBuffer
    from controller.train import time_discounted_transitions
    p3 = load_phase3_config()
    cost, z, acc = p3.reward.outcome_cost.to_dict(), np.zeros(2, np.float32), np.zeros((8, 7))

    def ret(times):
        """Discounted return at t = 0 of one UE deciding at `times`; RLF at 3.2 s, attempt fixed at 4.1 s."""
        c = DelayedCredit(p3)
        evs = [(3.2, {"type": "rlf_no_attempt", "agent": 7, "label": "TOO_LATE_NO_HO", "t_s": 3.2}),
               (4.1, {"type": "defining", "agent": 7, "attempt_id": 1, "t_s": 4.1})]
        for t, e in sorted([(t, None) for t in times] + evs, key=lambda x: x[0]):
            c.decide(7, t, z, 0, acc[7]) if e is None else c.event(e)
        c.event({"type": "label", "attempt_id": 1, "label": "TOO_LATE"})
        c.end_episode(acc)
        G = 0.0
        for s, a, r, s2, done, g in reversed(time_discounted_transitions(c.pop_ready(), 0.9, 2.0, cost)):
            G = r + g * G
        return G
    expect = -5 * 0.9 ** 1.6 - 5 * 0.9 ** 2.05
    for times in ([0.0], [0.0, 3.0], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]):
        assert abs(ret(times) - expect) < 1e-9
    b = ReplayBuffer(10, 2)
    b.add(z, 0, -1.0, z, False, disc=0.7)
    b.save(tmp_path / "r")
    smp = ReplayBuffer.load(tmp_path / "r").sample(4, np.random.default_rng(0))
    assert np.allclose(smp["disc"], 0.7)
    old = ReplayBuffer(10, 2)                              # without per-transition discounts: agent's gamma is used
    old.add(z, 0, -1.0, z, False)
    x = old.sample(4, np.random.default_rng(0))
    assert "disc" not in x
    l1, l2 = (DQNAgent(2, 3, [8], 0.7, 1e-3, seed=0).update(b_) for b_ in (x, smp))
    assert abs(l1 - l2) < 1e-6

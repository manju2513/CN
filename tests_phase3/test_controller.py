"""Phase 3 milestone 1: action mapping, delayed credit, replay buffer, normalisation, env wrapper, predictor hooks."""

import numpy as np
import pytest
import torch

from controller.actions import ActionSpace
from controller.config import load_phase3_config, sim_config
from controller.credit import DelayedCredit
from controller.replay import ReplayBuffer
from controller.state import Normalizer, StateBuilder

P3 = load_phase3_config()


def idx(space, choice):
    return space.table.index(tuple(choice))


# ------------------------------------------------------------------ action index -> parameters, clipping
def test_a3_table_is_offset_major_and_has_15_actions():
    a = ActionSpace(P3, "a3")
    assert a.n == 15 and a.params == ["a3_offset_dB", "time_to_trigger_ms"]
    assert a.table[0] == (-2, -1) and a.table[1] == (-2, 0) and a.table[-1] == (2, 1)


def test_a3_decode_moves_and_clips():
    a = ActionSpace(P3, "a3")
    p = {"a3_offset_dB": 2.0, "time_to_trigger_ms": 160.0}
    assert a.decode(idx(a, (1, -1)), p) == {"a3_offset_dB": 3.0, "time_to_trigger_ms": 128.0}
    assert a.decode(idx(a, (0, 0)), p) == {"a3_offset_dB": 2.0, "time_to_trigger_ms": 160.0}
    hi = {"a3_offset_dB": 7.5, "time_to_trigger_ms": 1280.0}
    assert a.decode(idx(a, (2, 1)), hi) == {"a3_offset_dB": 8.0, "time_to_trigger_ms": 1280.0}   # clipped
    lo = {"a3_offset_dB": 1.0, "time_to_trigger_ms": 40.0}
    assert a.decode(idx(a, (-2, -1)), lo) == {"a3_offset_dB": 0.0, "time_to_trigger_ms": 40.0}
    off_list = {"a3_offset_dB": 2.0, "time_to_trigger_ms": 150.0}                             # not on the list
    assert a.decode(idx(a, (0, 1)), off_list)["time_to_trigger_ms"] == 256.0                     # 160 -> next


def test_a3_ttt_values_are_3gpp_values():
    from hosim.constants import TTT_ALLOWED_MS
    a = ActionSpace(P3, "a3")
    assert set(a.dims[1].values) <= set(float(v) for v in TTT_ALLOWED_MS)


def test_cho_action_set_and_max_candidates():
    a = ActionSpace(P3, "cho")
    assert a.n == 5 * 3 * 4
    p = {"exec_offset_dB": 0.5, "prep_offset_dB": 3.5}
    out = a.decode(idx(a, (-2, 1, 3)), p, max_cand=4)
    assert out == {"exec_offset_dB": 0.0, "prep_offset_dB": 4.0, "max_candidates": 3.0}
    assert a.decode(a.noop_index(2), p, max_cand=2) == {"exec_offset_dB": 0.5, "prep_offset_dB": 3.5,
                                                        "max_candidates": 2.0}


def test_invalid_index_raises():
    a = ActionSpace(P3, "ltm")
    with pytest.raises(ValueError):
        a.decode(a.n, {"ltm_offset_dB": 2.0, "ltm_time_to_trigger_ms": 160.0})
    with pytest.raises(ValueError):
        a.decode(1.5, {"ltm_offset_dB": 2.0, "ltm_time_to_trigger_ms": 160.0})


def test_continuous_maps_onto_ranges_and_snaps():
    a = ActionSpace(P3, "a3")
    assert a.decode_continuous([-1, -1]) == {"a3_offset_dB": 0.0, "time_to_trigger_ms": 40.0}
    assert a.decode_continuous([1, 1]) == {"a3_offset_dB": 8.0, "time_to_trigger_ms": 1280.0}
    v = a.decode_continuous([0.13, 0.0])["a3_offset_dB"]
    assert v % 0.5 == 0 and 0 <= v <= 8
    assert a.decode_continuous([5.0, -5.0]) == {"a3_offset_dB": 8.0, "time_to_trigger_ms": 40.0}    # clipped


# ------------------------------------------------------------------ delayed credit on a toy trace
def _acc(x):
    return np.array([x, 0, 0, 0, 0, 0, 0], float)                    # interruption seconds only


def test_delayed_reward_waits_for_the_label_and_charges_the_decision_in_force():
    c = DelayedCredit(P3)
    w_int = float(P3.reward.penalties.interruption_per_s)
    c.decide(7, 10.0, np.zeros(2), 3, _acc(0.0))
    c.event({"type": "defining", "attempt_id": 1, "ue": 7, "agent": 7, "t_s": 10.2, "kind": "HO_EXEC"})
    c.decide(7, 10.6, np.ones(2), 4, _acc(0.05))                    # closes decision 1; label not known yet
    assert c.pop_ready() == []
    c.event({"type": "label", "attempt_id": 1, "label": "PING_PONG"})
    (tr,) = c.pop_ready()
    assert tr.action == 3 and tr.t_s == 10.0 and not tr.done
    assert tr.reward == pytest.approx(-float(P3.reward.outcome_cost.PING_PONG) - w_int * 0.05)
    np.testing.assert_array_equal(tr.next_state, np.ones(2))
    c.event({"type": "rlf_no_attempt", "ue": 7, "agent": 7, "t_s": 11.0, "label": "TOO_LATE_NO_HO"})
    c.event({"type": "label", "attempt_id": 99, "label": "PREP_RELEASED"})   # belongs to no decision: ignored
    c.end_episode(np.stack([_acc(0.05)] * 8))
    (tr2,) = c.pop_ready()
    assert tr2.done and tr2.next_state is None and tr2.action == 4
    assert tr2.reward == pytest.approx(-float(P3.reward.outcome_cost.TOO_LATE_NO_HO))


def test_unlabelled_attempts_become_unresolved_at_the_end():
    c = DelayedCredit(P3)
    c.decide(0, 1.0, np.zeros(1), 0, _acc(0))
    c.event({"type": "defining", "attempt_id": 5, "ue": 0, "agent": 0, "t_s": 1.1, "kind": "HO_EXEC"})
    c.end_episode(np.stack([_acc(0)]))
    (tr,) = c.pop_ready()
    assert tr.outcomes == ["UNRESOLVED"] and c.n_unresolved == 1


def test_events_before_any_decision_are_orphans():
    c = DelayedCredit(P3)
    c.event({"type": "defining", "attempt_id": 1, "ue": 0, "agent": 0, "t_s": 1.0, "kind": "RLF"})
    assert c.n_orphan == 1 and c.pop_ready() == []


# ------------------------------------------------------------------ replay buffer stores indices
def test_replay_stores_integer_indices_not_values(tmp_path):
    b = ReplayBuffer(10, 3)
    b.add(np.zeros(3), 7, -1.0, np.ones(3), False)
    b.add(np.zeros(3), np.int64(2), 0.0, None, True)
    assert b.a.dtype == np.int64 and list(b.a[:2]) == [7, 2] and b.done[1]
    with pytest.raises(TypeError):
        b.add(np.zeros(3), 2.5, 0.0, None, True)                    # a parameter value, not an index
    with pytest.raises(TypeError):
        b.add(np.zeros(3), 3.0, 0.0, None, True)
    b.save(tmp_path / "rb")
    b2 = ReplayBuffer.load(tmp_path / "rb")
    assert b2.a.dtype == np.int64 and list(b2.a[:2]) == [7, 2] and len(b2) == 2


# ------------------------------------------------------------------ normalisation uses training stats only
def test_normaliser_uses_training_statistics_only():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 2.0, size=(1000, 3))
    n = Normalizer(1e-3).fit(train)
    test = rng.normal(-50.0, 10.0, size=(200, 3))                   # very different batch
    z = n.transform(test)
    np.testing.assert_allclose(z, (test - train.mean(0)) / train.std(0), rtol=1e-4)
    assert abs(z.mean()) > 5                                         # not re-standardised on the test batch
    with pytest.raises(RuntimeError):
        n.fit(test)                                                  # frozen
    with pytest.raises(RuntimeError):
        Normalizer(1e-3).transform(test)                             # must be fitted first


def test_state_builder_transform_requires_fitted_normaliser():
    sb = StateBuilder(load_phase3_config(overrides={"state": {"use_predictor": False}}), ActionSpace(P3, "a3"))
    with pytest.raises(RuntimeError):
        sb.norm.transform(np.zeros((1, sb.dim)))


# ------------------------------------------------------------------ per-UE hook and env wrapper
def test_per_ue_override_affects_only_that_ue():
    from hosim.simulator import Simulator
    sim = Simulator(sim_config(P3), seed=1, mechanism="a3")
    m = sim.mechanism
    serv = sim.serving
    base = m.pv("a3_offset_dB", serv)
    np.testing.assert_array_equal(base, m.params["a3_offset_dB"][serv])
    m.set_ue_params(3, a3_offset_dB=6.0)
    v = m.pv("a3_offset_dB", serv)
    assert v[3] == 6.0 and np.array_equal(np.delete(v, 3), np.delete(base, 3))
    assert m.effective_params(3, int(serv[3]))["a3_offset_dB"] == 6.0
    m.clear_ue_params(3)
    np.testing.assert_array_equal(m.pv("a3_offset_dB", serv), base)
    with pytest.raises(ValueError):
        m.set_ue_params(1, time_to_trigger_ms=150.0)                 # not a TS 38.331 value


def test_wrapper_with_no_actions_reproduces_the_plain_simulator():
    from hosim.env import EventDecisionEnv
    from hosim.simulator import Simulator
    cfg = sim_config(P3)
    env = EventDecisionEnv(cfg, "a3", "per_ue_event", 0.0, duration_s=5.0, tail_s=1.0)
    reqs, _, done = env.reset(11)
    n = len(reqs)
    while not done:
        reqs, _, done = env.step({})
        n += len(reqs)
    sim = Simulator(cfg, seed=11, mechanism="a3")
    sim.run(env.sim.t_s - sim.t_s + 1e-9)
    key = lambda rows: [(r["t_s"], r["ue"], r["event"], r["attempt_id"]) for r in rows]
    assert n > 0 and key(env.sim.log.rows) == key(sim.log.rows)


# ------------------------------------------------------------------ Phase 4 hook: gradients reach the predictor
def test_unfrozen_torch_predictor_gets_gradients_frozen_does_not():
    from controller.predictors import TorchPredictor
    pred = TorchPredictor.load(P3.predictors.torch.path, freeze_predictor=True)
    rng = np.random.default_rng(0)
    W = rng.normal(-90, 5, size=(4, 200, 5, 3)).astype(np.float32)
    ctx = [{"mechanism": "a3", "target_col": 1, "speed_kmh": 30.0, "heading_rad": 0.3, "p_a3_offset_dB": 2.0,
            "p_time_to_trigger_ms": 160.0}] * 4
    x, c = pred.prepare(W, ctx)
    out = pred(x, c)
    assert not out.requires_grad and not any(p.requires_grad for p in pred.parameters() if p.dim())
    pred.set_frozen(False)
    loss = pred(x, c)[:, 2].sum()
    loss.backward()
    g = [p.grad for p in pred.model.parameters()]
    assert all(t is not None for t in g) and sum(float(t.abs().sum()) for t in g) > 0

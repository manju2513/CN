"""Gymnasium environment: API conformance, determinism, action decoding, per-event outcomes."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from hosim.env import HandoverEnv
from hosim.labeling import label_attempts


def make(action="discrete", scope="global", mech="a3", n_ues=10, dur=4, **extra):
    ov = {"mobility": {"n_ues": n_ues}, "sim": {"warmup_s": 1.0},
          "env": {"action_type": action, "episode_duration_s": dur, **extra},
          "handover": {"parameter_scope": scope}}
    return HandoverEnv(overrides=ov, mechanism=mech)


@pytest.mark.parametrize("action", ["discrete", "continuous"])
@pytest.mark.parametrize("scope", ["global", "per_cell"])
def test_check_env(action, scope):
    check_env(make(action, scope, dur=3), skip_render_check=True)


def test_registered():
    import hosim.env  # noqa: F401
    env = gym.make("hosim/Handover-v0", overrides={"mobility": {"n_ues": 5}, "env": {"episode_duration_s": 2}})
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_same_seed_same_rollout():
    out = []
    for _ in range(2):
        env = make("continuous")
        env.action_space.seed(5)
        obs, _ = env.reset(seed=11)
        traj = [obs]
        for _ in range(3):
            o, r, *_ = env.step(env.action_space.sample())
            traj += [o, np.array([r])]
        out.append(np.concatenate(traj))
    np.testing.assert_array_equal(out[0], out[1])


def test_discrete_actions_step_and_clip():
    env = make("discrete", mech="a3", dur=10)
    env.reset(seed=0)
    names = [s.name for s in env.specs]
    p0 = env.params_dict()
    env.step(np.ones(env.P, int))                                    # keep
    assert env.params_dict() == p0
    up = np.ones(env.P, int)
    up[names.index("a3_offset_dB")] = 2
    up[names.index("time_to_trigger_ms")] = 2
    env.step(up)
    p1 = env.params_dict()
    assert p1["a3_offset_dB"] == p0["a3_offset_dB"] + 0.5
    ttt = env.specs[names.index("time_to_trigger_ms")].values
    assert p1["time_to_trigger_ms"] == ttt[ttt.index(p0["time_to_trigger_ms"]) + 1]
    down = np.zeros(env.P, int)
    for _ in range(30):
        env._apply(env._decode(down))
    assert env.params_dict() == {s.name: (s.values[0] if s.discrete else s.low) for s in env.specs}
    assert env.sim.mechanism.get_params(0)["a3_offset_dB"] == env.specs[names.index("a3_offset_dB")].low


def test_continuous_maps_onto_range():
    env = make("continuous", mech="cho")
    env.reset(seed=0)
    env.step(np.ones(env.P, np.float32))
    assert env.params_dict() == {s.name: (s.values[-1] if s.discrete else s.high) for s in env.specs}
    env.step(-np.ones(env.P, np.float32))
    assert env.params_dict() == {s.name: (s.values[0] if s.discrete else s.low) for s in env.specs}


def test_per_cell_action_touches_one_cell():
    env = make("discrete", scope="per_cell")
    env.reset(seed=0)
    before = env.sim.mechanism.get_params()
    a = np.ones((env.S, env.P), int)
    a[7, 0] = 2
    env.step(a.ravel())
    after = env.sim.mechanism.get_params()
    name = env.specs[0].name
    changed = np.flatnonzero(after[name] != before[name])
    assert changed.tolist() == [7] and after[name][7] == before[name][7] + 0.5


def test_reset_options_set_params():
    env = make()
    env.reset(seed=0, options={"params": {"a3_offset_dB": 4.0, "time_to_trigger_ms": 640}})
    assert env.sim.mechanism.get_params(3)["a3_offset_dB"] == 4.0
    assert env.params_dict()["time_to_trigger_ms"] == 640


def test_info_outcomes_match_offline_labels():
    """Every attempt started after reset is reported exactly once, with its final label."""
    env = make(mech="ltm", n_ues=20, dur=6)
    env.reset(seed=3)
    n0 = env._n_seen
    reported, events, done = {}, 0, False
    while not done:
        _, _, term, trunc, info = env.step(env.action_space.sample())
        events += len(info["events"])
        for o in info["attempt_outcomes"]:
            assert o["attempt_id"] not in reported
            reported[o["attempt_id"]] = o["label"]
        done = term or trunc
    ev = env.sim.log.to_frame()
    assert events == len(ev) - n0
    c = env.cfg.labeling
    lab = label_attempts(ev, c.t_store_s, c.t_pingpong_s, env.sim.t_s)
    new_ids = set(ev.iloc[n0:].query("event == 'ATTEMPT'").attempt_id)
    final = lab[lab.attempt_id.isin(new_ids) & (lab.label != "UNRESOLVED")]
    assert dict(zip(final.attempt_id, final.label)) == reported
    assert len(reported) > 5

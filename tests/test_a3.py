"""Legacy A3: entering/leaving condition, TTT, cellsTriggeredList, preparation delay, set_params."""

import numpy as np
import pytest

from hosim.config import load_config
from hosim.logger import EventLog
from hosim.procedures import MechanismContext, StepInput
from hosim.procedures.a3 import A3Handover

DT = 0.01


def make(offset=2.0, hys=1.0, ttt=160, prep=50, delivery="always", n_cells=3):
    cfg = load_config(overrides={"handover": {"command_delivery": delivery,
                                              "a3": {"a3_offset_dB": offset, "hysteresis_dB": hys,
                                                     "time_to_trigger_ms": ttt, "preparation_delay_ms": prep}}})
    log = EventLog()
    ctx = MechanismContext(log, 1)
    return A3Handover(cfg, 1, n_cells, ctx), log


def inp(t, l3, t310=False, avg=0.0, sinr=0.0):
    l3 = np.atleast_2d(np.asarray(l3, float))
    return StepInput(t, np.array([True]), np.array([0]), l3, l3, True, np.array([t310]), np.array([avg]),
                     np.array([sinr]))


def run(mech, l3_seq, t0=0.0, **kw):
    """Feed a sequence of L3 rows; return list of (step index, commands)."""
    out = []
    for i, row in enumerate(l3_seq):
        cmds = mech.step(inp(t0 + i * DT, row, **kw))
        if cmds:
            out.append((i, cmds))
    return out


def test_entering_condition_threshold():
    mech, _ = make(offset=2.0, hys=1.0)
    # Mn - Hys > Mp + Off  <=>  Mn > Mp + 3
    enter, leave = mech.a3_conditions(np.array([[-80.0, -76.9, -77.1]]), np.array([0]))
    assert enter.tolist() == [[False, True, False]]
    # leaving: Mn + Hys < Mp + Off  <=>  Mn < Mp + 1
    enter, leave = mech.a3_conditions(np.array([[-80.0, -79.1, -78.9]]), np.array([0]))
    assert leave.tolist() == [[True, True, False]]


def test_trigger_exactly_after_ttt_then_command_after_prep():
    mech, log = make(ttt=160, prep=50)
    seq = [[-80.0, -70.0, -90.0]] * 40
    out = run(mech, seq)
    attempts = [r for r in log.rows if r["event"] == "ATTEMPT"]
    # condition holds from step 0; TTT 160 ms -> MR at step 16 (t = 0.16 s)
    assert len(attempts) == 1 and attempts[0]["t_s"] == pytest.approx(0.16)
    assert attempts[0]["target"] == 1
    # command after 50 ms preparation -> step 21
    assert out[0][0] == 21 and out[0][1][0].target == 1


def test_ttt_zero_fires_immediately():
    mech, log = make(ttt=0, prep=0)
    out = run(mech, [[-80.0, -70.0, -90.0]])
    assert out and out[0][0] == 0


def test_ttt_restarts_when_condition_breaks():
    mech, log = make(ttt=160)
    good, bad = [-80.0, -70.0, -90.0], [-80.0, -78.0, -90.0]   # bad: Mn - Hys = -79 < -78 (Mp + Off)
    seq = [good] * 10 + [bad] + [good] * 30
    run(mech, seq)
    a = [r for r in log.rows if r["event"] == "ATTEMPT"]
    # restart at step 11 -> fires at step 27
    assert a[0]["t_s"] == pytest.approx(0.27)


def test_triggered_cell_does_not_refire_until_leaving():
    mech, log = make(ttt=0, prep=10_000)            # long prep keeps the attempt pending
    run(mech, [[-80.0, -70.0, -90.0]] * 5)
    assert sum(r["event"] == "ATTEMPT" for r in log.rows) == 1


def test_best_triggered_cell_is_target():
    mech, log = make(ttt=40)
    run(mech, [[-80.0, -75.0, -70.0]] * 10)
    a = [r for r in log.rows if r["event"] == "ATTEMPT"][0]
    assert a["target"] == 2 and sorted(a["candidates"]) == [1, 2]


def test_command_blocked_while_t310_running():
    mech, log = make(ttt=0, prep=0, delivery="t310_not_running")
    out = run(mech, [[-80.0, -70.0, -90.0]] * 5, t310=True)
    assert out == [] and mech.active_attempt(0) >= 0
    out = run(mech, [[-80.0, -70.0, -90.0]], t0=0.05, t310=False)
    assert out and out[0][1][0].target == 1


def test_command_delivery_on_source_sinr():
    mech, _ = make(ttt=0, prep=0, delivery="source_sinr_above_qout")
    assert run(mech, [[-80.0, -70.0, -90.0]], avg=-9.0) == []
    assert run(mech, [[-80.0, -70.0, -90.0]], t0=0.01, avg=-7.0)


def test_per_transmission_delivery_waits_for_good_instant():
    mech, log = make(ttt=0, prep=0, delivery="per_transmission")
    row = [-80.0, -70.0, -90.0]
    # first two transmissions (t=0, 0.01) see SINR below the -8 dB threshold, third succeeds
    assert run(mech, [row], t0=0.00, sinr=-12.0) == []
    assert run(mech, [row], t0=0.01, sinr=-9.0) == []
    out = run(mech, [row], t0=0.02, sinr=-7.5)
    assert out and out[0][1][0].target == 1
    cmd = [r for r in log.rows if r["event"] == "HO_COMMAND"][0]
    assert cmd["t_s"] == pytest.approx(0.02)


def test_per_transmission_respects_retx_period():
    cfg_over = {"handover": {"command_delivery": "per_transmission", "command_retx_period_ms": 20,
                             "a3": {"time_to_trigger_ms": 0, "preparation_delay_ms": 0}}}
    cfg = load_config(overrides=cfg_over)
    mech = A3Handover(cfg, 1, 3, MechanismContext(EventLog(), 1))
    row = [-80.0, -70.0, -90.0]
    assert run(mech, [row], t0=0.00, sinr=-20.0) == []          # transmission at 0 ms fails
    assert run(mech, [row], t0=0.01, sinr=5.0) == []            # no transmission at 10 ms
    assert run(mech, [row], t0=0.02, sinr=5.0)                  # retransmission at 20 ms succeeds


def test_set_params_global_and_per_cell():
    mech, _ = make()
    mech.set_params(a3_offset_dB=4.0)
    assert np.all(mech.params["a3_offset_dB"] == 4.0)
    mech.set_params(cells=[1], time_to_trigger_ms=320)
    assert mech.get_params(1)["time_to_trigger_ms"] == 320 and mech.get_params(0)["time_to_trigger_ms"] == 160
    with pytest.raises(ValueError):
        mech.set_params(time_to_trigger_ms=150)       # not a 3GPP TTT value
    with pytest.raises(KeyError):
        mech.set_params(foo=1.0)


def test_cio_shifts_condition():
    mech, _ = make(offset=2.0, hys=1.0)
    mech.set_params(cells=[1], cio_dB=-5.0)          # neighbour 1 penalised by 5 dB
    enter, _ = mech.a3_conditions(np.array([[-80.0, -75.0, -90.0]]), np.array([0]))
    assert not enter[0, 1]

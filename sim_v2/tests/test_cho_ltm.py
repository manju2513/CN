"""CHO and LTM state machines on hand-made measurement sequences (1 UE, 3 cells, serving = 0)."""

import numpy as np
import pytest

from hosim.config import load_config
from hosim.logger import EventLog
from hosim.procedures import MechanismContext, StepInput
from hosim.procedures.cho import ConditionalHandover
from hosim.procedures.ltm import LTMHandover

DT = 0.01


def inp(t, l3, l1=None, sinr=0.0, serving=0):
    l3 = np.atleast_2d(np.asarray(l3, float))
    l1 = l3 if l1 is None else np.atleast_2d(np.asarray(l1, float))
    return StepInput(t, np.array([True]), np.array([serving]), l1, l3, True, np.array([False]),
                     np.array([sinr]), np.array([sinr]))


def make(cls, mech_over, delivery="always", n_cells=3):
    key = "cho" if cls is ConditionalHandover else "ltm"
    cfg = load_config(overrides={"handover": {"command_delivery": delivery, key: mech_over}})
    log = EventLog()
    ctx = MechanismContext(log, 1)
    return cls(cfg, 1, n_cells, ctx), log, ctx


def run(mech, rows, t0=0.0, **kw):
    out = []
    for i, row in enumerate(rows):
        cmds = mech.step(inp(round(t0 + i * DT, 10), row, **kw))
        out += [(i, c) for c in cmds]
    return out


CHO = dict(prep_offset_dB=0.0, prep_hysteresis_dB=1.0, prep_time_to_trigger_ms=80, exec_offset_dB=2.0,
           exec_hysteresis_dB=1.0, exec_time_to_trigger_ms=160, max_candidates=2, preparation_delay_ms=50,
           release_offset_dB=-3.0, release_time_to_trigger_ms=320)


def test_cho_prepare_then_deliver():
    mech, log, _ = make(ConditionalHandover, CHO)
    rows = [[-80.0, -78.0, -95.0]] * 20          # neighbour 2 dB stronger: prep (needs >1) yes, exec (needs >3) no
    assert run(mech, rows) == []
    att = [r for r in log.rows if r["event"] == "ATTEMPT"]
    assert len(att) == 1 and att[0]["t_s"] == pytest.approx(0.08) and att[0]["target"] == 1
    # configuration due at 0.08 + 0.05 = 0.13 s -> prepared from step 13
    assert mech.prepared[0, 1] and not mech.preparing[0, 1]


def test_cho_execution_only_on_prepared_candidate():
    mech, log, _ = make(ConditionalHandover, CHO)
    # cell 2 strong from the start but cell 2 will be prepared, cell 1 never qualifies
    rows = [[-80.0, -95.0, -70.0]] * 40
    out = run(mech, rows)
    # prep fires at 0.08, delivered at 0.13; exec TTT counts only once prepared -> 0.13 + 0.16 = 0.29 s
    assert len(out) == 1 and out[0][0] == 29 and out[0][1].target == 2
    assert not mech.prepared.any()               # candidates released on execution


def test_cho_max_candidates():
    mech, log, _ = make(ConditionalHandover, {**CHO, "max_candidates": 1})
    run(mech, [[-80.0, -77.0, -76.0]] * 20)
    assert (mech.prepared | mech.preparing).sum() == 1
    assert mech.prepared[0, 2]                   # strongest first


def test_cho_release_and_prep_released_event():
    mech, log, ctx = make(ConditionalHandover, CHO)
    run(mech, [[-80.0, -78.0, -95.0]] * 20)
    assert mech.prepared[0, 1]
    # neighbour falls 5 dB below serving: release condition (Mn + 1 < Mp - 3) for 320 ms
    run(mech, [[-80.0, -85.0, -95.0]] * 40, t0=0.20)
    assert not mech.prepared.any()
    assert [r["event"] for r in log.rows].count("ATTEMPT_RELEASED") == 1


def test_cho_reserved_resources():
    mech, log, ctx = make(ConditionalHandover, CHO)
    run(mech, [[-80.0, -78.0, -95.0]] * 100)     # one candidate held from 0.08 s to 1.0 s
    assert mech.reserved_cell_s()[0] == pytest.approx(0.92, abs=0.011)


LTM = dict(candidate_add_offset_dB=0.0, candidate_add_hysteresis_dB=1.0, candidate_add_time_to_trigger_ms=0,
           max_candidates=4, preparation_delay_ms=0, l1_report_period_ms=40, ltm_offset_dB=2.0,
           ltm_time_to_trigger_ms=80, switch_command_delay_ms=5, early_sync=True, interruption_ms_rach_less=10,
           interruption_ms_with_rach=25, keep_candidates_after_switch=True)


def test_ltm_switch_on_reports_after_ttt():
    mech, log, _ = make(LTMHandover, LTM)
    # L3 shows a weak candidate (prepared at once); L1 shows it 5 dB stronger
    out = run(mech, [[-80.0, -78.0, -95.0]] * 30, l1=None)
    assert out == []                              # L1 = L3 here: 2 dB < offset 2 dB -> no switch
    mech2, log2, _ = make(LTMHandover, LTM)
    out = []
    for i in range(30):
        t = round(i * DT, 10)
        out += mech2.step(inp(t, [-80.0, -78.0, -95.0], l1=[-80.0, -75.0, -95.0]))
        if out:
            break
    sw = [r for r in log2.rows if r["event"] == "LTM_SWITCH"]
    # reports at 0, 40, 80 ms hold the condition -> decision at 80 ms; command due 85 ms -> delivered at the 90 ms step
    assert sw and sw[0]["t_s"] == pytest.approx(0.08)
    assert out and out[0].target == 1 and out[0].interruption_ms == 10
    assert t == pytest.approx(0.09)


def test_ltm_keeps_candidates_after_switch():
    mech, log, _ = make(LTMHandover, LTM)
    run(mech, [[-80.0, -78.0, -77.5]] * 5)
    assert mech.prepared[0, 1] and mech.prepared[0, 2]
    mech._kept[0] = mech.prepared[0].copy()
    mech.executing[0] = True
    mech.on_handover_complete(0, source=0, target=1, t_s=0.5)
    assert mech.prepared[0].tolist() == [True, False, True]   # old serving 0 and cell 2 remain candidates
    assert [r["event"] for r in log.rows].count("ATTEMPT") == 2


def test_rach_interruption_without_early_sync():
    mech, _, _ = make(LTMHandover, {**LTM, "early_sync": False})
    assert mech.interruption_ms == 25


def test_per_transmission_due_between_steps():
    mech, _, _ = make(LTMHandover, LTM, delivery="per_transmission")
    due = np.array([0.085])
    # step ending at 0.09 covers (0.08, 0.09] -> the transmission at 0.085 happens in it
    assert mech.command_deliverable(inp(0.09, [[-80.0, -80.0, -80.0]], sinr=0.0), due)[0]
    assert not mech.command_deliverable(inp(0.08, [[-80.0, -80.0, -80.0]], sinr=0.0), due)[0]
    assert not mech.command_deliverable(inp(0.09, [[-80.0, -80.0, -80.0]], sinr=-20.0), due)[0]

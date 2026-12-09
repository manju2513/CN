"""[sim-v2b] Avoidability class of an RLF (labeling.avoidability) on hand-made SINR traces."""

import numpy as np
import pytest

from hosim.config import load_config
from hosim.labeling import AVOIDABILITY_CLASSES, avoidability
from hosim.simulator import Simulator

DT = 0.01
T310, PREP, EXEC = 1.0, 0.05, 0.055
QIN, QOUT = -6.0, -8.0


def trace(n_cells=3, history_s=3.0, fill=-20.0):
    t = np.round(np.arange(-int(round(history_s / DT)), 1) * DT, 6)     # oldest first, last row = RLF
    return t, np.full((len(t), n_cells), fill)


def run(t, S, serving=0):
    return avoidability(S, t, serving, T310, PREP, EXEC, QIN, QOUT)


def test_usable_neighbour_through_the_deadline_is_avoidable_and_avail_is_capped_by_history():
    t, S = trace()
    S[:, 1] = 0.0
    r = run(t, S)
    assert r["avoidability"] == "AVOIDABLE" and r["avoid_cell"] == 1
    assert r["avail_s"] == pytest.approx(2.0, abs=DT)                   # history starts 2 s before T310 start


def test_avail_measures_how_long_before_t310_start_the_target_was_usable():
    t, S = trace()
    S[t >= -1.5, 2] = -5.0                                             # usable from 0.5 s before T310 start
    r = run(t, S)
    assert r["avoidability"] == "AVOIDABLE" and r["avoid_cell"] == 2
    assert r["avail_s"] == pytest.approx(0.5, abs=DT)


def test_target_appearing_after_the_source_is_out_of_sync_is_late_onset():
    t, S = trace()
    S[t >= -0.5, 1] = 0.0
    assert run(t, S)["avoidability"] == "LATE_ONSET"


def test_target_lost_before_execution_ends_is_not_avoidable():
    t, S = trace()
    S[t <= -1.0 + EXEC / 2, 1] = 0.0                                    # usable until mid-execution, then gone
    assert run(t, S)["avoidability"] != "AVOIDABLE"


def test_neighbour_between_qout_and_qin_is_marginal():
    t, S = trace()
    S[:, 1] = -7.0
    assert run(t, S)["avoidability"] == "MARGINAL"


def test_no_neighbour_reaching_qout_is_unavoidable():
    t, S = trace()
    S[:, 1:] = -10.0
    assert run(t, S)["avoidability"] == "UNAVOIDABLE"


def test_the_failing_serving_cell_never_counts():
    t, S = trace()
    S[:, 0] = 0.0                                                       # serving looks great, others do not
    S[:, 1:] = -10.0
    assert run(t, S, serving=0)["avoidability"] == "UNAVOIDABLE"
    assert run(t, S, serving=1)["avoidability"] == "AVOIDABLE"


def test_short_history_is_unknown():
    t, S = trace(history_s=0.5)                                         # does not reach the decision deadline
    S[:, 1] = 0.0
    assert run(t, S)["avoidability"] == "UNKNOWN"


def test_simulator_logs_a_valid_class_on_every_rlf():
    cfg = load_config(overrides={"mobility": {"n_ues": 20}, "handover": {"command_delivery": "bler_curve"}})
    sim = Simulator(cfg, seed=7, mechanism="a3")
    sim.mechanism.set_params(a3_offset_dB=6.0, time_to_trigger_ms=640)  # late handovers -> RLFs
    sim.run(20.0)
    ev, att, rlfs, _ = sim.results()
    assert len(rlfs) > 0
    assert set(rlfs.avoidability) <= set(AVOIDABILITY_CLASSES)
    tl = att[att.label == "TOO_LATE"]
    assert set(tl.rlf_avoidability) <= set(AVOIDABILITY_CLASSES)
    av = rlfs[rlfs.avoidability == "AVOIDABLE"]
    assert (av.avail_s >= PREP - 1e-9).all()

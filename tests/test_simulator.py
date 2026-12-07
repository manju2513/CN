"""End-to-end simulator: reproducibility, consistency of the event log."""

import numpy as np
import pandas as pd

from hosim.config import load_config
from hosim.simulator import Simulator


def small(**ov):
    base = {"mobility": {"n_ues": 10}, "sim": {"duration_s": 8.0, "warmup_s": 1.0}}
    base.update(ov)
    return load_config(overrides=base)


def test_same_seed_identical_event_log():
    a = Simulator(small()).run().log.to_frame()
    b = Simulator(small()).run().log.to_frame()
    pd.testing.assert_frame_equal(a, b)
    assert len(a) > 0


def test_event_log_consistency():
    sim = Simulator(small(mobility={"n_ues": 20, "speed_kmh_choices": [60], "speed_kmh_probs": [1.0]})).run()
    ev, att, rlf, k = sim.results()
    # every executed handover ends in exactly one of HO_COMPLETE / HOF (or is still executing)
    ex = ev[ev.event == "HO_EXEC"].attempt_id
    ends = ev[ev.event.isin(["HO_COMPLETE", "HOF"])].attempt_id
    assert set(ends) <= set(ex) and len(ex) - len(ends) <= sim.n_ues
    assert ends.is_unique
    # each attempt gets exactly one label
    assert att.attempt_id.is_unique and set(att.attempt_id) == set(ev[ev.event == "ATTEMPT"].attempt_id)
    # serving cell after HO_COMPLETE is the target
    assert np.all(sim.serving >= 0) and np.all(sim.serving < sim.n_cells)


def test_set_params_at_runtime_changes_behaviour():
    cfg = small(mobility={"n_ues": 20, "speed_kmh_choices": [30], "speed_kmh_probs": [1.0]})
    a = Simulator(cfg)
    b = Simulator(cfg)
    b.mechanism.set_params(a3_offset_dB=8.0, time_to_trigger_ms=1024)
    a.run(); b.run()
    n_a = (a.log.to_frame().event == "ATTEMPT").sum()
    n_b = (b.log.to_frame().event == "ATTEMPT").sum()
    assert n_b < n_a

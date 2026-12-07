"""History buffer, decision-window recorder, label attachment, incremental labelling."""

import numpy as np
import pandas as pd

from hosim.config import load_config
from hosim.labeling import label_attempts
from hosim.logger import HistoryBuffer, attach_labels
from hosim.simulator import Simulator


def small(**ov):
    base = {"mobility": {"n_ues": 15, "speed_kmh_choices": [60], "speed_kmh_probs": [1.0]},
            "sim": {"duration_s": 8.0, "warmup_s": 1.0}}
    base.update(ov)
    return load_config(overrides=base)


def test_history_buffer_chronological_and_nan_padded():
    h = HistoryBuffer(4, n_ues=2, n_cells=3)
    for k in range(6):                       # wraps around once
        v = np.full((2, 3), float(k))
        h.push(v, v + 100, v + 200)
    w = h.window(1, np.array([2, 0]))
    assert w.shape == (4, 2, 3)
    np.testing.assert_array_equal(w[:, 0, 0], [2, 3, 4, 5])          # oldest first
    np.testing.assert_array_equal(w[:, 1, 1], [102, 103, 104, 105])
    np.testing.assert_array_equal(w[-1, 0], [5, 105, 205])
    h2 = HistoryBuffer(4, 1, 1)
    h2.push(np.ones((1, 1)), np.ones((1, 1)), np.ones((1, 1)))
    assert np.isnan(h2.window(0, np.array([0]))[:3]).all()


def test_window_matches_measurements_at_decision_time():
    sim = Simulator(small())
    rec = sim.recorder
    checked = 0
    for _ in range(600):
        n0 = len(rec.rows)
        sim.step()
        for i in range(n0, len(rec.rows)):
            row, cells, win = rec.rows[i], rec.cells[i], rec.windows[i]
            assert row["t_s"] == sim.t_s
            assert cells[0] == row["serving"] and len(set(cells.tolist())) == len(cells)
            m = sim.scene.meas
            np.testing.assert_allclose(win[-1, :, 0], m.l1_dBm[row["ue"], cells], atol=0.1)
            np.testing.assert_allclose(win[-1, :, 1], m.l3_dBm[row["ue"], cells], atol=0.1)
            np.testing.assert_allclose(win[-1, :, 2], sim.sample.sinr_dB[row["ue"], cells], atol=0.05)
            # neighbours are the strongest by current L3
            l3 = m.l3_dBm[row["ue"]].copy()
            l3[cells[0]] = -np.inf
            assert set(cells[1:].tolist()) == set(np.argsort(-l3)[: len(cells) - 1].tolist())
            checked += 1
    assert checked > 10


def test_one_sample_per_decision_event_with_labels():
    sim = Simulator(small()).run()
    ev, att, rlf, _ = sim.results()
    s = attach_labels(sim.recorder.frame(), att, rlf)
    dec = ev[ev.event.isin(sim.cfg.logging.decision_events)]
    assert len(s) == len(dec)
    W, C = sim.recorder.arrays()
    assert W.shape == (len(s), 200, 5, 3) and W.dtype == np.float16 and C.shape == (len(s), 5)
    a = s[s.event == "ATTEMPT"].merge(att[["attempt_id", "label"]], on="attempt_id", suffixes=("", "_ref"))
    assert len(a) == (s.event == "ATTEMPT").sum() and (a.label == a.label_ref).all()
    r = s[s.event == "RLF"]
    assert (r.label == r.rlf_label).all() and (r.label != "").all()
    assert set(s[s.event != "RLF"].label) <= set(att.label) | {"NONE"}


def test_recording_does_not_change_the_simulation():
    a = Simulator(small()).run().log.to_frame()
    b = Simulator(small(logging={"record_windows": False})).run().log.to_frame()
    pd.testing.assert_frame_equal(a, b)


def test_incremental_labels_are_final():
    """A label other than UNRESOLVED at time t never changes once more events arrive."""
    sim = Simulator(small())
    cfg = sim.cfg.labeling
    known = {}
    for _ in range(8):
        sim.run(1.0)
        lab = label_attempts(sim.log.to_frame(), cfg.t_store_s, cfg.t_pingpong_s, sim.t_s)
        for aid, l in zip(lab.attempt_id, lab.label):
            if aid in known:
                assert known[aid] == l
            elif l != "UNRESOLVED":
                known[aid] = l
        sub = label_attempts(sim.log.to_frame(), cfg.t_store_s, cfg.t_pingpong_s, sim.t_s,
                             attempt_ids=lab.attempt_id[::2])
        pd.testing.assert_frame_equal(sub.reset_index(drop=True), lab.iloc[::2].reset_index(drop=True))
    assert len(known) > 5

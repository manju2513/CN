"""M3 real-data labelling rules (approved mapping): ping-pong, too-early, wrong-cell, too-late, excluded rows."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from controller import simpath  # noqa: E402,F401
from hosim.config import Cfg  # noqa: E402
from phase5 import realdata as rd  # noqa: E402

LC = Cfg({"t_store_s": 1.0, "t_pingpong_s": 1.0, "reconnect_horizon_s": 10.0, "too_late_lookback_s": 2.0})


def kpi(rows):
    cols = ["run", "Timestamp", rd.C_SRV_PCI, rd.C_SRV, rd.C_SRV_SINR] + [c for p in rd.C_NB for c in p]
    return pd.DataFrame([r + [None] * (len(cols) - len(r)) for r in rows], columns=cols)


def test_ping_pong_and_success():
    ho = pd.DataFrame({"run": [0, 0, 0], "t": [10.0, 10.5, 20.0], "src": [1, 2, 2], "dst": [2, 1, 3]})
    s = rd.label_samples(ho, pd.DataFrame(columns=["run", "t", "event"]), kpi([[0, 9.0, 1, -80.0, 5.0]]), LC)
    assert s.label.tolist() == ["PING_PONG", "SUCCESS", "SUCCESS"]


def test_failure_after_handover_uses_reconnect_cell():
    ho = pd.DataFrame({"run": [0, 1, 2], "t": [10.0, 10.0, 10.0], "src": [1, 1, 1], "dst": [2, 2, 2]})
    fail = pd.DataFrame({"run": [0, 1, 2], "t": [10.5, 10.5, 10.5], "event": ["t310-Expiry"] * 3})
    k = kpi([[0, 11.0, 1, -90.0, 0.0], [1, 11.0, 7, -90.0, 0.0], [2, 11.0, 2, -90.0, 0.0]])
    s = rd.label_samples(ho, fail, k, LC)
    assert s.label.tolist() == ["TOO_EARLY", "WRONG_CELL", "FAIL_RECONNECT_TARGET"]


def test_too_late_needs_stronger_neighbour_and_no_recent_handover():
    ho = pd.DataFrame({"run": [9], "t": [0.0], "src": [5], "dst": [6]})
    fail = pd.DataFrame({"run": [0, 1], "t": [30.0, 30.0], "event": ["synchReconfigFailureSCG"] * 2})
    k = kpi([[0, 29.5, 1, -100.0, -5.0, 4, -95.0], [1, 29.5, 1, -100.0, -5.0, 4, -105.0]])
    s = rd.label_samples(ho, fail, k, LC)
    got = dict(zip(s.run, s.label))
    assert got[0] == "TOO_LATE" and got[1] == "FAIL_NO_STRONGER_NEIGHBOUR"
    assert s[s.run == 0].dst.iloc[0] == 4

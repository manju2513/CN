"""Optional periodic snapshots (Phase-2 Task B): no side effects, correct timing and labels."""

import numpy as np
import pandas as pd

from hosim.config import load_config
from hosim.dataset import run_episode
from hosim.logger import periodic_labels

PER = {"logging": {"periodic": {"interval_s": 0.1, "ue_stride": 3, "downsample": 4, "start_s": 2.0}},
       "mobility": {"n_ues": 9}}


def test_periodic_recording_changes_nothing_else():
    base = {"mobility": {"n_ues": 9}}
    a = run_episode(load_config(overrides=base), 0, "ltm", 5, 3.0)
    b = run_episode(load_config(overrides=PER), 0, "ltm", 5, 3.0)
    assert a[0].equals(b[0])
    assert np.array_equal(a[1]["windows"], b[1]["windows"], equal_nan=True)
    p = b[1]["periodic_index"]
    assert set(p.ue) <= {0, 3, 6}
    t = np.sort(p.t_s.unique())
    assert t[0] >= 2.0 - 1e-9 and np.allclose(np.diff(t), 0.1, atol=0.011)
    T = int(round(2.0 / 0.01)) // 4
    assert b[1]["p_windows"].shape == (len(p), T, 5, 3)


def test_periodic_labels_use_strictly_later_failures():
    s = pd.DataFrame({"t_s": [1.0, 2.0, 3.0, 1.0], "ue": [0, 0, 0, 1]})
    ev = pd.DataFrame({"t_s": [2.0, 2.5, 5.0], "ue": [0, 0, 1], "event": ["RLF", "HO_EXEC", "HOF"],
                       "attempt_id": [7, 8, 9]})
    out = periodic_labels(s, ev)
    assert out.next_failure_t_s[0] == 2.0                 # failure after the snapshot
    assert np.isnan(out.next_failure_t_s[1])              # failure at the snapshot instant is not "within H"
    assert np.isnan(out.next_failure_t_s[2])
    assert out.next_failure_t_s[3] == 5.0 and out.next_failure_event[3] == "HOF"
    assert out.next_failure_attempt[0] == 7

"""T310 / N310 / N311 logic on synthetic SINR sequences."""

import numpy as np
import pytest

from hosim.config import load_config
from hosim.rlf import RadioLinkMonitor


def rlm(**rlf):
    cfg = load_config(overrides={"rlf": rlf} if rlf else None)
    return RadioLinkMonitor(cfg, 1), cfg


def feed(m, values_dB):
    """Feed a SINR sequence; return (index of RLF step or None, t310 trace)."""
    trace = []
    for i, v in enumerate(values_dB):
        r = m.update(np.array([v]), np.array([True]))
        trace.append(bool(m.t310_running[0]))
        if r[0]:
            return i, trace
    return None, trace


def test_rlf_exactly_t310_after_first_oos_with_n310_1():
    m, cfg = rlm(n310=1, t310_ms=1000)
    i, trace = feed(m, [-15.0] * 200)
    # step 0: first OOS indication starts T310 (elapsed 0); RLF when 1000 ms have elapsed -> step 100
    assert trace[0] is True
    assert i == 100


def test_n310_consecutive_oos_needed():
    m, _ = rlm(n310=3, t310_ms=1000)
    _, trace = feed(m, [-15.0] * 3)
    assert trace == [False, False, True]


def test_n310_counter_reset_by_non_oos_indication():
    # out-of-sync window is 200 ms: after 2 OOS samples a good sample does not immediately clear
    # the 200 ms average, so use a short window to test the counter reset itself
    m, _ = rlm(n310=3, t310_ms=1000, t_evaluate_out_ms=10, t_evaluate_in_ms=10)
    _, trace = feed(m, [-15.0, -15.0, 0.0, -15.0, -15.0, -15.0])
    assert trace == [False, False, False, False, False, True]


def test_t310_stopped_by_n311_in_sync():
    m, _ = rlm(n310=1, n311=2, t310_ms=1000, t_evaluate_out_ms=10, t_evaluate_in_ms=10)
    i, trace = feed(m, [-15.0, -15.0, 0.0, 0.0] + [0.0] * 200)
    assert i is None
    assert trace[:4] == [True, True, True, False]


def test_in_sync_counter_needs_consecutive():
    m, _ = rlm(n310=1, n311=2, t310_ms=100, t_evaluate_out_ms=10, t_evaluate_in_ms=10)
    # IS, OOS-ish (between Qout and Qin: neither), IS -> not 2 consecutive IS; T310 expires
    seq = [-15.0] + [0.0, -7.0] * 20
    i, _ = feed(m, seq)
    assert i == 10                                  # 100 ms after the start at step 0


def test_window_average_is_linear():
    m, _ = rlm(n310=1, t_evaluate_out_ms=20)
    # mean of 0 dB (1.0) and -20 dB (0.01) = 0.505 -> -2.97 dB > Qout: no OOS
    feed(m, [0.0, -20.0])
    assert not m.t310_running[0]
    assert m.avg_sinr_dB()[0] == pytest.approx(10 * np.log10(0.505))


def test_reset_clears_t310():
    m, _ = rlm(n310=1)
    feed(m, [-15.0] * 5)
    assert m.t310_running[0]
    m.reset(np.array([True]))
    assert not m.t310_running[0] and m.n_valid[0] == 0


def test_inactive_ue_not_monitored():
    m, _ = rlm(n310=1, t310_ms=50)
    for _ in range(100):
        assert not m.update(np.array([-30.0]), np.array([False]))[0]
    assert not m.t310_running[0]

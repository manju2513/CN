"""Phase-2 feature builders and metrics."""

import numpy as np
import pandas as pd

from phase2.data import load_phase2_config
from phase2.features import (DT_S, _slope, context_features, history_features, ho_history_features,
                             snapshot_features, target_position)
from phase2.metrics import cost_matrix, ece, evaluate, mean_ci

CFG = load_phase2_config()
CLASSES = list(CFG.data.classes)


def toy(n=3, T=200, K=5):
    t = np.arange(T) * DT_S
    W = np.zeros((n, T, K, 3), np.float32)
    for c in range(K):
        W[:, :, c, 0] = -90 + c + 2.0 * t            # L1 slope +2 dB/s
        W[:, :, c, 1] = -91 + c - 1.0 * t            # L3 slope -1 dB/s
        W[:, :, c, 2] = 5 - c
    C = np.tile(np.arange(10, 10 + K, dtype=np.int16), (n, 1))
    s = pd.DataFrame({"target": [11, 13, 99], "speed_kmh": [30.0] * n, "heading_rad": [0.0, np.pi / 2, np.pi],
                      "serving": [10] * n, "mechanism": ["a3", "cho", "ltm"],
                      "p_a3_offset_dB": [2.0, np.nan, np.nan], "p_exec_offset_dB": [np.nan, 3.0, np.nan],
                      "t_s": [5.0, 5.0, 5.0], "source": "x", "episode_id": 0, "ue": [0, 1, 2]})
    return W, C, s


def test_target_position_and_snapshot():
    W, C, s = toy()
    assert target_position(C, s.target.to_numpy()).tolist() == [1, 3, -1]
    f = snapshot_features(W, C, s, with_cell_ids=True)
    last_t = 199 * DT_S
    np.testing.assert_allclose(f.S_RSRP, -91 - last_t, atol=1e-4)
    np.testing.assert_allclose(f.T_RSRP[:2], [-90 - last_t, -88 - last_t], atol=1e-4)
    assert np.isnan(f.T_RSRP[2]) and np.isnan(f.T_SINR[2])
    np.testing.assert_allclose(f.dir, [0, 90, 180])
    assert list(f.columns[-2:]) == ["connect_BS", "target_BS"]


def test_slope_is_exact_on_lines():
    t = np.arange(200) * DT_S
    y = np.stack([3.0 * t + 1, -0.5 * t])
    np.testing.assert_allclose(_slope(y), [3.0, -0.5], atol=1e-9)
    np.testing.assert_allclose(_slope(y[:, -50:]), [3.0, -0.5], atol=1e-9)


def test_history_features_values():
    W, C, s = toy()
    h = history_features(W, C, s, CFG)
    np.testing.assert_allclose(h.srv_l1_slope, 2.0, atol=1e-3)
    np.testing.assert_allclose(h.srv_l3_slope_recent, -1.0, atol=1e-3)
    np.testing.assert_allclose(h.tgt_minus_srv_l3_last[:2], [1.0, 3.0], atol=1e-4)
    np.testing.assert_allclose(h.tgt_minus_srv_l3_slope[:2], 0.0, atol=1e-3)
    assert np.isnan(h.tgt_l3_last[2]) and h.tgt_rank.tolist() == [1, 3, -1]
    np.testing.assert_allclose(h.best_margin_l3_last, 4.0, atol=1e-4)


def test_ho_history_uses_only_the_past():
    W, C, s = toy()
    raw = pd.DataFrame({"event": ["HO_EXEC"] * 4 + ["RLF"], "source": "x", "episode_id": 0,
                        "ue": [0, 0, 0, 1, 1], "t_s": [1.0, 4.0, 5.0, 2.0, 4.9]})
    h = ho_history_features(s, raw, CFG)
    # UE 0: HO at 5.0 is the decision instant itself -> ignored; last earlier one at 4.0
    assert h.time_since_ho_s.tolist() == [1.0, 3.0, float(CFG.history_features.time_since_ho_cap_s)]
    assert h.n_ho_last_T.tolist() == [2, 1, 0]


def test_context_alignment():
    W, C, s = toy()
    f = context_features(s)
    assert set(f.columns) >= {"mech_a3", "mech_cho", "mech_ltm", "p_a3_offset_dB"}
    assert f.p_exec_offset_dB.tolist() == [0.0, 3.0, 0.0]
    g = context_features(s.iloc[:1], columns=list(f.columns))
    assert list(g.columns) == list(f.columns) and g.mech_ltm.item() == 0


def test_metrics():
    y = np.array([0, 1, 2, 3, 4, 2])
    p = np.eye(5)[y]
    r = evaluate(y, p, CLASSES, cost_matrix(CFG, CLASSES), 10, merge=[2, 3, 4])
    assert r["macro_f1"] == 1 and r["ece"] == 0 and r["cost_per_sample"] == 0 and r["macro_f1_3class"] == 1
    # predicting SUCCESS for everything: costs follow the matrix rows
    p0 = np.zeros((len(y), 5))
    p0[:, 0] = 1
    r0 = evaluate(y, p0, CLASSES, cost_matrix(CFG, CLASSES), 10)
    assert np.isclose(r0["cost_per_sample"], (0 + 2 + 5 + 4 + 4 + 5) / 6)
    assert np.isclose(ece(np.array([0, 1]), np.array([[0.8, 0.2], [0.8, 0.2]]), 10), 0.3)
    m, h = mean_ci(np.array([1.0, 2.0, 3.0]), 0.95)
    assert m == 2.0 and np.isclose(h, 4.303 * 1 / np.sqrt(3), atol=1e-3)

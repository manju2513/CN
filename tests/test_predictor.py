"""Stand-alone predictor package: same features as training, single/batch API, no training-code imports."""

import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import predictor
from phase2.data import load_phase2_config
from phase2.features import history_features as train_history_features

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "phase2_predictor"


def test_features_identical_to_training_features():
    rng = np.random.default_rng(0)
    N, T = 40, 200
    W = rng.normal(-90, 6, size=(N, T, 5, 3)).astype(np.float32)
    W[3, :50, 2] = np.nan                                   # partially missing neighbour
    C = np.tile(np.arange(10, 15, dtype=np.int16), (N, 1))
    target = rng.choice([10, 11, 12, 13, 14, 99], size=N)    # 99: not among the recorded cells
    s = pd.DataFrame({"target": target})
    cfg = load_phase2_config()
    ref = train_history_features(W, C, s, cfg)
    pos = np.array([list(C[i]).index(t) if t in C[i] else -1 for i, t in enumerate(target)])
    got = predictor.history_features(W, pos, int(round(min(cfg.history_features.slope_windows_s) / 0.01)), 0.01)
    assert set(got) == set(ref.columns)
    for c in ref.columns:
        np.testing.assert_allclose(got[c], ref[c].to_numpy(), rtol=1e-5, atol=1e-5, equal_nan=True, err_msg=c)


def test_package_does_not_import_training_code():
    code = "import sys, predictor; bad = [m for m in ('phase2', 'torch', 'sklearn') if m in sys.modules]; print(bad)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT / "tests")
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


@pytest.mark.skipif(not (MODEL / "predictor.json").exists(), reason="exported model not present")
def test_single_and_batch_prediction():
    p = predictor.load(MODEL)
    rng = np.random.default_rng(1)
    W = rng.normal(-95, 5, size=(3, 250, 5, 3)).astype(np.float32)      # longer windows are cut to the last 2 s
    ctx = [{"mechanism": "ltm", "target_col": 1, "speed_kmh": 60.0, "heading_rad": 0.3, "p_ltm_offset_dB": 3.0,
            "p_ltm_time_to_trigger_ms": 80.0},
           {"mechanism": "a3", "target_col": -1, "speed_kmh": 3.0, "heading_rad": -1.0, "p_a3_offset_dB": 2.0,
            "p_time_to_trigger_ms": 160.0, "time_since_ho_s": 0.8, "n_ho_last_T": 2},
           {"mechanism": "cho", "target_col": 2, "speed_kmh": 120.0, "heading_rad": 2.0}]
    batch = p.predict_proba(W, ctx)
    assert batch.shape == (3, len(p.classes)) and np.allclose(batch.sum(1), 1)
    one = p.predict_proba(W[1], ctx[1])
    assert one.shape == (len(p.classes),) and np.allclose(one, batch[1], atol=1e-6)
    assert np.allclose(p.predict_proba(W, pd.DataFrame(ctx)), batch, atol=1e-6)
    assert p.decide(batch).shape == (3,)
    with pytest.raises(ValueError):
        p.predict_proba(W[:, :100], ctx)                                # too short
    with pytest.raises(ValueError):
        p.predict_proba(W, ctx[:2])                                     # count mismatch
    with pytest.raises(ValueError):
        p.predict_proba(W[0], {**ctx[0], "mechanism": "x2"})

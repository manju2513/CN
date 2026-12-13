"""The controller-side MLP predictor (joint.runtime) reproduces the milestone-1 model's test outputs from raw
decision windows, through the same feature code the XGBoost predictor uses at decision time."""

import numpy as np
import pytest
import torch

from controller.simpath import ROOT
from joint.config import load_phase4_config

N = 400


@pytest.fixture(scope="module")
def setup():
    p4 = load_phase4_config()
    f = ROOT / p4.predictor.controller_model
    if not f.exists():
        pytest.skip("milestone-1 model not trained")
    from phase2.data import load_windows
    from phase2.features import target_position
    from phase2.splits import main_split
    from joint.predictor import load_task_a
    from joint.runtime import MlpTorchPredictor
    s, X, y, classes, p2 = load_task_a(p4)
    d = torch.load(f, map_location="cpu", weights_only=False)
    te = np.flatnonzero(main_split(s, p2, int(d["seed"])).to_numpy() == "test")
    rows = te[np.linspace(0, len(te) - 1, N).astype(int)]
    st = s.iloc[rows]
    W, C = load_windows(st, dtype=np.float32)
    ctx = st[["mechanism", "speed_kmh", "heading_rad"] + [c for c in st.columns if c.startswith("p_")]].copy()
    ctx["target_col"] = target_position(C, st.target.to_numpy())
    ctx["time_since_ho_s"] = X.iloc[rows]["hist__time_since_ho_s"].to_numpy()
    ctx["n_ho_last_T"] = X.iloc[rows]["hist__n_ho_last_T"].to_numpy()
    pred = MlpTorchPredictor.load(p4.predictor.controller_model, p4.predictor.reference,
                                  str(p4.predictor.controller_calibration))
    ref_logits = d["test_logits"][np.searchsorted(te, rows)]
    return pred, W, ctx, ref_logits, d


def test_logits_match_training_outputs(setup):
    pred, W, ctx, ref, _ = setup
    x, _ = pred.prepare(W, ctx.to_dict("records"))
    with torch.no_grad():
        z = pred.logits(x).numpy()
    assert np.abs(z - ref).max() < 1e-3


def test_calibrated_probabilities_and_freezing(setup):
    pred, W, ctx, ref, d = setup
    x, _ = pred.prepare(W[:16], ctx.iloc[:16].to_dict("records"))
    lp = pred(x)
    cal = d["calibration"]["bias_temperature"]
    want = torch.log_softmax(torch.from_numpy(ref[:16]).double() / cal["T"] + torch.tensor(cal["b"]).double(), dim=1)
    assert torch.allclose(lp.double(), want, atol=1e-3)
    assert not lp.requires_grad                         # frozen: no graph
    pred.set_frozen(False)
    try:
        lp = pred(x)
        lp[:, 2].sum().backward()
        assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in pred.model.parameters())
    finally:
        pred.set_frozen(True)

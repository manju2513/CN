"""The milestone-1 MLP predictor as a controller predictor: same interface as controller.predictors.TorchPredictor
(prepare -> tensors, forward -> calibrated log-probabilities, set_frozen, predict_proba_requests), so the Phase 3
state builder (StateBuilder.__call__ and torch_state) uses it unchanged.

Inputs are the shipped XGBoost's 181 features, computed from the raw decision window and context by the Phase 2
`predictor` package (the same code the XGBoost predictor uses at decision time), then the MLP's training scaler.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch
import torch.nn as nn

from controller.predictors import CLASSES, _ctx_dict
from controller.simpath import ROOT
from joint.predictor import FeatureScaler, MLPPredictor


class MlpTorchPredictor(nn.Module):
    kind = "mlp"
    differentiable = True

    def __init__(self, d: dict, reference_path: str | pathlib.Path, calibration: str, freeze_predictor: bool = True):
        super().__init__()
        import predictor
        from controller import fastfeat
        fastfeat.install()
        ref = ROOT / reference_path
        self.features_from = predictor.load(ref.parent if ref.suffix == ".json" else ref)   # feature code only
        assert list(self.features_from.columns) == list(d["columns"]), "feature columns differ from the reference"
        assert list(d["classes"]) == CLASSES
        self.model = MLPPredictor(len(d["columns"]), list(d["hidden"]), len(CLASSES), float(d["dropout"]))
        self.model.load_state_dict(d["state_dict"])
        self.scaler = FeatureScaler.from_dict(d["scaler"])
        cal = d["calibration"][calibration]
        self.register_buffer("cal_T", torch.tensor(float(cal["T"])))
        self.register_buffer("cal_b", torch.tensor(cal["b"] if cal.get("b") is not None else [0.0] * len(CLASSES),
                                                   dtype=torch.float32))
        self.set_frozen(freeze_predictor)

    @classmethod
    def load(cls, path: str | pathlib.Path, reference_path: str | pathlib.Path, calibration: str = "bias_temperature",
             freeze_predictor: bool = True) -> "MlpTorchPredictor":
        return cls(torch.load(ROOT / path, map_location="cpu", weights_only=False), reference_path, calibration,
                   freeze_predictor)

    def set_frozen(self, frozen: bool) -> None:
        self.freeze_predictor = bool(frozen)
        for p in self.model.parameters():
            p.requires_grad_(not frozen)
        self.model.train(False)                                      # dropout off when used by the controller

    def prepare(self, windows: np.ndarray, contexts: list[dict]) -> tuple[torch.Tensor, None]:
        X = self.features_from.features(np.asarray(windows, np.float32), contexts)
        return torch.from_numpy(self.scaler.transform(X)), None

    def logits(self, x: torch.Tensor, _ctx=None) -> torch.Tensor:
        return self.model(x)

    def forward(self, x: torch.Tensor, _ctx=None) -> torch.Tensor:
        """Calibrated log-probabilities (N, 5); differentiable unless frozen."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_predictor):
            return torch.log_softmax(self.model(x) / self.cal_T + self.cal_b, dim=1)

    def predict_proba_requests(self, reqs: list[dict]) -> np.ndarray:
        if not reqs:
            return np.zeros((0, len(CLASSES)))
        x, _ = self.prepare(np.stack([r["window"] for r in reqs]), [_ctx_dict(r) for r in reqs])
        with torch.no_grad():
            return self.forward(x).exp().numpy()

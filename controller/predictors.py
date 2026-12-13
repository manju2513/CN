"""Frozen Phase 2 predictors behind one interface.

Both take raw decision inputs (the Phase 2 window format: (N, T, 1+K, 3) at 10 ms, cell 0 = serving, cells
1..K = strongest neighbours by L3 at the decision instant; features [L1 RSRP, L3 RSRP, SINR]) plus context
dicts, and return calibrated class probabilities in the order SUCCESS, PING_PONG, TOO_LATE, TOO_EARLY,
WRONG_CELL. At a Phase 3 decision point the candidate target is the strongest neighbour (column 1).

XgbPredictor    the shipped Phase 2 model (models/phase2_predictor; numpy + xgboost, no gradients)
TorchPredictor  the Phase 2 weighted-CE GRU as an nn.Module with its training-split normaliser and its
                bias + temperature calibration as buffers. `prepare()` turns raw inputs into tensors (numpy,
                in-process, no files); `forward()` is differentiable. freeze_predictor=True (Phase 3) turns
                off its gradients; Phase 4 sets it False and adds the prediction loss.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn

from controller.simpath import ROOT

CLASSES = ["SUCCESS", "PING_PONG", "TOO_LATE", "TOO_EARLY", "WRONG_CELL"]
TARGET_COL = 1


def _ctx_dict(r: dict) -> dict:
    """Predictor context of one decision request (Phase 2 context names)."""
    d = {"mechanism": r["mechanism"], "target_col": TARGET_COL, "speed_kmh": r["speed_kmh"],
         "heading_rad": r["heading_rad"], "time_since_ho_s": r["time_since_ho_s"], "n_ho_last_T": r["n_ho_window"]}
    d.update({f"p_{k}": float(v) for k, v in r["params"].items()})
    return d


class XgbPredictor:
    kind = "xgb"
    differentiable = False

    def __init__(self, path: str | pathlib.Path):
        import predictor
        from controller import fastfeat
        fastfeat.install()                       # bit-identical, faster feature computation (tests_phase3)
        self.p = predictor.load(ROOT / path)
        assert list(self.p.classes) == CLASSES, self.p.classes

    def predict_proba_requests(self, reqs: list[dict]) -> np.ndarray:
        if not reqs:
            return np.zeros((0, len(CLASSES)))
        W = np.stack([r["window"] for r in reqs]).astype(np.float32)
        return self.p.predict_proba(W, [_ctx_dict(r) for r in reqs])


class TorchPredictor(nn.Module):
    kind = "torch"
    differentiable = True

    def __init__(self, model: nn.Module, spec: dict, freeze_predictor: bool = True):
        super().__init__()
        self.model = model
        n = spec["normalizer"]
        self.register_buffer("seq_mean", torch.tensor(n["seq_mean"], dtype=torch.float32))
        self.register_buffer("seq_std", torch.tensor(n["seq_std"], dtype=torch.float32))
        self.register_buffer("ctx_mean", torch.tensor(n["ctx_mean"], dtype=torch.float32))
        self.register_buffer("ctx_std", torch.tensor(n["ctx_std"], dtype=torch.float32))
        cal = spec["calibration"]
        self.register_buffer("cal_T", torch.tensor(float(cal["T"])))
        self.register_buffer("cal_b", torch.tensor(cal["b"] if cal.get("b") is not None else [0.0] * len(CLASSES),
                                                   dtype=torch.float32))
        self.ctx_cols = list(n["ctx_cols"])
        self.n_steps = int(round(float(spec["window_s"]) / 0.01))
        self.downsample = int(spec["downsample"])
        self.n_cells = int(spec["n_cells"])
        self.set_frozen(freeze_predictor)

    def set_frozen(self, frozen: bool) -> None:
        self.freeze_predictor = bool(frozen)
        for p in self.model.parameters():
            p.requires_grad_(not frozen)
        self.model.train(False)                                 # dropout off for the frozen predictor

    @classmethod
    def load(cls, path: str | pathlib.Path, freeze_predictor: bool = True) -> "TorchPredictor":
        from phase2.seq import build_model
        from hosim.config import Cfg
        d = torch.load(ROOT / path / "model.pt", map_location="cpu", weights_only=False)
        model = build_model(d["arch"], int(d["d_in"]), int(d["d_ctx"]), len(CLASSES), Cfg(d["sequence_cfg"]))
        model.load_state_dict(d["state_dict"])
        return cls(model, d, freeze_predictor)

    # ---------------------------------------------------------------- raw inputs -> tensors (numpy, in-process)
    def prepare(self, windows: np.ndarray, contexts: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        """windows (N, T, 1+K, 3) with the target in column 1 (Phase 3 decision points) -> (seq, ctx) tensors,
        exactly as Phase 2 training: last window_s, cells [serving, target, others], 40 ms average pooling,
        training-split standardisation, NaN -> 0, target-present flag."""
        W = np.asarray(windows, np.float32)[:, -self.n_steps:, : self.n_cells]
        N, T = W.shape[:2]
        k = self.downsample
        Tk = T - T % k
        X = W[:, -Tk:].reshape(N, Tk // k, k, self.n_cells, 3).mean(axis=2)
        x = torch.from_numpy(X)
        x = torch.nan_to_num((x - self.seq_mean) / self.seq_std, nan=0.0).reshape(N, Tk // k, self.n_cells * 3)
        present = torch.tensor([float(c.get("target_col", TARGET_COL) >= 0) for c in contexts]).reshape(N, 1, 1)
        x = torch.cat([x, present.expand(N, x.shape[1], 1)], dim=2)
        C = np.zeros((N, len(self.ctx_cols)), np.float32)
        for i, c in enumerate(contexts):
            for j, name in enumerate(self.ctx_cols):
                if name.startswith("mech_"):
                    C[i, j] = float(c["mechanism"] == name[5:])
                elif name == "heading_sin":
                    C[i, j] = np.sin(c["heading_rad"])
                elif name == "heading_cos":
                    C[i, j] = np.cos(c["heading_rad"])
                else:
                    v = c.get(name, 0.0)
                    C[i, j] = 0.0 if v is None or v != v else float(v)
        cx = (torch.from_numpy(C) - self.ctx_mean) / self.ctx_std
        return x, cx

    def forward(self, x_seq: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        """Calibrated log-probabilities (N, 5); differentiable unless frozen."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_predictor):
            z = self.model(x_seq, x_ctx)
            return torch.log_softmax(z / self.cal_T + self.cal_b, dim=1)

    def logits(self, x_seq: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        return self.model(x_seq, x_ctx)

    def predict_proba_requests(self, reqs: list[dict]) -> np.ndarray:
        if not reqs:
            return np.zeros((0, len(CLASSES)))
        x, c = self.prepare(np.stack([r["window"] for r in reqs]), [_ctx_dict(r) for r in reqs])
        with torch.no_grad():
            return self.forward(x, c).exp().numpy()


def load_predictor(p3) -> XgbPredictor | TorchPredictor:
    kind = str(p3.state.predictor)
    if kind == "xgb":
        return XgbPredictor(p3.predictors.xgb.path)
    if kind == "torch":
        t = p3.predictors.torch
        return TorchPredictor.load(t.path, bool(t.freeze_predictor))
    if kind == "mlp":    # Phase 4: the milestone-1 MLP predictor (code in joint/)
        from joint.runtime import MlpTorchPredictor
        m = p3.predictors.mlp
        return MlpTorchPredictor.load(m.path, m.reference, str(m.calibration), bool(m.freeze_predictor))
    raise ValueError(kind)

"""Milestone 0 gradient-flow check: the trained Phase 3 agent that uses the GRU predictor (m4 pred_torch, seed 0)
with a controller-only TD loss. Inputs are synthetic decision windows (gradient flow, not accuracy, is tested)."""

from __future__ import annotations

import numpy as np
import torch

import controller  # noqa: F401  (binds hosim to sim_v2)
from controller.agents import QNet
from controller.config import load_phase3_config
from controller.predictors import TorchPredictor
from controller.simpath import ROOT
from controller.state import Normalizer

AGENT = "results/phase3/m4/runs/pred_torch/seed0/final.pt"


def controller_loss_gradients(frozen: bool, n: int = 64, seed: int = 0, agent_path: str = AGENT) -> dict:
    """-> {"predictor": {param: grad L2 norm or None}, "qnet": {...}, "loss": float}."""
    p3 = load_phase3_config()
    d = torch.load(ROOT / agent_path, map_location="cpu", weights_only=False)
    cfg = d["agent"]["cfg"]
    q = QNet(cfg["state_dim"], cfg["n_actions"], cfg["hidden"], cfg["dueling"])
    q.load_state_dict(d["agent"]["net"])
    norm = Normalizer.from_dict(d["normalizer"])
    pred = TorchPredictor.load(p3.predictors.torch.path, freeze_predictor=frozen)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    W = rng.normal(-90.0, 6.0, size=(n, pred.n_steps, pred.n_cells, 3)).astype(np.float32)
    ctx = [{"mechanism": "a3", "target_col": 1, "speed_kmh": float(rng.choice([3, 30, 60, 120])),
            "heading_rad": float(rng.uniform(-np.pi, np.pi)), "time_since_ho_s": float(rng.uniform(0, 10)),
            "n_ho_last_T": int(rng.integers(0, 3))} for _ in range(n)]
    x, c = pred.prepare(W, ctx)
    probs = pred(x, c).exp()
    nd, k = norm.to_dict(), probs.shape[1]
    mu = torch.as_tensor(np.asarray(nd["mean"], np.float32)[k:])
    sd = torch.as_tensor(np.asarray(nd["std"], np.float32)[k:])
    other = mu + sd * torch.randn(n, len(mu))        # raw non-predictor features ~ their training distribution
    s = norm.transform_torch(torch.cat([probs.float(), other], dim=1))
    qs = q(s)
    a = qs.argmax(1)
    target = (qs.gather(1, a[:, None]).squeeze(1) + torch.randn(n)).detach()   # stand-in TD target
    loss = torch.nn.functional.huber_loss(qs.gather(1, a[:, None]).squeeze(1), target, delta=cfg["huber_delta"])
    loss.backward()
    norm_of = lambda p: None if p.grad is None else float(p.grad.norm())          # noqa: E731
    out = {"predictor": {k: norm_of(p) for k, p in pred.model.named_parameters()},
           "qnet": {k: norm_of(p) for k, p in q.named_parameters()}, "loss": float(loss)}
    pred.set_frozen(True)
    return out

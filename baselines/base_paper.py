"""Sun et al. (IEEE TWC 2025) DQN on legacy A3, as in their public code (external/HO/HO/main), bugs fixed.

Their design (read, not executed): at every handover-candidate event the DQN picks an absolute HOM from
{0, 0.5, ..., 10} dB; state = [serving id, target id, serving RSRP, target RSRP, serving SINR, target SINR,
distance to target, speed, direction]; an XGBoost classifier's predicted type then feeds a hand rule
(HCP_choose) that can replace the DQN's HOM and sets TTT; reward = -(cumulative PP + TL + TE rates); one
hidden layer of 10 units, RMSProp lr 0.01, memory 500, batch 32, target copy every 300 learn steps,
reward_decay (gamma) 0.6 in the constructor default.

Corrected version used here (same per-UE decision points as our controllers):
  state   serving / best-neighbour L3 RSRP and SINR, speed, heading (sin, cos) [cell ids and distance dropped:
          ids are labels, not magnitudes, and positions are not observable], plus the predictor's cost-optimal
          class as a one-hot (the classifier informs the agent instead of overriding it)
  action  absolute (HOM, TTT) pairs: HOM 0..8 dB in 0.5 dB steps x TTT {40, 80, 160, 320, 640, 1280} ms
          (TTT is learned; HOM range clipped to our a3-offset range)
  fixes   1 replay stores the action index; 2 gradient steps throughout training (updates_per_transition);
          3 per-event reward (delayed credit), not a cumulative rate; 4 gamma from config (0.9), with a
          sensitivity study; 5 states standardised with training statistics, predictor fed its own raw
          inputs; 6 predictor loaded once; 7 no hand-coded overrides; 8 target network evaluated on s'
          (their target net is built on the current-state placeholder)
"""

from __future__ import annotations

import itertools

import numpy as np

from controller.predictors import CLASSES
from controller.state import Normalizer


class AbsoluteActions:
    """Absolute (HOM, TTT) actions; same interface as controller.actions.ActionSpace."""

    def __init__(self, p3, mechanism: str):
        if mechanism != "a3":
            raise ValueError("the base-paper method is defined for legacy A3 only")
        bp = p3.baselines.base_paper
        h = bp.hom_dB
        self.hom = np.arange(float(h.low), float(h.high) + 1e-9, float(h.step))
        self.ttt = [float(v) for v in bp.ttt_ms]
        self.table = list(itertools.product(self.hom, self.ttt))
        self.n = len(self.table)
        self.mechanism = mechanism
        self.params = ["a3_offset_dB", "time_to_trigger_ms"]
        self.dims = []

    def watch_offset_dB(self) -> float:
        return float(self.hom.min())

    def decode(self, index: int, params: dict, max_cand: int = 0) -> dict:
        if not (0 <= int(index) < self.n) or int(index) != index:
            raise ValueError(f"action index {index} outside 0..{self.n - 1}")
        hom, ttt = self.table[int(index)]
        return {"a3_offset_dB": float(hom), "time_to_trigger_ms": float(ttt)}

    def noop_index(self, max_cand=None) -> int:
        return 0


class BasePaperStateBuilder:
    def __init__(self, p3, predictor=None, use_predictor: bool = True):
        self.use_predictor = bool(use_predictor)
        self.predictor = predictor if self.use_predictor else None
        self.norm = Normalizer(float(p3.state.normalizer.std_floor))
        self.names = ["serv_l3", "nb_l3", "serv_sinr", "nb_sinr", "speed_kmh", "heading_sin", "heading_cos"]
        if self.use_predictor:
            from baselines.predictor_rule import _phase2_cost
            self.cost = _phase2_cost()
            self.names += [f"pred_{c}" for c in CLASSES]
        self.dim = len(self.names)

    def raw(self, reqs: list[dict], mode: str = "per_ue_event") -> np.ndarray:
        if mode != "per_ue_event":
            raise ValueError("base-paper state is per UE")
        if not reqs:
            return np.zeros((0, self.dim), np.float32)
        X = np.array([[r["window"][-1, 0, 1], r["window"][-1, 1, 1], r["window"][-1, 0, 2], r["window"][-1, 1, 2],
                       r["speed_kmh"], np.sin(r["heading_rad"]), np.cos(r["heading_rad"])] for r in reqs], np.float32)
        X = np.nan_to_num(X, nan=0.0)
        if self.use_predictor:
            k = (self.predictor.predict_proba_requests(reqs) @ self.cost).argmin(axis=1)
            X = np.concatenate([X, np.eye(len(CLASSES), dtype=np.float32)[k]], axis=1)
        return X

    def __call__(self, reqs, mode="per_ue_event"):
        return self.norm.transform(self.raw(reqs, mode))

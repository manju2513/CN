"""Safety shield: the predictor filters the controller's actions before they reach the network.

Rules (config `shield`), on the calibrated probabilities the controller sees:
  P(TOO_LATE) + P(WRONG_CELL)  > theta_late   -> block actions that make the handover LATER
  P(PING_PONG) + P(TOO_EARLY)  > theta_early  -> block actions that make the handover EARLIER
An action's direction is its EFFECTIVE change after clipping, per "timing" parameter (config
shield.timing_params[mech]; a higher offset / longer TTT = later): later if any timing parameter increases,
earlier if any decreases (a mixed action is both). Other parameters (CHO max candidates) are neutral. The
"no change" action is never blocked; if every action were blocked the policy falls back to it.

Thresholds come from the Phase 2 validation rows of the mechanism: theta_late is the (1 - r) quantile of
P(TL) + P(WC) over rows whose true class is neither TOO_LATE nor WRONG_CELL, i.e. the rule fires on a fraction r
(the target false-block rate) of the rows where delaying would not have caused the failure; theta_early likewise.

ShieldedPolicy: epsilon-greedy over the ALLOWED actions (greedy = best allowed Q; exploration = uniform over the
allowed actions), so the shield also acts while the agent explores (training). It counts interventions: decisions
where the unshielded choice (same random draws) would have been blocked.
"""

from __future__ import annotations

import numpy as np
import torch

from controller.predictors import CLASSES

LATE_CLASSES = ("TOO_LATE", "WRONG_CELL")
EARLY_CLASSES = ("PING_PONG", "TOO_EARLY")
_LATE = [CLASSES.index(c) for c in LATE_CLASSES]
_EARLY = [CLASSES.index(c) for c in EARLY_CLASSES]


def risk_scores(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(P, float)
    return P[:, _LATE].sum(axis=1), P[:, _EARLY].sum(axis=1)


def fit_thresholds(P_val: np.ndarray, y_val: np.ndarray, false_block_rate: float) -> dict:
    """-> {"theta_late", "theta_early", "false_block_rate"} on validation rows (y = class indices)."""
    late, early = risk_scores(P_val)
    y = np.asarray(y_val, int)
    neg_late = ~np.isin(y, _LATE)
    neg_early = ~np.isin(y, _EARLY)
    q = 1.0 - float(false_block_rate)
    return {"theta_late": float(np.quantile(late[neg_late], q)),
            "theta_early": float(np.quantile(early[neg_early], q)),
            "false_block_rate": float(false_block_rate),
            "val_fire_late_pos": float((late[~neg_late] > np.quantile(late[neg_late], q)).mean())
            if (~neg_late).any() else float("nan"),
            "val_fire_early_pos": float((early[~neg_early] > np.quantile(early[neg_early], q)).mean())
            if (~neg_early).any() else float("nan")}


def action_directions(actions, params: dict, max_cand: int, timing_params) -> tuple[np.ndarray, np.ndarray]:
    """-> (later, earlier) boolean arrays over the discrete actions, from the effective (clipped) change."""
    cur = {d.param: d.current(params, max_cand) for d in actions.dims}
    later = np.zeros(actions.n, bool)
    earlier = np.zeros(actions.n, bool)
    tp = set(timing_params)
    for i in range(actions.n):
        new = actions.decode(i, params, max_cand)
        for p in tp:
            if p not in new:
                continue
            if new[p] > cur[p] + 1e-9:
                later[i] = True
            elif new[p] < cur[p] - 1e-9:
                earlier[i] = True
    return later, earlier


def allowed_mask(late_score: float, early_score: float, later: np.ndarray, earlier: np.ndarray, th: dict,
                 noop: int) -> tuple[np.ndarray, bool, bool, bool]:
    """-> (allowed actions, late rule fired, early rule fired, fallback used): if every action is blocked, only
    the no-change action is allowed."""
    fire_late = bool(late_score > th["theta_late"])
    fire_early = bool(early_score > th["theta_early"])
    ok = np.ones(len(later), bool)
    if fire_late:
        ok &= ~later
    if fire_early:
        ok &= ~earlier
    fallback = not ok.any()
    if fallback:
        ok = np.zeros(len(later), bool)
        ok[noop] = True
    return ok, fire_late, fire_early, fallback


class ShieldedPolicy:
    """Epsilon-greedy Q policy with the shield. States are the controller's normalised states; the calibrated
    probabilities are read back from their first len(CLASSES) columns with the normaliser."""
    kind = "discrete"

    def __init__(self, net, eps: float, seed: int, actions, normalizer, th: dict, timing_params):
        self.net, self.eps, self.rng = net, float(eps), np.random.default_rng(seed)
        self.actions, self.th, self.timing = actions, dict(th), list(timing_params)
        self.mu = np.asarray(normalizer.mean[: len(CLASSES)], np.float64)
        self.sd = np.asarray(normalizer.std[: len(CLASSES)], np.float64)
        self.stats = {"decisions": 0, "interventions": 0, "late_fired": 0, "early_fired": 0, "fallback": 0}

    @torch.no_grad()
    def act(self, S, reqs):
        S = np.asarray(S, np.float32)
        if not len(S):
            return []
        Q = self.net(torch.from_numpy(S)).numpy()
        P = S[:, : len(CLASSES)] * self.sd + self.mu
        late, early = risk_scores(P)
        explore = self.rng.random(len(S)) < self.eps
        u = self.rng.random(len(S))                       # one uniform per decision: same draw shielded or not
        out = []
        for k, r in enumerate(reqs):
            mc = r.get("max_candidates", 0)
            lat, ear = action_directions(self.actions, r["params"], mc, self.timing)
            noop = self.actions.noop_index(mc or None)
            ok, fl, fe, fb = allowed_mask(late[k], early[k], lat, ear, self.th, noop)
            n = len(ok)
            raw = int(min(int(u[k] * n), n - 1)) if explore[k] else int(Q[k].argmax())
            if explore[k]:
                idx = np.flatnonzero(ok)
                a = int(idx[min(int(u[k] * len(idx)), len(idx) - 1)])
            else:
                a = int(np.where(ok, Q[k], -np.inf).argmax())
            st = self.stats
            st["decisions"] += 1
            st["interventions"] += int(not ok[raw])
            st["late_fired"] += int(fl)
            st["early_fired"] += int(fe)
            st["fallback"] += int(fb)
            out.append(a)
        return out

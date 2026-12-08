"""Gymnasium environment: tune handover parameters of one mechanism (A3, CHO or LTM).

One env step = `env.decision_interval_s` of simulated time. The agent sets the mechanism's tunable
parameters (config `tuning.<mechanism>`), globally or per serving cell (`handover.parameter_scope`).

Actions
  discrete:   MultiDiscrete([3] * S*P): per (scope entry, parameter) 0 = down, 1 = keep, 2 = up;
              dB parameters move by `env.discrete_steps.offset_dB`, set-valued ones (TTT) by
              `env.discrete_steps.ttt_index` positions in their value list; clipped at the range ends.
  continuous: Box([-1, 1], S*P): absolute value, mapped linearly onto the range (dB snapped to
              `tuning.offset_step_dB`; set-valued parameters to the nearest list entry).
  S = 1 (global) or n_cells (per_cell); P = number of tunable parameters. Order: scope-major.

Observation (Box, float32)
  KPIs of the last interval (`env.observation_kpis`; counts per UE-s, interruption as a fraction of
  time, mean SINR in dB), then the current parameters normalised to [0, 1] (S*P values), then, if
  `env.observation_per_ue_features`, U x `env.per_ue_features`.

info (per-event outcomes since the last step, so the agent never needs cumulative rates)
  events:            new event-log rows (dicts)
  attempt_outcomes:  attempts whose MRO label became known during this interval (final labels)
  rlfs:              RLFs in this interval with their RLF class
  kpis, params, t_s

Reward: -(weighted outcome counts per UE-s) - w_interruption * interruption+outage fraction
+ w_sinr * mean SINR, all from this interval (weights in `env.reward`). Labels resolve up to
max(T_store, T_pp) after the handover, so part of an action's effect lands in later rewards.

The env holds no agent logic and only touches the simulator through its public API, so the same
interface can be served by an ns-3 / ns3-ai backend.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from hosim.config import Cfg, load_config
from hosim.deployment import build_deployment
from hosim.rng import RngStreams
from hosim.labeling import label_attempts, label_rlfs
from hosim.simulator import Simulator
from hosim.tuning import ParamSpec, param_specs, snap

KPI_EVENTS = {"too_late": "TOO_LATE", "too_early": "TOO_EARLY", "wrong_cell": "WRONG_CELL",
              "ping_pong": "PING_PONG"}


class HandoverEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: Cfg | None = None, overrides: dict | None = None, mechanism: str | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else load_config(overrides=overrides or {})
        c = self.cfg
        self.mechanism_name = mechanism or c.handover.mechanism
        self.specs: list[ParamSpec] = param_specs(c, self.mechanism_name)
        self.per_cell = c.handover.parameter_scope == "per_cell"
        if self.per_cell and c.deployment.layout == "ppp":
            raise ValueError("per_cell scope needs a fixed cell count; the PPP layout varies with the seed")
        self.n_cells = build_deployment(c, RngStreams(int(c.sim.seed))).n_cells
        self.n_ues = int(c.mobility.n_ues)
        self.S = self.n_cells if self.per_cell else 1
        self.P = len(self.specs)
        self.dt_s = float(c.sim.time_step_ms) / 1000
        self.n_sub = int(round(float(c.env.decision_interval_s) / self.dt_s))
        self.max_steps = int(round(float(c.env.episode_duration_s) / float(c.env.decision_interval_s)))
        self.offset_step = float(c.tuning.offset_step_dB)
        self.d_step = float(c.env.discrete_steps.offset_dB)
        self.i_step = int(c.env.discrete_steps.ttt_index)
        self.w = {k: float(v) for k, v in c.env.reward.items()}
        self.kpi_names = list(c.env.observation_kpis)
        self.ue_feats = list(c.env.per_ue_features) if bool(c.env.observation_per_ue_features) else []
        self.t_store, self.t_pp = float(c.labeling.t_store_s), float(c.labeling.t_pingpong_s)

        if c.env.action_type == "discrete":
            self.action_space = spaces.MultiDiscrete(np.full(self.S * self.P, 3, dtype=np.int64))
        elif c.env.action_type == "continuous":
            self.action_space = spaces.Box(-1.0, 1.0, (self.S * self.P,), np.float32)
        else:
            raise ValueError(f"env.action_type must be discrete|continuous, got {c.env.action_type}")
        n_obs = len(self.kpi_names) + self.S * self.P + self.n_ues * len(self.ue_feats)
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.sim: Simulator | None = None

    # ------------------------------------------------------------------ parameters
    def _default_values(self) -> np.ndarray:
        mp = self.sim.mechanism.get_params()
        v = np.empty((self.S, self.P))
        for j, s in enumerate(self.specs):
            col = mp[s.name][: self.S] if self.per_cell else mp[s.name][:1]
            v[:, j] = [s.values[s.nearest_index(x)] for x in col] if s.discrete else np.clip(col, s.low, s.high)
        return v

    def _apply(self, values: np.ndarray) -> None:
        self.values = values
        kw = {s.name: (values[:, j] if self.per_cell else float(values[0, j])) for j, s in enumerate(self.specs)}
        self.sim.mechanism.set_params(**kw)

    def _decode(self, action) -> np.ndarray:
        a = np.asarray(action).reshape(self.S, self.P)
        v = self.values.copy()
        for j, s in enumerate(self.specs):
            if isinstance(self.action_space, spaces.MultiDiscrete):
                d = a[:, j].astype(int) - 1
                if s.discrete:
                    idx = np.array([s.nearest_index(x) for x in v[:, j]]) + d * self.i_step
                    v[:, j] = np.asarray(s.values)[np.clip(idx, 0, len(s.values) - 1)]
                else:
                    v[:, j] = np.clip(v[:, j] + d * self.d_step, s.low, s.high)
            else:
                x = (np.clip(a[:, j].astype(float), -1, 1) + 1) / 2
                if s.discrete:
                    v[:, j] = np.asarray(s.values)[np.rint(x * (len(s.values) - 1)).astype(int)]
                else:
                    v[:, j] = np.clip(snap(s.low + x * (s.high - s.low), self.offset_step), s.low, s.high)
        return v

    def _normalised_params(self) -> np.ndarray:
        out = np.empty_like(self.values)
        for j, s in enumerate(self.specs):
            if s.discrete:
                out[:, j] = [s.nearest_index(x) / max(len(s.values) - 1, 1) for x in self.values[:, j]]
            else:
                out[:, j] = (self.values[:, j] - s.low) / max(s.high - s.low, 1e-12)
        return out.ravel()

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        sim_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.sim = Simulator(self.cfg, seed=sim_seed, mechanism=self.mechanism_name)
        self.values = self._default_values()
        if options and "params" in options:            # e.g. {"params": {"a3_offset_dB": 3.0}}
            for name, x in options["params"].items():
                self.values[:, [s.name for s in self.specs].index(name)] = x
        self._apply(self.values)
        self.sim.run(float(self.cfg.sim.warmup_s))      # start after warm-up
        self._n_seen = len(self.sim.log)
        self._pending: set[int] = set()
        self._acc_prev = self._acc_snapshot()
        self.steps = 0
        kpis = {k: 0.0 for k in self.kpi_names}
        return self._obs(kpis), {"t_s": self.sim.t_s, "params": self.params_dict(), "sim_seed": sim_seed}

    def step(self, action):
        assert self.sim is not None, "call reset() first"
        self._apply(self._decode(action))
        for _ in range(self.n_sub):
            self.sim.step()
        self.steps += 1
        t = self.sim.t_s
        log = self.sim.log
        new_rows = log.rows[self._n_seen:]
        self._n_seen = len(log.rows)
        ev = log.to_frame()

        # attempt outcomes that became known in this interval
        for r in new_rows:
            if r["event"] == "ATTEMPT":
                self._pending.add(int(r["attempt_id"]))
        outcomes = []
        if self._pending:
            lab = label_attempts(ev, self.t_store, self.t_pp, t, attempt_ids=self._pending)
            done = lab[lab.label != "UNRESOLVED"]
            outcomes = done.to_dict("records")
            self._pending -= set(int(a) for a in done.attempt_id)
        rlf_rows = [r for r in new_rows if r["event"] == "RLF"]
        rlfs = []
        if rlf_rows:
            rl = label_rlfs(ev, self.t_store)
            rlfs = rl[rl.t_s > t - self.n_sub * self.dt_s + 1e-9].to_dict("records")

        kpis = self._interval_kpis(new_rows, outcomes)
        reward = self._reward(kpis)
        truncated = self.steps >= self.max_steps
        info = {"t_s": t, "events": new_rows, "attempt_outcomes": outcomes, "rlfs": rlfs, "kpis": kpis,
                "params": self.params_dict()}
        return self._obs(kpis), float(reward), False, truncated, info

    # ------------------------------------------------------------------ helpers
    def params_dict(self) -> dict[str, Any]:
        if self.per_cell:
            return {s.name: self.values[:, j].copy() for j, s in enumerate(self.specs)}
        return {s.name: float(self.values[0, j]) for j, s in enumerate(self.specs)}

    def _acc_snapshot(self) -> dict[str, float]:
        a = self.sim.acc
        return {"obs": a.observed_s.sum(), "conn": a.connected_s.sum(), "sinr": a.sinr_dB_sum.sum(),
                "intr": a.interruption_s.sum() + a.outage_s.sum()}

    def _interval_kpis(self, rows: list[dict], outcomes: list[dict]) -> dict[str, float]:
        now = self._acc_snapshot()
        d = {k: now[k] - self._acc_prev[k] for k in now}
        self._acc_prev = now
        ue_s = max(d["obs"], 1e-9)
        n = lambda e: sum(r["event"] == e for r in rows)
        lab = [o["label"] for o in outcomes]
        k = {"ho_rate": n("HO_EXEC") / ue_s, "hof": n("HOF") / ue_s, "rlf": n("RLF") / ue_s,
             "interruption": d["intr"] / ue_s,
             "mean_sinr_dB": d["sinr"] / d["conn"] if d["conn"] > 0 else 0.0}
        for key, label in KPI_EVENTS.items():
            k[key] = lab.count(label) / ue_s
        return {key: float(v) for key, v in k.items()}

    def _reward(self, k: dict[str, float]) -> float:
        w = self.w
        return -(w["w_too_late"] * k["too_late"] + w["w_too_early"] * k["too_early"]
                 + w["w_wrong_cell"] * k["wrong_cell"] + w["w_ping_pong"] * k["ping_pong"]
                 + w["w_hof"] * k["hof"] + w["w_rlf"] * k["rlf"] + w["w_ho"] * k["ho_rate"]
                 + w["w_interruption_per_s"] * k["interruption"]) + w["w_sinr_per_dB"] * k["mean_sinr_dB"]

    def _ue_features(self) -> np.ndarray:
        sim = self.sim
        U = np.arange(self.n_ues)
        l3 = sim.scene.meas.l3_dBm
        serv = l3[U, sim.serving]
        nb = l3.copy()
        nb[U, sim.serving] = -np.inf
        f = {"serving_l3_rsrp_dBm": serv, "best_neighbour_margin_dB": nb.max(axis=1) - serv,
             "serving_sinr_dB": sim.sample.sinr_dB[U, sim.serving], "speed_kmh": sim.scene.mobility.speed_kmh}
        return np.stack([f[name] for name in self.ue_feats], axis=1).ravel()

    def _obs(self, kpis: dict[str, float]) -> np.ndarray:
        parts = [np.array([kpis[k] for k in self.kpi_names]), self._normalised_params()]
        if self.ue_feats:
            parts.append(self._ue_features())
        return np.concatenate(parts).astype(np.float32)


gym.register(id="hosim/Handover-v0", entry_point="hosim.env:HandoverEnv")

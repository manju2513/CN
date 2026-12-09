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
from hosim.simulator import CONNECTED, Simulator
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


# ======================================================================================================
# [phase-3] Event-driven decision wrapper: per-UE event-triggered or per-cell periodic decisions.
# Agent-free like HandoverEnv: it finds decision points, applies the parameters it is given (per-UE
# overrides or per-cell values, via the mechanism's public setters) and reports what happened. Rewards
# and credit assignment live in the controller. The simulator's physics and labels are untouched.
# ======================================================================================================

WATCH_PARAMS = {"a3": ("a3_offset_dB", "hysteresis_dB"), "cho": ("prep_offset_dB", "prep_hysteresis_dB"),
                "ltm": ("ltm_offset_dB", None)}
ACC_KEYS = ("interruption_s", "throughput_bit", "measurement_reports", "preparations", "rrc_reconfigurations",
            "l1_reports", "reserved_cell_s")


class EventDecisionEnv:
    """Run one simulator episode and pause at decision points.

    mode "per_ue_event": a UE needs a decision when its mechanism's entering condition holds with the most
      permissive offset the controller may choose (`watch_offset_dB`; A3: L3 entering condition with the UE's
      hysteresis; CHO: the preparation condition; LTM: the L1 switch condition at L1 report instants), on
      the rising edge and again every `redecide_period_s` while it keeps holding. Only UEs that are connected
      and have no command / switch in flight are asked. Agent = UE id.
    mode "per_cell_periodic": every `period_s` every cell gets a decision. Agent = cell id.

    reset(seed) / step(actions) return (requests, events, done):
      requests  list of dicts, one per agent that must decide now (raw inputs; see _ue_request)
      events    outcome events since the last call, each with the agent it belongs to:
                {"type": "defining", "attempt_id", "ue", "agent", "t_s", "kind": "HO_EXEC" | "RLF"}
                    the event that fixes an attempt's outcome under the parameters then in force
                {"type": "label", "attempt_id", "label"}            final MRO label of an attempt
                {"type": "rlf_no_attempt", "ue", "agent", "t_s", "label": "TOO_LATE_NO_HO" | "RLF_SAME_CELL"}
                (an RLF within T_store of a completed handover into the cell is that handover's outcome and
                is reported through its attempt label, so it is not repeated here)
      actions   {agent: {param: value}}; values must be valid (the controller clips them)
    label_poll_s: how often pending attempts are labelled; <= 0 = only at the end of the episode. Non-UNRESOLVED
    labels are final, so the labels (and the rewards built from them) are the same either way; polling only
    makes them available earlier, at a large cost (labelling is pandas-based).
    Decisions are asked for in [warm-up, warm-up + duration_s); then the simulation runs `tail_s` more
    without decisions so that labels resolve, and done = True. agent_acc() gives cumulative cost counters.
    """

    def __init__(self, cfg: Cfg, mechanism: str, mode: str, watch_offset_dB: float, duration_s: float,
                 tail_s: float, redecide_period_s: float = 0.5, period_s: float = 1.0, label_poll_s: float = 0.1,
                 ho_count_window_s: float = 5.0, time_since_ho_cap_s: float = 10.0,
                 reset_params_on_handover: bool = False):
        if mode not in ("per_ue_event", "per_cell_periodic"):
            raise ValueError(mode)
        if mode == "per_cell_periodic" and cfg.deployment.layout == "ppp":
            raise ValueError("per_cell_periodic needs a fixed cell count")
        self.cfg, self.mech_name, self.mode = cfg, mechanism, mode
        self.watch_offset_dB = float(watch_offset_dB)
        self.duration_s, self.tail_s = float(duration_s), float(tail_s)
        self.redecide_s, self.period_s, self.poll_s = float(redecide_period_s), float(period_s), float(label_poll_s)
        self.ho_win_s, self.tsh_cap_s = float(ho_count_window_s), float(time_since_ho_cap_s)
        self.reset_on_ho = bool(reset_params_on_handover)
        self.t_store, self.t_pp = float(cfg.labeling.t_store_s), float(cfg.labeling.t_pingpong_s)
        self.k = int(cfg.logging.top_k_neighbours)
        self.sim: Simulator | None = None

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int, params: dict | None = None):
        """params: optional global parameter values set before warm-up (e.g. a static baseline);
        max_candidates (CHO / LTM) is applied to every UE."""
        from hosim.logger import HistoryBuffer
        self.sim = sim = Simulator(self.cfg, seed=int(seed), mechanism=self.mech_name)
        self.final_results = None
        if params:
            params = dict(params)
            mc = params.pop("max_candidates", None)
            if params:
                sim.mechanism.set_params(**params)
            if mc is not None:
                for ue in range(sim.n_ues):
                    sim.mechanism.set_ue_max_candidates(ue, int(mc))
        self.dt = sim.dt_s
        U, B = sim.n_ues, sim.n_cells
        self.n_agents = U if self.mode == "per_ue_event" else B
        self.hist = HistoryBuffer(int(round(float(self.cfg.logging.history_window_s) / self.dt)), U, B)
        self._push()
        self._seen = len(sim.log.rows)
        self._pending: set[int] = set()
        self._ho_times: list[list[float]] = [[] for _ in range(U)]
        self._last_complete = np.full((U, 2), np.nan)        # (t, target) of the last HO_COMPLETE
        self._prev_cond = np.zeros(U, bool)
        self._last_dec = np.full(U, -np.inf)
        self._next_period = float(self.cfg.sim.warmup_s)
        self._next_poll = 0.0
        self._acc_prev = self._ue_acc_now()
        self._cell_acc = np.zeros((B, len(ACC_KEYS)))
        self.t_dec_end = float(self.cfg.sim.warmup_s) + self.duration_s
        self.t_end = self.t_dec_end + self.tail_s
        self.done = False
        while sim.t_s < float(self.cfg.sim.warmup_s) - 1e-9:     # warm-up: no decisions; events are dropped
            self._advance()                                      # (HO history is still tracked; labels of
            self._collect_events()                               #  warm-up attempts belong to no decision)
        return self._run_until_decision()

    def step(self, actions: dict[int, dict[str, float]]):
        assert self.sim is not None and not self.done
        mech = self.sim.mechanism
        for agent, params in actions.items():
            if not params:
                continue
            if self.mode == "per_ue_event":
                mech.set_ue_params(int(agent), **params)
            else:
                mech.set_params(cells=int(agent), **{k: v for k, v in params.items() if k != "max_candidates"})
                if "max_candidates" in params:                   # per-cell: applies to the cell's current UEs
                    for ue in np.flatnonzero(self.sim.serving == int(agent)):
                        mech.set_ue_max_candidates(int(ue), int(params["max_candidates"]))
        return self._run_until_decision()

    # ------------------------------------------------------------------ internals
    def _push(self) -> None:
        m = self.sim.scene.meas
        self.hist.push(m.l1_dBm, m.l3_dBm, self.sim.sample.sinr_dB)

    def _advance(self) -> None:
        self.sim.step()
        self._push()
        now = self._ue_acc_now()
        if self.mode == "per_cell_periodic":
            np.add.at(self._cell_acc, self.sim.serving, now - self._acc_prev)
        self._acc_prev = now

    def _ue_acc_now(self) -> np.ndarray:
        sim = self.sim
        a, c = sim.acc, sim.ctx.counters
        z = np.zeros(sim.n_ues)
        cols = [a.interruption_s + a.outage_s, a.throughput_bit, c.get("measurement_reports", z),
                c.get("preparations", z), c.get("rrc_reconfigurations", z), c.get("l1_reports", z),
                sim.mechanism.reserved_cell_s()]
        return np.stack([np.asarray(x, float) for x in cols], axis=1)

    def agent_acc(self) -> np.ndarray:
        """(n_agents, len(ACC_KEYS)) cumulative cost counters of every agent."""
        return self._acc_prev.copy() if self.mode == "per_ue_event" else self._cell_acc.copy()

    def _run_until_decision(self):
        sim = self.sim
        events: list[dict] = []
        while True:
            if sim.t_s >= self.t_end - 1e-9:
                events += self._collect_events(final=True)
                self.done = True
                return [], events, True
            self._advance()
            events += self._collect_events()
            if sim.t_s < self.t_dec_end - 1e-9:
                req = self._requests()
                if req:
                    return req, events, False

    def _collect_events(self, final: bool = False) -> list[dict]:
        sim = self.sim
        rows = sim.log.rows[self._seen:]
        self._seen = len(sim.log.rows)
        out = []
        per_ue = self.mode == "per_ue_event"
        for r in rows:
            ue, ev = int(r["ue"]), r["event"]
            if ev == "ATTEMPT":
                self._pending.add(int(r["attempt_id"]))
            elif ev == "HO_EXEC":
                self._ho_times[ue].append(float(r["t_s"]))
                out.append({"type": "defining", "attempt_id": int(r["attempt_id"]), "ue": ue, "t_s": r["t_s"],
                            "kind": "HO_EXEC", "agent": ue if per_ue else int(r["source"])})
            elif ev == "HO_COMPLETE":
                self._last_complete[ue] = (r["t_s"], r["target"])
                if per_ue and self.reset_on_ho:
                    sim.mechanism.clear_ue_params(ue)
            elif ev == "REEST":
                self._last_complete[ue] = (np.nan, np.nan)
            elif ev == "RLF":
                agent = ue if per_ue else int(r["source"])
                tc, tgt = self._last_complete[ue]
                post_ho = np.isfinite(tc) and int(tgt) == int(r["source"]) and r["t_s"] - tc <= self.t_store + 1e-9
                if int(r["attempt_id"]) >= 0:
                    out.append({"type": "defining", "attempt_id": int(r["attempt_id"]), "ue": ue, "t_s": r["t_s"],
                                "kind": "RLF", "agent": agent})
                elif not post_ho:
                    lab = "TOO_LATE_NO_HO" if int(r["reest_cell"]) != int(r["source"]) else "RLF_SAME_CELL"
                    out.append({"type": "rlf_no_attempt", "ue": ue, "t_s": r["t_s"], "label": lab, "agent": agent})
        if final:
            # one labelling pass at the end: sim.results() labels every attempt with all events (labels are
            # final once assigned, so they equal the polled ones); cached for the caller's KPIs
            self.final_results = sim.results()
        if self._pending and (final or (self.poll_s > 0 and sim.t_s >= self._next_poll - 1e-9)):
            self._next_poll = sim.t_s + self.poll_s
            if final:
                att = self.final_results[1]
                lab = att[att.attempt_id.isin(list(self._pending))]
            else:
                lab = label_attempts(sim.log.to_frame(), self.t_store, self.t_pp, sim.t_s, attempt_ids=self._pending)
            for a in lab.itertuples():
                if a.label != "UNRESOLVED" or final:
                    out.append({"type": "label", "attempt_id": int(a.attempt_id), "label": a.label})
                    self._pending.discard(int(a.attempt_id))
        return out

    def _watch(self) -> np.ndarray:
        """(U,) entering condition with the most permissive offset (per_ue_event mode)."""
        sim, mech = self.sim, self.sim.mechanism
        U = np.arange(sim.n_ues)
        serv = sim.serving
        if self.mech_name == "ltm":
            k = sim.t_s / mech.report_period_s
            if abs(k - round(k)) > 1e-6:                         # L1 reports only at report instants
                return self._prev_cond
            m = sim.scene.meas.l1_dBm
            hys = 0.0
        else:
            m = sim.scene.meas.l3_dBm
            hys = mech.pv(WATCH_PARAMS[self.mech_name][1], serv)[:, None]
        nb = m.copy()
        nb[U, serv] = -np.inf
        return (nb - hys > m[U, serv][:, None] + self.watch_offset_dB).any(axis=1)

    def _eligible(self) -> np.ndarray:
        sim, mech = self.sim, self.sim.mechanism
        ok = sim.state == CONNECTED
        if self.mech_name == "a3":
            ok &= mech.pending_attempt < 0
        elif self.mech_name == "ltm":
            ok &= (mech.switch_target < 0) & ~mech.executing
        else:
            ok &= ~mech.executing
        return ok

    def _requests(self) -> list[dict]:
        sim = self.sim
        t = sim.t_s
        if self.mode == "per_cell_periodic":
            if t < self._next_period - 1e-9:
                return []
            self._next_period = round(t + self.period_s, 9)
            conn = sim.state == CONNECTED
            out = []
            for c in range(sim.n_cells):
                ues = np.flatnonzero(conn & (sim.serving == c))
                out.append({"agent": c, "cell": c, "t_s": t, "mechanism": self.mech_name,
                            "params": sim.mechanism.get_params(c), "n_ues_cell": int(len(ues)),
                            "n_ues": int(sim.n_ues), "ues": [self._ue_request(int(u)) for u in ues]})
            return out
        cond = self._watch() & self._eligible()
        trig = cond & (~self._prev_cond | (t - self._last_dec >= self.redecide_s - 1e-9))
        self._prev_cond = cond
        self._last_dec[trig] = t
        return [self._ue_request(int(u)) for u in np.flatnonzero(trig)]

    def _ue_request(self, ue: int) -> dict:
        """Raw decision inputs of one UE: the Phase 2 window format plus context."""
        sim = self.sim
        serving = int(sim.serving[ue])
        l3 = sim.scene.meas.l3_dBm[ue]
        order = np.argsort(-l3)
        cells = np.concatenate([[serving], order[order != serving][: self.k]]).astype(int)
        hts = self._ho_times[ue]
        t = sim.t_s
        mob = sim.scene.mobility
        return {"agent": ue if self.mode == "per_ue_event" else serving, "ue": ue, "t_s": t,
                "mechanism": self.mech_name, "serving": serving, "cells": cells,
                "window": self.hist.window(ue, cells), "speed_kmh": float(mob.speed_kmh[ue]),
                "heading_rad": float(mob.heading[ue]),
                "time_since_ho_s": float(min(t - hts[-1], self.tsh_cap_s)) if hts else self.tsh_cap_s,
                "n_ho_window": int(sum(t - h <= self.ho_win_s + 1e-9 for h in hts)),
                "params": sim.mechanism.effective_params(ue, serving),
                "max_candidates": (sim.mechanism.max_candidates_of(ue) if hasattr(sim.mechanism, "max_candidates")
                                   else 0),
                "n_ues_cell": int(np.sum((sim.serving == serving) & (sim.state == CONNECTED))),
                "n_ues": int(sim.n_ues)}

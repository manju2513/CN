"""Main time-stepped simulation loop.

Per step (dt = sim.time_step_ms):
 1. radio: move UEs, sample channel, update L1 / L3 measurements
 2. UEs in HO execution: accumulate target SINR; at the end of the interruption decide
    success (serving := target) or HOF (mean target SINR < hof threshold -> re-establishment)
 3. UEs in outage (re-establishment): at the end, serving := re-establishment cell
 4. connected UEs: radio link monitoring on the serving-cell SINR -> RLF -> re-establishment
 5. connected UEs: handover mechanism step -> commands -> start execution
 6. KPI accumulation (after warm-up)

The simulator has no agent logic; `env.py` (milestone 4) wraps it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hosim.config import Cfg
from hosim.logger import DecisionRecorder, EventLog
from hosim.procedures import HandoverMechanism, HoCommand, MechanismContext, StepInput, build_mechanism
from hosim.radio import RadioScene
from hosim.rlf import RadioLinkMonitor

CONNECTED, EXECUTING, OUTAGE = 0, 1, 2


def shannon_throughput_bps(sinr_dB: np.ndarray, bandwidth_hz: float, alpha: float, sinr_min_dB: float,
                           se_max: float) -> np.ndarray:
    """Attenuated, truncated Shannon (TR 36.942 Annex A)."""
    se = np.minimum(alpha * np.log2(1 + 10 ** (np.asarray(sinr_dB) / 10)), se_max)
    return np.where(np.asarray(sinr_dB) < sinr_min_dB, 0.0, se * bandwidth_hz)


@dataclass
class UeAccumulators:
    observed_s: np.ndarray
    connected_s: np.ndarray
    sinr_dB_sum: np.ndarray
    throughput_bit: np.ndarray
    interruption_s: np.ndarray
    outage_s: np.ndarray

    @classmethod
    def zeros(cls, n: int) -> "UeAccumulators":
        return cls(*(np.zeros(n) for _ in range(6)))


class Simulator:
    def __init__(self, cfg: Cfg, seed: int | None = None, mechanism: str | None = None):
        self.cfg = cfg
        self.scene = RadioScene(cfg, seed=seed)
        self.dt_s = self.scene.dt_s
        self.n_ues = self.scene.mobility.n_ues
        self.n_cells = self.scene.deployment.n_cells
        self.warmup_s = float(cfg.sim.warmup_s)
        ho = cfg.handover
        self.hof_threshold_lin = 10 ** (float(ho.hof_sinr_threshold_dB) / 10)
        self.reest_outage_s = float(cfg.rlf.reestablishment.outage_ms) / 1000
        tp = cfg.metrics.throughput
        self._tp = (float(cfg.deployment.bandwidth_MHz) * 1e6, float(tp.alpha), float(tp.sinr_min_dB),
                    float(tp.se_max_bps_per_Hz))

        self.log = EventLog()
        self.ctx = MechanismContext(self.log, self.n_ues)
        self.mechanism: HandoverMechanism = build_mechanism(mechanism or ho.mechanism, cfg, self.n_ues,
                                                            self.n_cells, self.ctx)
        self.rlm = RadioLinkMonitor(cfg, self.n_ues)
        # [sim-v2] named RNG stream for probabilistic command delivery; named streams do not shift others
        self.ctx.delivery_rng = self.scene.rng.get("command_delivery")
        # [sim-v2] coverage tracker (Step 6): best-cell SINR averaged like RLM (linear, t_evaluate_out window),
        # kept for the last T310 + t_evaluate_out so every RLF can be classed avoidable / unavoidable.
        # Read-only: it never feeds back into decisions.
        r = cfg.rlf
        self._cov_w = max(1, round(float(r.t_evaluate_out_ms) / (self.dt_s * 1000)))
        self._cov_buf = np.zeros((self._cov_w, self.n_ues, self.n_cells))
        self._cov_n = 0
        self._best_len = int(round((float(r.t310_ms) + float(r.t_evaluate_out_ms)) / (self.dt_s * 1000))) + 1
        self._best_hist = np.full((self._best_len, self.n_ues), np.nan)
        self._best_cell_hist = np.full((self._best_len, self.n_ues), -1)
        self._cov_step = 0
        # [sim-v2b] per-cell history of the same averaged SINR, kept for lookback + T310, for the avoidability
        # class of every RLF (labeling.avoidability). Read-only, like the tracker above.
        av = cfg.labeling.avoidability
        self._av_usable_dB = float(r[f"sinr_{av.usable_level}_dB"])
        self._av_len = int(round((float(av.lookback_s) + float(r.t310_ms) / 1000) / self.dt_s)) + 1
        self._av_hist = np.full((self._av_len, self.n_ues, self.n_cells), np.nan, np.float32)
        mech_cfg = cfg.handover[mechanism or ho.mechanism]
        self._av_prep_s = float(mech_cfg.preparation_delay_ms) / 1000
        if "interruption_ms" in mech_cfg:
            self._av_exec_s = float(mech_cfg.interruption_ms) / 1000
        else:                                               # LTM
            self._av_exec_s = float(mech_cfg.interruption_ms_rach_less if bool(mech_cfg.early_sync)
                                    else mech_cfg.interruption_ms_with_rach) / 1000

        U = self.n_ues
        self.state = np.full(U, CONNECTED)
        self.state_end = np.zeros(U)
        self.exec_target = np.full(U, -1)
        self.exec_attempt = np.full(U, -1)
        self.exec_sinr_sum = np.zeros(U)
        self.exec_n = np.zeros(U, int)
        self.reest_cell = np.full(U, -1)
        self.acc = UeAccumulators.zeros(U)
        self.t_s = 0.0
        self.recorder = (DecisionRecorder(cfg, U, self.n_cells, self.dt_s)
                         if bool(cfg.logging.record_windows) else None)

        # first radio sample: attach every UE to its strongest cell
        self.sample = self.scene.step()
        self.t_s = self.scene.t_s
        self.serving = self.scene.meas.l3_dBm.argmax(axis=1)
        self._push_history()
        self.ctx.counting = self.t_s >= self.warmup_s

    # ------------------------------------------------------------------
    @property
    def connected(self) -> np.ndarray:
        return self.state == CONNECTED

    def _push_history(self) -> None:
        if self.recorder is not None:
            m = self.scene.meas
            self.recorder.history.push(m.l1_dBm, m.l3_dBm, self.sample.sinr_dB)

    def _start_reestablishment(self, ue: int, t: float) -> int:
        cell = int(self.scene.meas.l1_dBm[ue].argmax())      # cell selection on fresh measurements
        self.state[ue] = OUTAGE
        self.state_end[ue] = t + self.reest_outage_s
        self.reest_cell[ue] = cell
        self.mechanism.reset_ue(ue)
        self.rlm.reset(np.arange(self.n_ues) == ue)
        return cell

    def _execute(self, cmd: HoCommand, t: float) -> None:
        ue = cmd.ue
        self.state[ue] = EXECUTING
        self.state_end[ue] = t + cmd.interruption_ms / 1000
        self.exec_target[ue], self.exec_attempt[ue] = cmd.target, cmd.attempt_id
        self.exec_sinr_sum[ue], self.exec_n[ue] = 0.0, 0
        self.rlm.reset(np.arange(self.n_ues) == ue)            # T310 stopped on reconfigurationWithSync
        self.log.add(t, ue, "HO_EXEC", source=int(self.serving[ue]), target=cmd.target, attempt_id=cmd.attempt_id,
                     mechanism=self.mechanism.name)

    def step(self) -> None:
        s = self.scene.step()
        self.sample = s
        t = self.scene.t_s
        self.t_s = t
        self._push_history()
        self.ctx.counting = t >= self.warmup_s
        U = np.arange(self.n_ues)
        eps = 1e-9

        # 2. handover execution
        ex = np.flatnonzero(self.state == EXECUTING)
        if ex.size:
            self.exec_sinr_sum[ex] += 10 ** (s.sinr_dB[ex, self.exec_target[ex]] / 10)
            self.exec_n[ex] += 1
            for ue in ex[t >= self.state_end[ex] - eps]:
                src, tgt, aid = int(self.serving[ue]), int(self.exec_target[ue]), int(self.exec_attempt[ue])
                if self.exec_sinr_sum[ue] / max(self.exec_n[ue], 1) < self.hof_threshold_lin:
                    cell = self._start_reestablishment(ue, t)
                    self.log.add(t, ue, "HOF", source=src, target=tgt, attempt_id=aid, reest_cell=cell)
                else:
                    self.serving[ue] = tgt
                    self.state[ue] = CONNECTED
                    self.rlm.reset(U == ue)
                    self.log.add(t, ue, "HO_COMPLETE", source=src, target=tgt, attempt_id=aid)
                    self.mechanism.on_handover_complete(ue, src, tgt, t)

        # 3. re-establishment outage
        for ue in np.flatnonzero((self.state == OUTAGE) & (t >= self.state_end - eps)):
            self.serving[ue] = self.reest_cell[ue]
            self.state[ue] = CONNECTED
            self.mechanism.reset_ue(ue)
            self.rlm.reset(U == ue)
            self.log.add(t, ue, "REEST", target=int(self.reest_cell[ue]))

        self._update_coverage(s.sinr_dB)

        # 4. radio link monitoring
        conn = self.connected
        serving_sinr = s.sinr_dB[U, self.serving]
        rlf = self.rlm.update(serving_sinr, conn)
        for ue in np.flatnonzero(rlf):
            src = int(self.serving[ue])
            aid = self.mechanism.on_link_failure(ue)
            cell = self._start_reestablishment(ue, t)
            best_max, best_mean, best_cell = self._coverage_during_failure(ue)
            av = self._avoidability(ue, src)
            self.log.add(t, ue, "RLF", source=src, attempt_id=aid, reest_cell=cell,
                         t310_start_s=t - float(self.cfg.rlf.t310_ms) / 1000,
                         best_sinr_max_dB=best_max, best_sinr_mean_dB=best_mean, best_cell=best_cell,
                         avoidability=av["avoidability"], avail_s=av["avail_s"], avoid_cell=av["avoid_cell"])

        # 5. handover mechanism
        conn = self.connected
        inp = StepInput(t, conn, self.serving.copy(), self.scene.meas.l1_dBm, self.scene.meas.l3_dBm,
                        self.scene.meas.l3_updated, self.rlm.t310_running.copy(), self.rlm.avg_sinr_dB(),
                        serving_sinr)
        for cmd in self.mechanism.step(inp):
            self._execute(cmd, t)
        if self.recorder is not None:
            self.recorder.capture(self)

        # 6. KPIs
        if t >= self.warmup_s:
            a = self.acc
            dt = self.dt_s
            conn = self.connected
            a.observed_s += dt
            a.connected_s[conn] += dt
            a.sinr_dB_sum[conn] += serving_sinr[conn] * dt
            a.throughput_bit[conn] += shannon_throughput_bps(serving_sinr[conn], *self._tp) * dt
            a.interruption_s[self.state == EXECUTING] += dt
            a.outage_s[self.state == OUTAGE] += dt

    # ------------------------------------------------------------------ [sim-v2] coverage tracker
    def _update_coverage(self, sinr_dB: np.ndarray) -> None:
        """Best achievable RLM-style SINR over all cells (as if the UE were served by that cell)."""
        self._cov_buf[self._cov_step % self._cov_w] = 10 ** (sinr_dB / 10)
        self._cov_n = min(self._cov_n + 1, self._cov_w)
        avg = 10 * np.log10(self._cov_buf[: self._cov_n].mean(axis=0) if self._cov_n < self._cov_w
                            else self._cov_buf.mean(axis=0))
        k = self._cov_step % self._best_len
        self._best_hist[k] = avg.max(axis=1)
        self._best_cell_hist[k] = avg.argmax(axis=1)
        self._av_hist[self._cov_step % self._av_len] = avg
        self._cov_step += 1

    def _avoidability(self, ue: int, serving: int) -> dict:
        """[sim-v2b] Avoidability class of an RLF happening now (see labeling.avoidability)."""
        from hosim.labeling import avoidability
        n = min(self._cov_step, self._av_len)
        rows = (self._cov_step - n + np.arange(n)) % self._av_len
        t_rel = (np.arange(n) - (n - 1)) * self.dt_s
        return avoidability(self._av_hist[rows, ue, :], t_rel, serving, float(self.cfg.rlf.t310_ms) / 1000,
                            self._av_prep_s, self._av_exec_s, self._av_usable_dB,
                            float(self.cfg.rlf.sinr_qout_dB))

    def _coverage_during_failure(self, ue: int) -> tuple[float, float, int]:
        """Max / mean of the best-cell SINR over [T310 start - t_evaluate_out, now], and the cell that
        was best most often. An RLF is 'unavoidable' if even this maximum is below Qout."""
        h = self._best_hist[:, ue]
        ok = np.isfinite(h)
        if not ok.any():
            return float("nan"), float("nan"), -1
        cells = self._best_cell_hist[:, ue][ok]
        return float(h[ok].max()), float(10 * np.log10(np.mean(10 ** (h[ok] / 10)))), int(np.bincount(cells).argmax())

    def run(self, duration_s: float | None = None) -> "Simulator":
        n = int(round((duration_s if duration_s is not None else float(self.cfg.sim.duration_s)) / self.dt_s))
        for _ in range(n):
            self.step()
        return self

    # ------------------------------------------------------------------
    def results(self):
        """Labelled attempts, RLF table and KPIs for what has run so far."""
        from hosim.labeling import label_attempts, label_mro_failures, label_rlfs
        from hosim.metrics import compute_kpis
        ev = self.log.to_frame()
        lab = self.cfg.labeling
        attempts = label_attempts(ev, float(lab.t_store_s), float(lab.t_pingpong_s), self.t_s,
                                  qout_dB=float(self.cfg.rlf.sinr_qout_dB))
        rlfs = label_rlfs(ev, float(lab.t_store_s), qout_dB=float(self.cfg.rlf.sinr_qout_dB))
        self._mro_table = label_mro_failures(ev, float(lab.t_store_s))   # [sim-v2]
        kpis = compute_kpis(self, ev, attempts, rlfs)
        return ev, attempts, rlfs, kpis

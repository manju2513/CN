"""Radio link monitoring and radio link failure (TS 38.331 §5.3.10, TS 38.133 §8.1 style).

Per UE, vectorised:
* L1 keeps the serving-cell SINR samples. Every `indication_period_ms` it averages the
  linear SINR over the last `t_evaluate_out_ms` (out-of-sync test) and `t_evaluate_in_ms`
  (in-sync test) and indicates OOS if avg < Qout, IS if avg > Qin (SINR used as a proxy
  for the hypothetical PDCCH BLER of 10 % / 2 %).
* RRC: N310 consecutive OOS while T310 is not running -> start T310. N311 consecutive IS
  while T310 runs -> stop T310. T310 expiry -> RLF.
* `reset(mask)` clears everything for the given UEs; the simulator calls it on handover
  execution (T310 is stopped on reconfigurationWithSync, TS 38.331 §5.3.5.5.2) and after
  re-establishment, i.e. whenever the serving cell changes.
"""

from __future__ import annotations

import numpy as np

from hosim.config import Cfg


class RadioLinkMonitor:
    def __init__(self, cfg: Cfg, n_ues: int):
        r = cfg.rlf
        self.dt_ms = float(cfg.sim.time_step_ms)
        self.qout_lin = 10 ** (float(r.sinr_qout_dB) / 10)
        self.qin_lin = 10 ** (float(r.sinr_qin_dB) / 10)
        self.w_out = max(1, round(r.t_evaluate_out_ms / self.dt_ms))
        self.w_in = max(1, round(r.t_evaluate_in_ms / self.dt_ms))
        self.ind_every = max(1, round(r.indication_period_ms / self.dt_ms))
        self.n310, self.n311 = int(r.n310), int(r.n311)
        self.t310_ms = float(r.t310_ms)
        self.n = n_ues
        self.buf = np.zeros((n_ues, self.w_out))
        self.n_valid = np.zeros(n_ues, int)
        self.oos_count = np.zeros(n_ues, int)
        self.is_count = np.zeros(n_ues, int)
        self.t310_running = np.zeros(n_ues, bool)
        self.t310_elapsed_ms = np.zeros(n_ues)
        self.step_idx = 0
        self.n_t310_starts = np.zeros(n_ues, int)

    def reset(self, mask: np.ndarray) -> None:
        self.buf[mask] = 0.0
        self.n_valid[mask] = 0
        self.oos_count[mask] = 0
        self.is_count[mask] = 0
        self.t310_running[mask] = False
        self.t310_elapsed_ms[mask] = 0.0

    def _window_mean(self, w: int) -> np.ndarray:
        k = np.minimum(self.n_valid, w)
        cols = np.arange(self.w_out)
        mask = cols[None, :] >= (self.w_out - k)[:, None]
        return (self.buf * mask).sum(axis=1) / np.maximum(k, 1)

    def avg_sinr_dB(self) -> np.ndarray:
        """Serving-cell SINR averaged (linear) over the out-of-sync evaluation window."""
        m = self._window_mean(self.w_out)
        return np.where(self.n_valid > 0, 10 * np.log10(np.maximum(m, 1e-30)), np.inf)

    def update(self, sinr_dB: np.ndarray, active: np.ndarray) -> np.ndarray:
        """Feed one serving-cell SINR sample per UE. Only `active` (connected) UEs are
        monitored. Returns a bool mask of UEs declaring RLF in this step."""
        self.step_idx += 1
        lin = 10 ** (np.asarray(sinr_dB, float) / 10)
        a = np.asarray(active, bool)
        self.buf[a, :-1] = self.buf[a, 1:]
        self.buf[a, -1] = lin[a]
        self.n_valid[a] = np.minimum(self.n_valid[a] + 1, self.w_out)

        # T310 time advances first; a timer started in this step has elapsed 0
        run = self.t310_running & a
        self.t310_elapsed_ms[run] += self.dt_ms
        rlf = run & (self.t310_elapsed_ms >= self.t310_ms)

        if self.step_idx % self.ind_every == 0:
            oos = (self._window_mean(self.w_out) < self.qout_lin) & a & (self.n_valid > 0)
            ins = (self._window_mean(self.w_in) > self.qin_lin) & a & (self.n_valid > 0)
            idle = a & ~self.t310_running
            self.oos_count[idle] = np.where(oos[idle], self.oos_count[idle] + 1, 0)
            start = idle & (self.oos_count >= self.n310)
            self.t310_running[start] = True
            self.t310_elapsed_ms[start] = 0.0
            self.is_count[start] = 0
            self.n_t310_starts[start] += 1
            if self.t310_ms <= 0:
                rlf |= start
            running = a & self.t310_running & ~start & ~rlf
            self.is_count[running] = np.where(ins[running], self.is_count[running] + 1, 0)
            stop = running & (self.is_count >= self.n311)
            self.t310_running[stop] = False
            self.t310_elapsed_ms[stop] = 0.0
            self.oos_count[stop] = 0
        return rlf

"""UE measurements: L1 samples, L1 averaging and L3 filtering.

Pipeline per (UE, cell), all in the SS-RSRP domain (dBm per RE):

1. L1 sample      every sim step (10 ms by default), includes fast fading.
2. L1 measurement linear-power average of the last `l1_filter_window_ms` of samples.
                  LTM uses this directly (L1-RSRP reports).
3. L3 filter      TS 38.331 §5.5.3.2:  F_n = (1 - a) F_{n-1} + a M_n,  a = 1 / 2^(k/4),
                  applied in the log (dB) domain, F_0 = M_1. The spec says k assumes an input
                  rate of X ms (one FR1 L1 measurement period, 200 ms). We feed the filter every
                  `input_period_ms` and adapt a_eff = 1 - (1 - a)^(input/reference), which keeps
                  the filter's time constant equal to the spec's. With input == reference
                  a_eff == a exactly. A3 and CHO use this L3 output.
"""

from __future__ import annotations

import numpy as np

from hosim.config import Cfg


def l3_coefficient(k: int) -> float:
    return 1.0 / 2.0 ** (k / 4.0)


def l3_effective_coefficient(k: int, input_period_ms: float, reference_period_ms: float) -> float:
    a = l3_coefficient(k)
    return 1.0 - (1.0 - a) ** (input_period_ms / reference_period_ms)


class L1Filter:
    """Sliding linear-power average over a fixed number of samples."""

    def __init__(self, n_samples: int, shape: tuple[int, ...]):
        self.n = max(1, int(n_samples))
        self.buf = np.zeros((self.n, *shape))
        self.count = 0
        self.idx = 0

    def update(self, sample_dBm: np.ndarray) -> np.ndarray:
        self.buf[self.idx] = 10.0 ** (np.asarray(sample_dBm) / 10.0)
        self.idx = (self.idx + 1) % self.n
        self.count = min(self.count + 1, self.n)
        return 10.0 * np.log10(self.buf[: self.count].mean(axis=0) if self.count < self.n else self.buf.mean(axis=0))


class L3Filter:
    """TS 38.331 §5.5.3.2 layer-3 filter (log domain), vectorised over any array shape."""

    def __init__(self, k: int, input_period_ms: float, reference_period_ms: float):
        self.a = l3_effective_coefficient(k, input_period_ms, reference_period_ms)
        self.F: np.ndarray | None = None

    def update(self, M: np.ndarray) -> np.ndarray:
        M = np.asarray(M, float)
        self.F = M.copy() if self.F is None else (1.0 - self.a) * self.F + self.a * M
        return self.F

    def reset(self, mask: np.ndarray, M: np.ndarray) -> None:
        """Re-initialise selected entries (F_0 = M), e.g. after RRC re-establishment."""
        if self.F is None:
            return
        self.F[mask] = np.asarray(M)[mask]


class Measurements:
    """Holds the latest L1 sample, L1 measurement and L3-filtered RSRP for all (UE, cell)."""

    def __init__(self, cfg: Cfg, n_ues: int, n_cells: int):
        m = cfg.measurement
        self.dt_ms = float(cfg.sim.time_step_ms)
        self.l1 = L1Filter(round(m.l1_filter_window_ms / self.dt_ms), (n_ues, n_cells))
        self.l3 = L3Filter(int(m.l3.filter_coefficient_k), float(m.l3.input_period_ms),
                           float(m.l3.reference_period_ms))
        self.l3_every = max(1, round(m.l3.input_period_ms / self.dt_ms))
        self.step_idx = 0
        self.l1_sample_dBm: np.ndarray | None = None
        self.l1_dBm: np.ndarray | None = None
        self.l3_dBm: np.ndarray | None = None
        self.l3_updated = False   # True on steps where the L3 filter produced a new output

    def update(self, rsrp_sample_dBm: np.ndarray) -> None:
        self.l1_sample_dBm = np.asarray(rsrp_sample_dBm, float)
        self.l1_dBm = self.l1.update(self.l1_sample_dBm)
        self.step_idx += 1
        self.l3_updated = self.step_idx % self.l3_every == 0
        if self.l3_updated:
            self.l3_dBm = self.l3.update(self.l1_dBm)
        elif self.l3_dBm is None:  # before the first L3 input, expose the L1 value
            self.l3_dBm = self.l1_dBm.copy()

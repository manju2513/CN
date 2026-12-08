"""Radio channel per 3GPP TR 38.901 (large scale) plus a simple fast-fading model.

* Pathloss and LOS probability: TR 38.901 Table 7.4.1-1 / 7.4.2-1 (UMi street canyon, UMa).
* LOS state: spatially consistent per BS (correlated uniform field thresholded by Pr_LOS),
  with a soft transition: pathloss and shadowing are blended in dB over a configurable
  distance travelled, so LOS<->NLOS changes are not 20-30 dB steps within 10 ms.
* Shadowing: independent log-normal map PER BS, separately for LOS and NLOS, with
  exponential (Gudmundson) autocorrelation and the TR 38.901 decorrelation distances.
* Fast fading: complex Gaussian AR(1) per (UE, BS, frequency branch) with
  rho = J0(2*pi*f_D*dt); Rician with the TR 38.901 mean K-factor on LOS links.
* Received power is SS-RSRP per resource element (TS 38.215): total cell power
  spread uniformly over 12*N_RB subcarriers.
* SINR for every candidate serving cell: S_b / (sum_{j!=b} load_j * S_j + N_RE).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j0, ndtr

from hosim.config import Cfg
from hosim.constants import SPEED_OF_LIGHT_M_S, SUBCARRIERS_PER_RB
from hosim.deployment import Deployment
from hosim.rng import RngStreams


# =============================================================== TR 38.901 formulas
def breakpoint_distance_m(fc_GHz: float, h_bs: float, h_ut: float, h_e: float = 1.0) -> float:
    """d'_BP = 4 h'_BS h'_UT f_c / c with effective heights h' = h - h_E (TR 38.901 Table 7.4.1-1 note 1)."""
    return 4.0 * (h_bs - h_e) * (h_ut - h_e) * fc_GHz * 1e9 / SPEED_OF_LIGHT_M_S


def _d3d(d2d, h_bs, h_ut):
    return np.sqrt(np.asarray(d2d, float) ** 2 + (h_bs - h_ut) ** 2)


def pathloss_umi_los(d2d, fc_GHz, h_bs, h_ut):
    d2d = np.asarray(d2d, float)
    d3d = _d3d(d2d, h_bs, h_ut)
    dbp = breakpoint_distance_m(fc_GHz, h_bs, h_ut)
    pl1 = 32.4 + 21.0 * np.log10(d3d) + 20.0 * np.log10(fc_GHz)
    pl2 = (32.4 + 40.0 * np.log10(d3d) + 20.0 * np.log10(fc_GHz)
           - 9.5 * np.log10(dbp ** 2 + (h_bs - h_ut) ** 2))
    return np.where(d2d <= dbp, pl1, pl2)


def pathloss_umi_nlos(d2d, fc_GHz, h_bs, h_ut):
    d3d = _d3d(d2d, h_bs, h_ut)
    pl_nlos_prime = 35.3 * np.log10(d3d) + 22.4 + 21.3 * np.log10(fc_GHz) - 0.3 * (h_ut - 1.5)
    return np.maximum(pathloss_umi_los(d2d, fc_GHz, h_bs, h_ut), pl_nlos_prime)


def los_probability_umi(d2d):
    d2d = np.asarray(d2d, float)
    with np.errstate(divide="ignore"):
        p = 18.0 / d2d + np.exp(-d2d / 36.0) * (1.0 - 18.0 / d2d)
    return np.where(d2d <= 18.0, 1.0, p)


def pathloss_uma_los(d2d, fc_GHz, h_bs, h_ut):
    # h_E = 1 m for h_UT < 13 m (TR 38.901 Table 7.4.1-1 note 1); our UEs are at 1.5 m.
    d2d = np.asarray(d2d, float)
    d3d = _d3d(d2d, h_bs, h_ut)
    dbp = breakpoint_distance_m(fc_GHz, h_bs, h_ut)
    pl1 = 28.0 + 22.0 * np.log10(d3d) + 20.0 * np.log10(fc_GHz)
    pl2 = (28.0 + 40.0 * np.log10(d3d) + 20.0 * np.log10(fc_GHz)
           - 9.0 * np.log10(dbp ** 2 + (h_bs - h_ut) ** 2))
    return np.where(d2d <= dbp, pl1, pl2)


def pathloss_uma_nlos(d2d, fc_GHz, h_bs, h_ut):
    d3d = _d3d(d2d, h_bs, h_ut)
    pl_nlos_prime = 13.54 + 39.08 * np.log10(d3d) + 20.0 * np.log10(fc_GHz) - 0.6 * (h_ut - 1.5)
    return np.maximum(pathloss_uma_los(d2d, fc_GHz, h_bs, h_ut), pl_nlos_prime)


def los_probability_uma(d2d, h_ut: float = 1.5):
    d2d = np.asarray(d2d, float)
    c_prime = 0.0 if h_ut <= 13.0 else ((h_ut - 13.0) / 10.0) ** 1.5
    with np.errstate(divide="ignore"):
        p = (18.0 / d2d + np.exp(-d2d / 63.0) * (1.0 - 18.0 / d2d)) * (
            1.0 + c_prime * 1.25 * (d2d / 100.0) ** 3 * np.exp(-d2d / 150.0))
    return np.where(d2d <= 18.0, 1.0, p)


SCENARIOS = {
    "UMi_street_canyon": (pathloss_umi_los, pathloss_umi_nlos, lambda d, h_ut: los_probability_umi(d)),
    "UMa": (pathloss_uma_los, pathloss_uma_nlos, los_probability_uma),
}


# =============================================================== correlated fields
def periodic_gaussian_fields(rng: np.random.Generator, n_fields: int, nx: int, ny: int,
                             dx: float, dy: float, d_corr: float, common_fraction: float = 0.0) -> np.ndarray:
    """Zero-mean unit-variance Gaussian fields on a periodic nx-by-ny grid with
    autocorrelation exp(-r / d_corr) (Gudmundson), via circulant embedding (FFT).

    With common_fraction = rho > 0 every field is sqrt(rho)*common + sqrt(1-rho)*own,
    i.e. inter-field (inter-site) correlation rho. Returns float32 (n_fields, ny, nx).
    """
    ix = np.minimum(np.arange(nx), nx - np.arange(nx)) * dx
    iy = np.minimum(np.arange(ny), ny - np.arange(ny)) * dy
    r = np.hypot(iy[:, None], ix[None, :])
    lam = np.fft.fft2(np.exp(-r / d_corr)).real
    lam = np.clip(lam, 0.0, None)                 # circulant embedding may give tiny negative eigenvalues
    lam *= (nx * ny) / lam.sum()                  # keep unit variance after clipping (c(0) = mean(lam) = 1)
    sq = np.sqrt(lam)

    def one() -> np.ndarray:
        w = rng.standard_normal((ny, nx))
        return np.fft.ifft2(sq * np.fft.fft2(w)).real

    out = np.empty((n_fields, ny, nx), np.float32)
    common = one() if common_fraction > 0 else None
    for b in range(n_fields):
        f = one()
        if common is not None:
            f = np.sqrt(common_fraction) * common + np.sqrt(1.0 - common_fraction) * f
        out[b] = f
    return out


class GridFields:
    """Bilinear interpolation of a stack of fields defined on a regular grid."""

    def __init__(self, fields: np.ndarray, dx: float, dy: float, periodic: bool):
        self.fields, self.dx, self.dy, self.periodic = fields, dx, dy, periodic
        self.ny, self.nx = fields.shape[1:]

    def sample(self, xy: np.ndarray) -> np.ndarray:
        """Values at positions xy (U, 2) for every field -> (U, n_fields)."""
        fx, fy = xy[:, 0] / self.dx, xy[:, 1] / self.dy
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = (fx - x0)[:, None], (fy - y0)[:, None]
        if self.periodic:
            x0, y0 = x0 % self.nx, y0 % self.ny
            x1, y1 = (x0 + 1) % self.nx, (y0 + 1) % self.ny
        else:
            x0, y0 = np.clip(x0, 0, self.nx - 1), np.clip(y0, 0, self.ny - 1)
            x1, y1 = np.clip(x0 + 1, 0, self.nx - 1), np.clip(y0 + 1, 0, self.ny - 1)
        f = self.fields
        v00, v10 = f[:, y0, x0].T, f[:, y0, x1].T
        v01, v11 = f[:, y1, x0].T, f[:, y1, x1].T
        return (v00 * (1 - tx) * (1 - ty) + v10 * tx * (1 - ty) + v01 * (1 - tx) * ty + v11 * tx * ty)


def build_field_stack(rng: np.random.Generator, dep: Deployment, n_fields: int, resolution_m: float,
                      d_corr: float, common_fraction: float = 0.0) -> GridFields:
    """Fields covering the deployment area. On a torus the grid is exactly periodic with the
    area; otherwise it is padded by 5 decorrelation distances so the FFT seam lies outside."""
    pad = 0.0 if dep.wraparound else 5.0 * d_corr
    w, h = dep.width_m + pad, dep.height_m + pad
    nx, ny = max(4, int(np.ceil(w / resolution_m))), max(4, int(np.ceil(h / resolution_m)))
    dx, dy = w / nx, h / ny
    fields = periodic_gaussian_fields(rng, n_fields, nx, ny, dx, dy, d_corr, common_fraction)
    return GridFields(fields, dx, dy, periodic=dep.wraparound)


# =============================================================== fast fading
class FastFading:
    """Per (UE, BS, branch) complex Gaussian AR(1): h[n] = rho h[n-1] + sqrt(1-rho^2) w[n],
    rho = max(J0(2 pi f_D dt), 0). The AR(1) matches the Jakes autocorrelation at lag dt only.
    LOS links add a fixed-phase specular component with Rician factor K. The returned power
    gain is averaged over `n_branches` independent frequency branches (wideband RSRP)."""

    def __init__(self, rng: np.random.Generator, n_ues: int, n_cells: int, n_branches: int,
                 fc_GHz: float, k_factor_dB: float):
        self.rng = rng
        self.shape = (n_ues, n_cells, n_branches)
        self.h = self._cn(self.shape)
        self.wavelength_m = SPEED_OF_LIGHT_M_S / (fc_GHz * 1e9)
        k = 10 ** (k_factor_dB / 10)
        self.los_amp = np.sqrt(k / (k + 1))
        self.scatter_amp = np.sqrt(1 / (k + 1))

    def _cn(self, shape) -> np.ndarray:
        return (self.rng.standard_normal(shape) + 1j * self.rng.standard_normal(shape)) / np.sqrt(2)

    def rho(self, speed_mps: np.ndarray, dt_s: float) -> np.ndarray:
        fd = np.asarray(speed_mps) / self.wavelength_m
        return np.maximum(j0(2 * np.pi * fd * dt_s), 0.0)

    def step(self, speed_mps: np.ndarray, dt_s: float, los: np.ndarray) -> np.ndarray:
        r = self.rho(speed_mps, dt_s)[:, None, None]
        self.h = r * self.h + np.sqrt(1 - r ** 2) * self._cn(self.shape)
        g_nlos = np.abs(self.h) ** 2
        g_los = np.abs(self.los_amp + self.scatter_amp * self.h) ** 2
        g = np.where(los[:, :, None], g_los, g_nlos)
        return g.mean(axis=2)


# =============================================================== channel
@dataclass
class ChannelSample:
    rsrp_dBm: np.ndarray      # (U, B) SS-RSRP per RE, including fast fading
    sinr_dB: np.ndarray       # (U, B) SINR if cell b were the serving cell
    los: np.ndarray           # (U, B) bool
    pathloss_dB: np.ndarray   # (U, B)
    shadowing_dB: np.ndarray  # (U, B)
    fading_dB: np.ndarray     # (U, B)
    distance_2d_m: np.ndarray  # (U, B)


def dbm_to_mw(x):
    return 10.0 ** (np.asarray(x) / 10.0)


def mw_to_dbm(x):
    return 10.0 * np.log10(np.asarray(x))


class Channel:
    def __init__(self, cfg: Cfg, dep: Deployment, n_ues: int, rng: RngStreams):
        d, ch = cfg.deployment, cfg.channel
        self.dep = dep
        self.scenario = ch.scenario
        self.fc_GHz = float(d.carrier_frequency_GHz)
        self.h_bs, self.h_ut = float(d.bs_height_m), float(d.ue_height_m)
        self.min_d2d = float(ch.min_distance_2d_m)
        self._pl_los, self._pl_nlos, self._p_los = SCENARIOS[self.scenario]

        n_sc = SUBCARRIERS_PER_RB * int(d.n_rb)
        self.p_re_dBm = float(d.tx_power_dBm) - 10 * np.log10(n_sc)
        self.antenna_gain_dB = float(d.bs_antenna_gain_dBi) + float(d.ue_antenna_gain_dBi)
        scs_hz = float(d.subcarrier_spacing_kHz) * 1e3
        self.noise_re_dBm = float(d.thermal_noise_dBm_per_Hz) + 10 * np.log10(scs_hz) + float(d.ue_noise_figure_dB)
        self.noise_re_mw = dbm_to_mw(self.noise_re_dBm)
        load = np.asarray(d.cell_load, float)
        self.load = np.broadcast_to(load, (dep.n_cells,)).copy()

        B = dep.n_cells
        self.los_mode = ch.los.mode
        self.los_transition_m = float(ch.los.transition_distance_m)
        self.los_weight: np.ndarray | None = None   # (U, B) soft LOS state in [0, 1]
        self.los_field = None
        if self.los_mode == "spatially_consistent":
            self.los_field = build_field_stack(rng.get("los"), dep, B, float(ch.los.map_resolution_m),
                                               float(ch.los.correlation_distance_m))

        sh = ch.shadowing
        self.shadowing_enabled = bool(sh.enabled)
        self.sf_std = {k: float(v) for k, v in sh.std_dB[self.scenario].items()}
        if self.shadowing_enabled:
            g = rng.get("shadowing")
            # per_bs_independent: false -> ONE map with ONE sigma (NLOS) added to every BS link regardless
            # of LOS state. Reproduces the reference-code bug: the term is identical for all cells and
            # cancels out of the A3 comparison. Kept only for the A/B check.
            self.common_shadowing = not bool(sh.per_bs_independent)
            rho = float(sh.inter_site_correlation)
            dc = sh.decorrelation_distance_m[self.scenario]
            res = float(sh.map_resolution_m)
            if self.common_shadowing:
                self.sf_common = build_field_stack(g, dep, 1, res, float(dc.NLOS))
            else:
                self.sf_los = build_field_stack(g, dep, B, res, float(dc.LOS), rho)
                self.sf_nlos = build_field_stack(g, dep, B, res, float(dc.NLOS), rho)

        ff = ch.fast_fading
        self.fading_enabled = bool(ff.enabled)
        self.fading = FastFading(rng.get("fast_fading"), n_ues, B, int(ff.n_freq_branches), self.fc_GHz,
                                 float(ff.rician_k_dB_los[self.scenario]))

    # ------------------------------------------------------------------
    def los_state(self, ue_xy: np.ndarray, d2d: np.ndarray) -> np.ndarray:
        if self.los_mode == "all_los":
            return np.ones(d2d.shape, bool)
        if self.los_mode == "all_nlos":
            return np.zeros(d2d.shape, bool)
        u = ndtr(self.los_field.sample(ue_xy))          # Gaussian field -> uniform(0,1)
        return u < self._p_los(d2d, self.h_ut)

    def update_los_weight(self, los: np.ndarray, speed_mps: np.ndarray, dt_s: float) -> np.ndarray:
        """Soft LOS state: moves towards the hard state at a rate of (distance travelled /
        transition distance) per step, so a LOS<->NLOS change is spread over that distance."""
        target = los.astype(float)
        if self.los_weight is None or self.los_transition_m <= 0:
            self.los_weight = target
        else:
            step = np.minimum(1.0, np.asarray(speed_mps) * dt_s / self.los_transition_m)[:, None]
            diff = target - self.los_weight
            self.los_weight = self.los_weight + np.clip(diff, -step, step)
        return self.los_weight

    def pathloss_dB(self, d2d: np.ndarray, w_los: np.ndarray) -> np.ndarray:
        """Pathloss blended in dB by the soft LOS weight (w=1 LOS, w=0 NLOS)."""
        dc = np.maximum(d2d, self.min_d2d)
        w = np.asarray(w_los, float)
        return (w * self._pl_los(dc, self.fc_GHz, self.h_bs, self.h_ut)
                + (1 - w) * self._pl_nlos(dc, self.fc_GHz, self.h_bs, self.h_ut))

    def shadowing_dB(self, ue_xy: np.ndarray, w_los: np.ndarray) -> np.ndarray:
        w = np.asarray(w_los, float)
        if not self.shadowing_enabled:
            return np.zeros(w.shape)
        if self.common_shadowing:
            return np.broadcast_to(self.sf_std["NLOS"] * self.sf_common.sample(ue_xy), w.shape).copy()
        return (w * self.sf_std["LOS"] * self.sf_los.sample(ue_xy)
                + (1 - w) * self.sf_std["NLOS"] * self.sf_nlos.sample(ue_xy))

    def sinr_dB(self, rsrp_dBm: np.ndarray) -> np.ndarray:
        s = dbm_to_mw(rsrp_dBm)
        interf = (s * self.load[None, :]).sum(axis=1, keepdims=True) - s * self.load[None, :]
        return mw_to_dbm(s / (interf + self.noise_re_mw))

    def step(self, ue_xy: np.ndarray, speed_mps: np.ndarray, dt_s: float) -> ChannelSample:
        d2d = self.dep.distance_2d(ue_xy)
        w = self.update_los_weight(self.los_state(ue_xy, d2d), speed_mps, dt_s)
        los = w >= 0.5
        pl = self.pathloss_dB(d2d, w)
        sf = self.shadowing_dB(ue_xy, w)
        if self.fading_enabled:
            fad = mw_to_dbm(self.fading.step(speed_mps, dt_s, los))
        else:
            fad = np.zeros_like(pl)
        rsrp = self.p_re_dBm + self.antenna_gain_dB - pl - sf + fad
        return ChannelSample(rsrp, self.sinr_dB(rsrp), los, pl, sf, fad, d2d)

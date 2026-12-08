"""Milestone 1 figures and timing.

  results/m1/rsrp_trace.png      one UE: trajectory, L1/L3 RSRP vs time, SINR of the strongest cell
  results/m1/channel_checks.png  shadowing map, shadowing autocorrelation, fading autocorrelation, LOS probability
  results/m1/benchmark.txt       wall time of a 60 s, 50-UE radio-only run (no handover logic yet)

Usage:  python scripts/plot_m1_radio.py [--speed 60] [--duration 30] [--seed 7]
"""

from __future__ import annotations

import argparse
import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j0

from hosim.channel import FastFading, los_probability_umi
from hosim.config import load_config
from hosim.radio import RadioScene

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "m1"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # categorical slots 1-4, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titlecolor": INK,
    "legend.frameon": False, "figure.dpi": 130,
})


def single_ue_trace(speed_kmh: float, duration_s: float, seed: int):
    cfg = load_config(overrides={
        "sim": {"seed": seed, "duration_s": duration_s},
        "mobility": {"n_ues": 1, "model_mix": {"straight_line": 1.0, "random_waypoint": 0.0, "manhattan": 0.0},
                     "speed_kmh_choices": [speed_kmh], "speed_kmh_probs": [1.0]},
    })
    sc = RadioScene(cfg)
    T = sc.n_steps
    B = sc.deployment.n_cells
    pos = np.empty((T, 2))
    l1s, l1, l3, sinr = (np.empty((T, B)) for _ in range(4))
    for t in range(T):
        s = sc.step()
        pos[t] = sc.mobility.pos[0]
        l1s[t], l1[t], l3[t], sinr[t] = sc.meas.l1_sample_dBm[0], sc.meas.l1_dBm[0], sc.meas.l3_dBm[0], s.sinr_dB[0]
    t_s = np.arange(1, T + 1) * sc.dt_s
    return cfg, sc, t_s, pos, l1s, l1, l3, sinr


def fig_trace(args) -> None:
    cfg, sc, t, pos, l1s, l1, l3, sinr = single_ue_trace(args.speed, args.duration, args.seed)
    best = l3.argmax(axis=1)
    counts = np.bincount(best, minlength=l3.shape[1])
    top = [int(b) for b in np.argsort(-counts)[:4] if counts[b] > 0]
    cells = [b for b in dict.fromkeys(best.tolist()) if b in top]   # 4 longest-strongest cells, in order of appearance
    dep = sc.deployment

    fig = plt.figure(figsize=(11, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], height_ratios=[1.6, 1])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_s = fig.add_subplot(gs[1, 1], sharex=ax_r)

    ax_map.scatter(*dep.cell_xy.T, marker="^", s=28, color=INK2, zorder=3)
    for b, (x, y) in enumerate(dep.cell_xy):
        ax_map.annotate(str(b), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7, color=INK2)
    for i, b in enumerate(cells):
        ax_map.scatter(*dep.cell_xy[b], marker="^", s=70, color=SERIES[i], zorder=4, edgecolor="white", linewidth=1.5)
    jumps = np.flatnonzero(np.linalg.norm(np.diff(pos, axis=0), axis=1) > 10) + 1   # torus wrap -> break line
    for seg in np.split(np.arange(len(pos)), jumps):
        ax_map.plot(*pos[seg].T, color=INK, lw=1.5)
    ax_map.plot(*pos[0], "o", color=INK, ms=6)
    ax_map.annotate("start", pos[0], xytext=(5, -10), textcoords="offset points", fontsize=8, color=INK)
    ax_map.set_aspect("equal")
    ax_map.set_xlim(0, dep.width_m)
    ax_map.set_ylim(0, dep.height_m)
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("y (m)")
    ax_map.set_title(f"Hex torus, ISD {cfg.deployment.inter_site_distance_m:.0f} m; UE at {args.speed:.0f} km/h", loc="left")

    for i, b in enumerate(cells):
        ax_r.plot(t, l1s[:, b], color=SERIES[i], lw=0.6, alpha=0.35)
        ax_r.plot(t, l3[:, b], color=SERIES[i], lw=2.0, label=f"cell {b}")
        k = int(np.argmax(l3[:, b]))
        ax_r.annotate(f"cell {b}", (t[k], l3[k, b]), xytext=(0, 6), textcoords="offset points",
                      fontsize=8, color=INK, ha="center")
    ax_r.set_ylabel("SS-RSRP (dBm per RE)")
    ax_r.set_title("RSRP: thin = L1 sample (10 ms, with fast fading), thick = L3 filtered (k = 4)", loc="left")
    ax_r.legend(loc="lower left", ncols=len(cells), fontsize=8)

    s_best = sinr[np.arange(len(t)), best]
    ax_s.plot(t, s_best, color=SERIES[0], lw=1.2)
    for v, name, off in ((cfg.rlf.sinr_qout_dB, "Qout", -9), (cfg.rlf.sinr_qin_dB, "Qin", 3)):
        ax_s.axhline(v, color=INK2, lw=1, ls="--")
        ax_s.annotate(f"{name} {v:.0f} dB", (t[0], v), xytext=(2, off), textcoords="offset points", fontsize=8, color=INK2)
    ax_s.set_xlabel("time (s)")
    ax_s.set_ylabel("SINR (dB)")
    ax_s.set_title("SINR of the strongest-L3 cell (ideal serving cell, full load)", loc="left")

    fig.tight_layout()
    fig.savefig(OUT / "rsrp_trace.png")
    plt.close(fig)
    print(f"trace: cells that were strongest along the path: {cells}; "
          f"SINR range {s_best.min():.1f} .. {s_best.max():.1f} dB; "
          f"time below Qout {100 * np.mean(s_best < cfg.rlf.sinr_qout_dB):.1f}%; "
          f"max |ΔL1 sample| between steps {np.abs(np.diff(l1s[:, cells], axis=0)).max():.1f} dB")


def fig_checks(args) -> None:
    cfg = load_config(overrides={"sim": {"seed": args.seed}, "mobility": {"n_ues": 1}})
    sc = RadioScene(cfg)
    ch, dep = sc.channel, sc.deployment
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))

    # (a) shadowing map of cell 0 (NLOS map, sigma scaled)
    ax = axs[0, 0]
    f = ch.sf_nlos.fields[0] * ch.sf_std["NLOS"]
    im = ax.imshow(f, origin="lower", extent=(0, dep.width_m, 0, dep.height_m), cmap="RdBu_r", vmin=-20, vmax=20)
    ax.scatter(*dep.cell_xy[0], marker="^", color=INK, s=50)
    ax.annotate("cell 0", dep.cell_xy[0], xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="shadowing (dB)", shrink=0.85)
    ax.set_title("NLOS shadowing map of cell 0 (each cell has its own)", loc="left")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    # (b) shadowing autocorrelation vs Gudmundson exp(-d/dcorr); cross-correlation between cells
    ax = axs[0, 1]
    for i, (name, stack, dc) in enumerate((("LOS", ch.sf_los, 10.0), ("NLOS", ch.sf_nlos, 13.0))):
        F = stack.fields.astype(float)
        lags = np.arange(0, int(60 / stack.dx))
        r = [np.mean(F * np.roll(F, k, axis=2)) / np.mean(F * F) for k in lags]
        d = lags * stack.dx
        ax.plot(d, r, color=SERIES[i], lw=2, label=f"{name} map (empirical)")
        ax.plot(d, np.exp(-d / dc), color=SERIES[i], lw=1, ls="--", label=f"exp(-d/{dc:.0f} m)")
    cross = np.mean([np.corrcoef(ch.sf_nlos.fields[0].ravel(), ch.sf_nlos.fields[b].ravel())[0, 1]
                     for b in range(1, dep.n_cells)])
    ax.set_title(f"Shadowing autocorrelation; mean corr. between cells = {cross:+.3f}", loc="left")
    ax.set_xlabel("distance (m)")
    ax.set_ylabel("correlation")
    ax.legend(fontsize=8)

    # (c) fading autocorrelation (AR(1)) vs Jakes J0
    ax = axs[1, 0]
    rng = np.random.default_rng(args.seed)
    dt = cfg.sim.time_step_ms / 1000
    lag = np.arange(0, 21)
    for i, v in enumerate((3, 30, 120)):
        ff = FastFading(rng, 1, 400, 1, cfg.deployment.carrier_frequency_GHz, 9.0)
        H = np.array([ff.step(np.array([v / 3.6]), dt, np.zeros((1, 400), bool)) * 0 + ff.h[0, :, 0]
                      for _ in range(3000)])
        r = [np.mean(H[k:] * np.conj(H[:len(H) - k])).real / np.mean(np.abs(H) ** 2) for k in lag]
        fd = v / 3.6 / (3e8 / (cfg.deployment.carrier_frequency_GHz * 1e9))
        ax.plot(lag * dt * 1e3, r, color=SERIES[i], lw=2, marker="o", ms=4, label=f"{v} km/h AR(1)")
        tt = np.linspace(0, lag[-1] * dt, 200)
        ax.plot(tt * 1e3, j0(2 * np.pi * fd * tt), color=SERIES[i], lw=1, ls="--", label=f"{v} km/h Jakes J0")
    ax.set_title("Fast-fading autocorrelation (matches Jakes at lag 10 ms only)", loc="left")
    ax.set_xlabel("lag (ms)")
    ax.set_ylabel("correlation of h")
    ax.legend(fontsize=7, ncols=2)

    # (d) LOS probability from the spatially consistent LOS maps vs TR 38.901
    ax = axs[1, 1]
    g = np.random.default_rng(args.seed + 1)
    xy = g.uniform([0, 0], [dep.width_m, dep.height_m], size=(20000, 2))
    d2d = dep.distance_2d(xy)
    los = ch.los_state(xy, d2d)
    bins = np.arange(0, 301, 15)
    idx = np.digitize(d2d.ravel(), bins)
    emp = [los.ravel()[idx == k].mean() for k in range(1, len(bins))]
    mid = 0.5 * (bins[1:] + bins[:-1])
    ax.plot(mid, emp, color=SERIES[0], lw=0, marker="o", ms=6, label="simulated LOS fraction")
    dd = np.linspace(1, 300, 300)
    ax.plot(dd, los_probability_umi(dd), color=INK2, lw=2, label="TR 38.901 UMi Pr_LOS")
    ax.set_title("LOS probability vs 2-D distance", loc="left")
    ax.set_xlabel("2-D distance (m)")
    ax.set_ylabel("P(LOS)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "channel_checks.png")
    plt.close(fig)


def benchmark(args) -> None:
    cfg = load_config(overrides={"sim": {"seed": args.seed, "duration_s": 60.0}})
    t0 = time.perf_counter()
    sc = RadioScene(cfg)
    t_init = time.perf_counter() - t0
    for _ in range(sc.n_steps):
        sc.step()
    t_run = time.perf_counter() - t0 - t_init
    msg = (f"radio-only run: {sc.mobility.n_ues} UEs, {sc.deployment.n_cells} cells, {sc.n_steps} steps of "
           f"{cfg.sim.time_step_ms} ms: init (maps) {t_init:.1f} s, stepping {t_run:.1f} s")
    print(msg)
    (OUT / "benchmark.txt").write_text(msg + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--speed", type=float, default=60.0)
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_trace(args)
    fig_checks(args)
    benchmark(args)


if __name__ == "__main__":
    main()

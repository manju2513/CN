"""Shadowing check: does shadowing change the A3 decision? (reference-code bug #1)

Three channel variants on IDENTICAL trajectories and fast fading (separate RNG streams):
  off          shadowing disabled
  common       one shadowing value per position added to ALL cells (the reference-code bug)
  per-BS       independent, spatially correlated map per BS (hosim default)

Part 1 (radio only, no handovers): every 10 ms and for every UE, take the serving cell of the
'off' run (strongest L3 cell) and evaluate the A3 entering condition (Mn - Mp > offset + hys)
and the best neighbour. Report how often each variant agrees with 'off'.
Part 2 (full simulator): number of A3 attempts and how many match the 'off' run.
Writes results/sanity/shadowing_check.png and .txt.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hosim.config import load_config
from hosim.radio import RadioScene
from hosim.simulator import Simulator

OUT = pathlib.Path(__file__).resolve().parent.parent / "results_v2" / "sanity"
VARIANTS = {
    "off": {"channel": {"shadowing": {"enabled": False}}},
    "common (bug)": {"channel": {"shadowing": {"enabled": True, "per_bs_independent": False}}},
    "per-BS (hosim)": {"channel": {"shadowing": {"enabled": True, "per_bs_independent": True}}},
}
COLORS = {"off": "#666666", "common (bug)": "#f47230", "per-BS (hosim)": "#257de0"}
DURATION = 30.0


def radio_traces(name: str):
    cfg = load_config(overrides={**VARIANTS[name], "sim": {"duration_s": DURATION}})
    sc = RadioScene(cfg)
    l3 = np.empty((sc.n_steps, sc.mobility.n_ues, sc.deployment.n_cells))
    for t in range(sc.n_steps):
        sc.step()
        l3[t] = sc.meas.l3_dBm
    return cfg, l3


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    traces = {k: radio_traces(k) for k in VARIANTS}
    cfg, l3_off = traces["off"]
    thr = cfg.handover.a3.a3_offset_dB + cfg.handover.a3.hysteresis_dB
    warm = int(cfg.sim.warmup_s / (cfg.sim.time_step_ms / 1000))
    T, U, B = l3_off.shape
    serv = l3_off.argmax(axis=2)                                   # reference serving cell per (t, UE)
    lines = []

    def decision(l3):
        mp = np.take_along_axis(l3, serv[:, :, None], axis=2)[:, :, 0]
        gap = l3 - mp[:, :, None]
        np.put_along_axis(gap, serv[:, :, None], -np.inf, axis=2)
        return gap.max(axis=2) > thr, gap.argmax(axis=2), gap.max(axis=2)

    d_off = decision(l3_off)
    lines.append(f"Part 1: radio only, {U} UEs x {DURATION - cfg.sim.warmup_s:.0f} s, A3 threshold offset+hys = {thr} dB")
    for k, (_, l3) in traces.items():
        cond, best, gap = decision(l3)
        agree_c = (cond == d_off[0])[warm:].mean()
        agree_b = (best == d_off[1])[warm:].mean()
        maxdiff = np.abs(gap - d_off[2])[warm:].max()
        lines.append(f"  {k:16s} A3-condition agrees with 'off' {100 * agree_c:6.2f}% of samples; "
                     f"same best neighbour {100 * agree_b:6.2f}%; max |Δ(Mn-Mp)| {maxdiff:6.2f} dB")

    # Part 2: full simulator
    att = {}
    for k, ov in VARIANTS.items():
        sim = Simulator(load_config(overrides={**ov, "sim": {"duration_s": DURATION}})).run()
        ev = sim.log.to_frame()
        a = ev[ev.event == "ATTEMPT"][["t_s", "ue", "source", "target"]]
        att[k] = a
    ref = {(int(r.ue), int(r.source), int(r.target), round(r.t_s, 2)) for r in att["off"].itertuples()}
    lines.append("Part 2: full simulator (A3 default), attempts and exact matches with 'off' (same UE, cells, time)")
    for k, a in att.items():
        keys = {(int(r.ue), int(r.source), int(r.target), round(r.t_s, 2)) for r in a.itertuples()}
        lines.append(f"  {k:16s} attempts {len(a):4d}; identical to 'off': {len(keys & ref):4d} ({100 * len(keys & ref) / max(len(keys), 1):5.1f}%)")
    text = "\n".join(lines)
    print(text)
    (OUT / "shadowing_check.txt").write_text(text + "\n", encoding="utf-8")

    # figure: Mn - Mp for one UE under the three variants
    dt = cfg.sim.time_step_ms / 1000
    t = np.arange(1, T + 1) * dt
    ue = int(np.argmax([(traces["per-BS (hosim)"][1][warm:, u].argmax(1) != serv[warm:, u]).mean() for u in range(U)]))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for k, (_, l3) in traces.items():
        _, _, gap = decision(l3)
        ax.plot(t, gap[:, ue], color=COLORS[k], lw=2 if k != "common (bug)" else 1.2,
                ls="-" if k != "common (bug)" else "--", label=k)
    ax.axhline(thr, color="#191919", lw=1, ls=":")
    ax.annotate(f"A3 entering threshold ({thr:g} dB)", (t[0], thr), xytext=(2, 4), textcoords="offset points",
                fontsize=8, color="#191919")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("best Mn − Mp (dB, L3)")
    ax.set_title(f"UE {ue}: best-neighbour margin over the same serving cell. 'common' lies on top of 'off'; "
                 f"per-BS shadowing changes the decision", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "shadowing_check.png", dpi=130)


if __name__ == "__main__":
    main()

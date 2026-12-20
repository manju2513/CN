"""Fig.: relative cost reduction of DW + shield and of BO vs two-stage by speed x ISD (full load), LTM and CHO
(results/phase5/m1/heatmap_cells.csv; gain_pct = -relative cost change, positive = lower cost than two-stage).
Numbers are printed in every cell, so the figure reads in grayscale; the shading repeats the size (light = small,
dark = large) and hatching marks cells where the method costs MORE than two-stage."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _style import COL_W, LABEL, MECH, ROOT, save, setup

LIM = 20.0
setup()
mpl.rcParams["hatch.linewidth"] = 0.4
h = pd.read_csv(ROOT / "results/phase5/m1/heatmap_cells.csv")
methods, mechs = ["dw_shield", "bayes_opt"], ["ltm", "cho"]
fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.9), sharex=True, sharey=True)
for i, mech in enumerate(mechs):
    for j, m in enumerate(methods):
        ax = axes[i, j]
        d = h[(h.mech == mech) & (h.method == m)].pivot(index="speed", columns="isd_m", values="gain_pct")
        key = lambda i: [999.0 if str(x) == "mixed" else float(x) for x in i]
        d = d.sort_index(key=key, ascending=False)
        v = d.to_numpy()
        ax.imshow(np.clip(np.abs(v), 0, LIM), cmap="Greys", vmin=0, vmax=LIM * 1.6, aspect="auto")
        for (r, c), x in np.ndenumerate(v):
            if np.isnan(x):
                continue
            if x < 0:
                ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fill=False, hatch="///", lw=0, color="0.55"))
            ax.text(c, r, f"{x:+.0f}" if abs(x) >= 10 else f"{x:+.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(x) > LIM * 0.9 else "black")
        ax.set_xticks(range(v.shape[1]), [f"{int(c)}" for c in d.columns])
        ax.set_yticks(range(v.shape[0]), ["mixed" if str(s) == "mixed" else f"{float(s):g}" for s in d.index])
        ax.grid(False)
        ax.set_title(f"{MECH[mech]}: {LABEL[m]}", fontsize=7, pad=2)
for ax in axes[:, 0]:
    ax.set_ylabel("Speed (km/h)")
for ax in axes[-1, :]:
    ax.set_xlabel("ISD (m)")
fig.text(0.5, -0.04, "Cost reduction vs two-stage (%), positive = lower cost; hatched = higher cost", ha="center",
         fontsize=7)
fig.tight_layout(pad=0.3)
save(fig, "fig_gain_heatmap")

"""Fig.: cost per UE-minute split by failure type (stacked), main methods, per mechanism
(results/phase5/m1/cost_breakdown.csv). Each failure type has its own gray level and hatch."""

import matplotlib.pyplot as plt
import pandas as pd

from _style import GRAYS, HATCHES, LABEL, MECH, REPORT, ROOT, TWO_COL_W, save, setup

METHODS = ["dw", "dw_shield", "two_stage", "dqn_nopred", "bayes_opt", "default"]
PARTS = {"TOO_LATE": "Too late", "TOO_LATE_NO_HO": "RLF, no HO", "WRONG_CELL": "Wrong cell",
         "TOO_EARLY": "Too early", "PING_PONG": "Ping-pong", "FAILURE_REEST_TARGET": "Re-est. target",
         "RLF_SOURCE_REEST_SOURCE": "RLF, re-est. source"}
setup()
c = pd.read_csv(ROOT / "results/phase5/m1/cost_breakdown.csv")
fig, axes = plt.subplots(1, 3, figsize=(TWO_COL_W, 2.0), sharey=False)
for ax, mech in zip(axes, ["ltm", "cho", "a3"]):
    d = c[c.mech == mech].set_index("method")
    ms = [m for m in METHODS if m in d.index]
    bottom = pd.Series(0.0, index=ms)
    for k, (col, lab) in enumerate(PARTS.items()):
        v = d.loc[ms, col]
        ax.bar(range(len(ms)), v, bottom=bottom, color=GRAYS[k], hatch=HATCHES[k], edgecolor="0.1", lw=0.4,
               label=lab if mech == "ltm" else None)
        bottom += v
    ax.set_xticks(range(len(ms)), [LABEL[m] for m in ms], rotation=35, ha="right")
    ax.set_title(MECH[mech], loc="left", pad=2)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Cost per UE-minute")
fig.legend(loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.08), frameon=False, handlelength=1.6)
fig.tight_layout(w_pad=0.8)
save(fig, "fig_cost_breakdown")

"""Fig.: final-test cost per UE-minute of every frozen method, per mechanism, with 95 % bootstrap CIs over
environments (results/phase5/m1/main_table_<mech>.csv)."""

import matplotlib.pyplot as plt
import pandas as pd

from _style import COL_W, LABEL, MECH, METHOD_STYLE, REPORT, ROOT, save, setup

setup()
fig, axes = plt.subplots(3, 1, figsize=(COL_W, 4.2), sharex=False)
for ax, mech in zip(axes, ["ltm", "cho", "a3"]):
    t = pd.read_csv(ROOT / f"results/phase5/m1/main_table_{mech}.csv").set_index("method")
    order = [m for m in REPORT["method_order"] if m in t.index][::-1]
    for i, m in enumerate(order):
        r = t.loc[m]
        mk, fill, g = METHOD_STYLE[m]
        ax.errorbar(r.total_cost_per_ue_min, i, xerr=[[r.total_cost_per_ue_min - r.total_cost_per_ue_min_lo],
                                                      [r.total_cost_per_ue_min_hi - r.total_cost_per_ue_min]],
                    fmt=mk, color=g, mfc=g if fill == "full" else "white", mec=g, ecolor=g, capsize=1.5, lw=0.8)
    ax.set_yticks(range(len(order)), [LABEL[m] for m in order])
    ax.set_title(MECH[mech], loc="left", pad=2)
    ax.grid(axis="y", visible=False)
axes[-1].set_xlabel("Cost per UE-minute (lower is better), 95 % CI over environments")
fig.tight_layout(h_pad=0.6)
save(fig, "fig_main_cost")

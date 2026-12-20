"""Fig.: M2 sensitivity: cost change vs two-stage of DW + shield and of BO (nominal tuning) under each
perturbation, LTM and CHO, 95 % bootstrap CI (results/phase5/m2/sens_pairs.csv)."""

import matplotlib.pyplot as plt
import pandas as pd

from _style import COL_W, LABEL, MECH, ROOT, save, setup

SETTINGS = ["nominal", "all_nlos", "load_0.5", "load_0.75", "los_transition_30m", "l3_k1", "intersite_corr_0.5",
            "legacy_cmd_minus8dB", "fast_fading_off"]
NAMES = {"nominal": "Nominal", "all_nlos": "All NLOS", "load_0.5": "Load 0.5", "load_0.75": "Load 0.75",
         "los_transition_30m": "LOS transition 30 m", "l3_k1": "L3 filter k = 1",
         "intersite_corr_0.5": "Inter-site corr. 0.5", "legacy_cmd_minus8dB": "Legacy cmd. (-8 dB)",
         "fast_fading_off": "No fast fading"}
STY = {"dw_shield": ("D", "0.0", "full"), "bayes_opt": ("o", "0.45", "none")}
setup()
p = pd.read_csv(ROOT / "results/phase5/m2/sens_pairs.csv")
p = p[(p.vs == "two_stage") & (p.metric == "total_cost_per_ue_min")]
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.4), sharey=True)
for ax, mech in zip(axes, ["ltm", "cho"]):
    for k, m in enumerate(["dw_shield", "bayes_opt"]):
        mk, g, fill = STY[m]
        for i, s in enumerate(SETTINGS):
            r = p[(p.mech == mech) & (p.method == m) & (p.setting == s)]
            if not len(r):
                continue
            r = r.iloc[0]
            y = len(SETTINGS) - 1 - i + (0.15 if k == 0 else -0.15)
            ax.errorbar(r.rel_pct, y, xerr=[[r.rel_pct - r.rel_lo], [r.rel_hi - r.rel_pct]], fmt=mk, color=g,
                        mfc=g if fill == "full" else "white", mec=g, ms=3, capsize=1, lw=0.7,
                        label=LABEL[m] if i == 0 and mech == "ltm" else None)
    ax.axvline(0, color="0.3", lw=0.6)
    ax.set_title(MECH[mech], loc="left", pad=2)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(SETTINGS)), [NAMES[s] for s in SETTINGS][::-1], fontsize=6.5)
fig.supxlabel("Cost change vs two-stage (%), negative = lower cost", fontsize=7, y=0.07)
fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.06))
fig.tight_layout(w_pad=0.5)
save(fig, "fig_sensitivity")

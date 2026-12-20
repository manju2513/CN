"""Fig.: pre-registered hypotheses H1-H5, relative change with 95 % bootstrap CI per mechanism
(results/phase5/m1/hypotheses.csv). Filled marker = supported (Holm-significant and seed-level direction
consistent); open = not supported."""

import matplotlib.pyplot as plt
import pandas as pd

from _style import COL_W, LABEL, MECH, ROOT, save, setup

MK = {"ltm": "o", "cho": "s", "a3": "^"}
GR = {"ltm": "0.0", "cho": "0.4", "a3": "0.65"}
METRIC = {"total_cost_per_ue_min": "cost", "rlf_av_avoidable_per_ue_min": "avoidable RLF"}
setup()
h = pd.read_csv(ROOT / "results/phase5/m1/hypotheses.csv")
rows = list(dict.fromkeys(zip(h.hypothesis, h.method, h.vs, h.metric)))
seen = set()
fig, ax = plt.subplots(figsize=(COL_W, 2.6))
for i, (hyp, m, vs, met) in enumerate(rows):
    y = len(rows) - 1 - i
    for k, mech in enumerate(["ltm", "cho", "a3"]):
        r = h[(h.hypothesis == hyp) & (h.mech == mech) & (h.method == m)]
        if not len(r):
            continue
        r = r.iloc[0]
        yy = y + (k - 1) * 0.22
        ax.errorbar(r.rel_pct, yy, xerr=[[r.rel_pct - r.rel_lo], [r.rel_hi - r.rel_pct]], fmt=MK[mech],
                    color=GR[mech], mfc=GR[mech] if r.supported else "white", mec=GR[mech], ms=3.5, capsize=1,
                    lw=0.7, label=None if mech in seen else MECH[mech])
        seen.add(mech)
ax.axvline(0, color="0.3", lw=0.6)
ax.set_yticks(range(len(rows)), [f"{hyp}: {LABEL[m]} vs {LABEL[vs]}, {METRIC[met]}" for hyp, m, vs, met in rows][::-1],
              fontsize=6.5)
ax.set_xlabel("Change vs comparison method (%), negative = lower")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handletextpad=0.2)
fig.text(0.0, -0.06, "Filled: supported (Holm p < 0.05 and seed-level direction); open: not supported", fontsize=6.5)
fig.tight_layout()
save(fig, "fig_hypotheses")

"""Fig.: failure analysis on example final-test environments (results/phase5/m4/failure_events.parquet,
failure_cases.csv): (a) labelled outcomes per method in each case; (b) one UE's serving cell over time in the
LTM case where DW + shield gains most, DW + shield vs two-stage (same trajectory), ping-pongs marked."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _style import GRAYS, HATCHES, LABEL, ROOT, TWO_COL_W, save, setup

CASES = {"ltm_dw_best": "LTM, DW best", "ltm_dw_worst": "LTM, DW worst", "cho_dw_best": "CHO, DW best",
         "cho_shield_busiest": "CHO, shield busiest"}
METHODS = ["dw_shield", "two_stage", "bayes_opt", "default"]
SHORT = {"dw_shield": "DW+sh.", "two_stage": "2-stage", "bayes_opt": "BO", "default": "Default"}
LABS = {"TOO_LATE": "Too late", "WRONG_CELL": "Wrong cell", "TOO_EARLY": "Too early", "PING_PONG": "Ping-pong"}
setup()
e = pd.read_parquet(ROOT / "results/phase5/m4/failure_events.parquet")
a = e[e.kind == "attempt"]
fig = plt.figure(figsize=(TWO_COL_W, 2.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
ax = fig.add_subplot(gs[0])
x, ticks = 0, []
for case, cname in CASES.items():
    for m in METHODS:
        cnt = a[(a.case == case) & (a.method == m)].label.value_counts()
        bottom = 0
        for k, (lab, nm) in enumerate(LABS.items()):
            v = cnt.get(lab, 0)
            ax.bar(x, v, bottom=bottom, color=GRAYS[k], hatch=HATCHES[k], edgecolor="0.1", lw=0.4,
                   label=nm if x == 0 else None)
            bottom += v
        ticks.append((x, SHORT[m]))
        x += 1
    x += 0.8
ax.set_xticks([t for t, _ in ticks], [s for _, s in ticks], rotation=90, fontsize=6)
ymax = max(p.get_height() + p.get_y() for p in ax.patches)
for i, cname in enumerate(CASES.values()):
    ax.text(i * (len(METHODS) + 0.8) + 1.5, ymax * 1.04, cname, ha="center", fontsize=6.5)
ax.set_ylim(0, ymax * 1.12)
ax.set_ylabel("Labelled handovers per episode")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", fontsize=6, frameon=False, ncol=4, bbox_to_anchor=(0.5, -0.32))
ax.set_title("(a) Outcomes in example environments (training seed 0)", loc="left", fontsize=7, pad=10)

# (b) one UE: largest ping-pong reduction, DW + shield vs two-stage, ltm_dw_best
ax2 = fig.add_subplot(gs[1])
c = a[a.case == "ltm_dw_best"]
pp = c[c.label == "PING_PONG"].groupby(["method", "ue"]).size().unstack(0, fill_value=0)
ue = int((pp["two_stage"] - pp["dw_shield"]).idxmax())
rl = e[(e.kind == "rlf") & (e.case == "ltm_dw_best") & (e.ue == ue)]
u = pd.concat([c[c.ue == ue].source, c[c.ue == ue].target, rl.cell, rl.reest_cell]).dropna().astype(int)
rank = {cc: i for i, cc in enumerate(sorted(pd.unique(u)))}
for k, (m, g, ls, off) in enumerate([("two_stage", "0.5", "-", 0.15), ("dw_shield", "0.0", "-", -0.15)]):
    d = c[(c.method == m) & (c.ue == ue) & (c.executed.astype(bool))]
    r = rl[(rl.method == m) & rl.reest_cell.notna()]
    # serving-cell changes: executed handovers (at completion) and RLF re-establishments (at the RLF)
    ch = pd.concat([pd.DataFrame({"t": d.t_end_s, "cell": d.target}),
                    pd.DataFrame({"t": r.t_s, "cell": r.reest_cell})]).sort_values("t")
    first = d.sort_values("t_end_s").source.iloc[0] if len(d) else ch.cell.iloc[0]
    if len(r) and (not len(d) or r.t_s.min() < d.t_end_s.min()):
        first = r.sort_values("t_s").cell.iloc[0]
    t = np.r_[ch.t.min() - 1, ch.t.to_numpy()]
    s = np.r_[rank[int(first)], [rank[int(v)] for v in ch.cell]]
    ax2.step(t, s + off, where="post", color=g, ls=ls, lw=0.9,
             label=f"{LABEL[m]} ({int(pp.loc[ue, m])} PP, {len(r)} RLF)")
    p = d[d.label == "PING_PONG"]
    ax2.plot(p.t_end_s, [rank[int(v)] + off for v in p.target], "x", color=g, ms=3.5, mew=0.8)
    ax2.plot(r.t_s, [rank[int(v)] + off for v in r.reest_cell], "o", mfc="white", mec=g, ms=3.5, mew=0.8)
ax2.text(0.01, 0.98, "x ping-pong   o RLF + re-establishment", transform=ax2.transAxes, fontsize=5.5, va="top")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Serving cell (index)")
ax2.set_title(f"(b) UE {ue}, LTM 120 km/h, ISD 150 m, load 0.5", loc="left", fontsize=7, pad=10)
ax2.legend(loc="lower right", fontsize=6, frameon=True, framealpha=0.9, edgecolor="none", ncol=1)
ax2.grid(axis="x", visible=False)
fig.tight_layout(w_pad=1.0)
save(fig, "fig_failure_cases")

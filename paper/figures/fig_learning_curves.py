"""Fig.: validation cost during training (Phase 4 runs; results/phase4/{two_stage/ref,joint/dw}/<mech>/seed<j>/
curve.csv). Rounds up to the split round are shared by both methods; after it DW trains with the regret-weighted
predictor. Line = mean over the training seeds, band = min-max over seeds."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from _style import COL_W, MECH, ROOT, save, setup

p4 = yaml.safe_load(open(ROOT / "config/phase4.yaml"))
SPLIT = p4["two_stage"]["split_round"]
SEEDS = range(p4["two_stage"]["n_seeds"])
RUNS = {"two_stage": ("results/phase4/two_stage/ref/{m}/seed{s}/curve.csv", "Two-stage", "0.55", "--", "s"),
        "dw": ("results/phase4/joint/dw/{m}/seed{s}/curve.csv", "DW (joint)", "0.0", "-", "o")}

setup()
fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2.05, 1.9), sharex=True)
for ax, mech in zip(axes, ["ltm", "cho", "a3"]):
    for key, (pat, lab, gray, ls, mk) in RUNS.items():
        cs = [pd.read_csv(ROOT / pat.format(m=mech, s=s)).dropna(subset=["val_cost"]) for s in SEEDS]
        rnd = cs[0]["round"].to_numpy() + 1                    # rounds are 0-based in the files
        v = np.stack([c["val_cost"].to_numpy() for c in cs])
        if key == "dw":                                       # identical to two-stage up to the split
            keep = rnd >= SPLIT
            rnd, v = rnd[keep], v[:, keep]
        ax.fill_between(rnd, v.min(0), v.max(0), color=gray, alpha=0.15, lw=0)
        ax.plot(rnd, v.mean(0), color=gray, ls=ls, marker=mk, ms=3, lw=1.1, label=lab)
    ax.axvline(SPLIT + 0.5, color="0.3", lw=0.6, ls=":")
    ax.set_title(MECH[mech])
    ax.set_xlabel("Training round")
axes[0].set_ylabel("Validation cost / UE-min")
axes[0].legend(frameon=False, loc="upper right")
fig.tight_layout(w_pad=0.6)
save(fig, "fig_learning_curves")

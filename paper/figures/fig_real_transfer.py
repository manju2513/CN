"""Fig.: M3 real-data transfer (NUWiNS trip2): macro-F1 and ping-pong AUROC, zero-shot and after fine-tuning on
10 % / 25 % of runs; mean over 5 split seeds with min-max bars (results/phase5/m3/{zeroshot,finetune}.csv)."""

import matplotlib.pyplot as plt
import pandas as pd

from _style import COL_W, ROOT, save, setup

setup()
z = pd.read_csv(ROOT / "results/phase5/m3/zeroshot.csv")
f = pd.read_csv(ROOT / "results/phase5/m3/finetune.csv")
ARMS = [("two_stage", "Two-stage predictor", "s", "0.5", "full"), ("dw_a3", "DW predictor (A3)", "D", "0.0", "full"),
        ("scratch", "MLP from scratch", "o", "0.3", "none")]
X = {"zero": 0, 0.10: 1, 0.25: 2}
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8))
for ax, met, lab in zip(axes, ["macro_f1", "auroc_ping_pong"], ["Macro-F1", "AUROC, ping-pong"]):
    for k, (arm, name, mk, g, fill) in enumerate(ARMS):
        xs, ys, lo, hi = [], [], [], []
        if arm != "scratch":
            v = z[z.predictor == arm][met]
            xs.append(X["zero"]); ys.append(v.mean()); lo.append(v.mean() - v.min()); hi.append(v.max() - v.mean())
        for fr in (0.10, 0.25):
            v = f[(f.arm == arm) & (f.train_frac.round(2) == fr)][met]
            xs.append(X[fr]); ys.append(v.mean()); lo.append(v.mean() - v.min()); hi.append(v.max() - v.mean())
        xs = [x + (k - 1) * 0.12 for x in xs]
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk + "-", color=g, mfc=g if fill == "full" else "white", mec=g,
                    ms=3, capsize=1, lw=0.7, label=name if met == "macro_f1" else None)
    if met == "macro_f1":
        b = z[z.predictor == "always_success"][met].mean()
        ax.axhline(b, color="0.3", ls=":", lw=0.7)
        ax.text(2.3, b, "always\nSUCCESS", fontsize=5.5, va="center", ha="right", color="0.3")
    else:
        ax.axhline(0.5, color="0.3", ls=":", lw=0.7)
    ax.set_xticks([0, 1, 2], ["zero-shot", "10 %", "25 %"])
    ax.set_ylabel(lab)
    ax.grid(axis="x", visible=False)
fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.1), fontsize=6, handlelength=1.5)
fig.tight_layout(w_pad=0.8)
save(fig, "fig_real_transfer")

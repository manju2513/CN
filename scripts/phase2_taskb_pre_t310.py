"""Phase 2 revision, Task B: an early warning that works BEFORE T310 starts.

In phase2_taskb.py the alarm threshold maximises F1 on ALL validation snapshots. Those are dominated by
snapshots where T310 is already running (failure under way), so the threshold is high and, on pre-T310
snapshots at H <= 1 s, the alarm almost never fires. Two remedies, both evaluated here:

  A  rethreshold   the existing models (cached runs), threshold maximising F1 on PRE-T310 validation snapshots
  B  pre-trained   XGBoost (snapshot / history features) trained and early-stopped on pre-T310 snapshots only,
                   threshold as in A

At run time no T310 state is needed: one threshold is applied to every snapshot. Rows are scored on the
pre-T310 subset (the actionable case) and on all snapshots (what the alarm costs overall). t310_running is
used only to select training rows and to define the evaluation subset, never as an input.

Writes <output_dir>/taskb/pre_t310.{md,csv}, runs to <output_dir>/cache/taskb_runs/pre_*.npz (resumable).
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from hosim.config import Cfg, deep_merge
from phase2.calibration import fit
from phase2.data import ROOT, load_phase2_config
from phase2.metrics import summarize
from phase2.splits import main_split

from phase2_taskb import LABEL, best_threshold, context, features, fit_xgb, labels, load, logit, scores, to2


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    split_cfg = Cfg(deep_merge(cfg.to_dict(), {"split": {"stratify_by": list(cfg.taskb.stratify_by)}}))
    tb = cfg.taskb
    H = [float(h) for h in tb.horizons_s]
    out = ROOT / cfg.output_dir / "taskb"
    runs = ROOT / cfg.output_dir / "cache" / "taskb_runs"
    t0 = time.time()
    s, W = load(cfg)
    Y, M = labels(s, H)
    f = features(s, W, cfg)
    del W
    ctx = context(s)
    Xtab = pd.concat([f, ctx.reset_index(drop=True)], axis=1)
    pre = ~s.t310_running.to_numpy(bool)
    sets = {"snapshot_xgb": [c for c in f.columns if c.startswith("snap__")] + list(ctx.columns),
            "history_xgb": [c for c in f.columns if c.startswith("hist__")] + list(ctx.columns)}
    print(f"{len(s)} snapshots, {pre.mean():.3f} pre-T310 ({time.time() - t0:.0f} s)", flush=True)

    rows = []
    for seed in range(int(cfg.metrics.n_seeds)):
        sp = main_split(s, split_cfg, seed).to_numpy()
        tr, va, te = sp == "train", sp == "val", sp == "test"
        preds = {}
        for name, cols in sets.items():
            for j, h in enumerate(H):
                z = np.load(runs / f"{name}_H{h}_s{seed}.npz")
                preds[("A_rethreshold", name, h)] = (z["zv"], z["zt"])
                path = runs / f"pre_{name}_H{h}_s{seed}.npz"
                if not path.exists():
                    a, b = tr & M[:, j] & pre, va & M[:, j] & pre
                    m = fit_xgb(Xtab.loc[a, cols].to_numpy(np.float32), Y[a, j], Xtab.loc[b, cols].to_numpy(np.float32),
                                Y[b, j], dict(tb.xgb), seed)
                    np.savez_compressed(path, zv=logit(m.predict_proba(Xtab.loc[va, cols].to_numpy(np.float32))[:, 1]),
                                        zt=logit(m.predict_proba(Xtab.loc[te, cols].to_numpy(np.float32))[:, 1]))
                    print(f"pre {name} H={h} seed {seed}: {m.best_iteration} rounds ({time.time() - t0:.0f} s)", flush=True)
                z = np.load(path)
                preds[("B_pre_trained", name, h)] = (z["zv"], z["zt"])
        z = np.load(runs / f"gru_s{seed}.npz")
        for j, h in enumerate(H):
            preds[("A_rethreshold", "gru", h)] = (z["zv"][:, j], z["zt"][:, j])

        for (variant, name, h), (zv, zt) in preds.items():
            j = H.index(h)
            mv, mt = M[va, j], M[te, j]
            yv, yt = Y[va, j][mv].astype(int), Y[te, j][mt].astype(int)
            prev, pret = pre[va][mv], pre[te][mt]
            # calibrated on the validation rows the model is meant for
            cal_rows = prev if variant == "B_pre_trained" else np.ones(len(yv), bool)
            cal = fit("bias_temperature", to2(zv[mv][cal_rows]), yv[cal_rows])
            pv, pt = cal(to2(zv[mv]))[:, 1], cal(to2(zt[mt]))[:, 1]
            thr = best_threshold(yv[prev], pv[prev])                 # F1-optimal on PRE-T310 validation
            lead = s.lead_s.to_numpy()[te][mt]
            for subset, msk in (("pre_t310", pret), ("all", np.ones(len(yt), bool))):
                sc_ = scores(yt[msk], pt[msk], thr, int(tb.ece_bins))
                if sc_:
                    sc_["alarm_rate"] = float((pt[msk] >= thr).mean())
                    rows.append({"variant": variant, "model": name, "H": h, "seed": seed, "subset": subset,
                                 "threshold": thr, **sc_})
            for lo, hi in ((0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)):
                b = pret & (lead > lo) & (lead <= hi) & (lead <= h)
                if b.any():
                    rows.append({"variant": variant, "model": name, "H": h, "seed": seed,
                                 "subset": f"lead_pre_{lo}-{hi}", "recall": float((pt[b] >= thr).mean()),
                                 "n": int(b.sum())})

    df = pd.DataFrame(rows)
    df.to_csv(out / "pre_t310_runs.csv", index=False)
    met = ["prevalence", "pr_auc", "roc_auc", "precision", "recall", "f1", "alarm_rate", "ece", "n"]
    summ = summarize(df, ["variant", "model", "H", "subset"], met, float(cfg.metrics.ci_level))
    summ.to_csv(out / "pre_t310.csv", index=False)

    base = pd.read_csv(out / "summary.csv")                        # original rows, threshold on all snapshots
    fmt = lambda r, m: f"{r[m]:.3f} ± {r[m + '_ci']:.3f}"
    vname = {"A_rethreshold": "existing model, pre-T310 threshold", "B_pre_trained": "trained on pre-T310"}
    md = ["# Task B: early warning before T310 starts (test split)", "",
          "Original = threshold maximising F1 on all validation snapshots (taskb/tables.md). A = same models, "
          "threshold maximising F1 on pre-T310 validation snapshots. B = XGBoost trained, early-stopped and "
          "calibrated on pre-T310 snapshots only, threshold as in A. One threshold is applied to every "
          "snapshot, so no T310 state is needed at run time. Mean ± 95 % CI over 5 seeds.", ""]
    for subset, title in (("pre_t310", "Pre-T310 snapshots (the actionable case)"),
                          ("all", "All snapshots at the same threshold (what the alarm costs overall)")):
        md += [f"## {title}", "",
               "| H (s) | model | variant | prevalence | PR-AUC | precision | recall | F1 | alarm rate |",
               "|---|---|---|---|---|---|---|---|---|"]
        for h in H:
            for name in ("snapshot_xgb", "history_xgb", "gru"):
                b = base[(base.subset == subset) & (base.model == name) & (base.H == h)]
                if len(b):
                    r = b.iloc[0]
                    md.append(f"| {h:g} | {LABEL[name]} | original | {r.prevalence:.4f} | {fmt(r, 'pr_auc')} | "
                              f"{fmt(r, 'precision')} | {fmt(r, 'recall')} | {fmt(r, 'f1')} | – |")
                for v in ("A_rethreshold", "B_pre_trained"):
                    g = summ[(summ.variant == v) & (summ.model == name) & (summ.H == h) & (summ.subset == subset)]
                    if len(g):
                        r = g.iloc[0]
                        md.append(f"| {h:g} | {LABEL[name]} | {vname[v]} | {r.prevalence:.4f} | {fmt(r, 'pr_auc')} | "
                                  f"{fmt(r, 'precision')} | {fmt(r, 'recall')} | {fmt(r, 'f1')} | {fmt(r, 'alarm_rate')} |")
        md.append("")
    lead = summ[summ.subset.str.startswith("lead_pre_")]
    md += [f"## Recall on pre-T310 snapshots by time to failure (H = {max(H):g} s, history XGBoost)", "",
           "| time to failure (s) | " + " | ".join(vname.values()) + " | n |", "|---|---|---|---|"]
    for sub in sorted(lead.subset.unique(), key=lambda v: float(v.rsplit("_", 1)[1].split("-")[0])):
        g = lead[(lead.subset == sub) & (lead.model == "history_xgb") & (lead.H == max(H))].set_index("variant")
        if len(g):
            md.append(f"| {sub.rsplit('_', 1)[1]} | " + " | ".join(
                f"{g.loc[v, 'recall']:.3f}" if v in g.index else "" for v in vname) + f" | {int(g['n'].iloc[0])} |")
    (out / "pre_t310.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

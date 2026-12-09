"""Export the Phase 2 weighted-CE GRU as Phase 3's differentiable predictor.

  python scripts/phase3_export_torch_predictor.py [--run results/phase2_v2/cache/seq_runs/wce_gru_s0.pt]

Loads the trained GRU (weights + training-split normaliser), fits the bias + temperature calibration on that
run's validation logits (as Phase 2 did), writes models/phase3_torch_predictor/{model.pt, predictor.json} and
checks the round trip: raw Phase 2 test windows through controller.predictors.TorchPredictor.prepare() must
reproduce the logits Phase 2 stored for them. Also reports the calibrated test cost (expected-cost decision).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

import controller  # noqa: F401
from controller.config import load_phase3_config
from controller.predictors import CLASSES, TorchPredictor
from controller.simpath import ROOT
from phase2.calibration import bayes_decision, fit
from phase2.data import load_phase2_config, load_raw, load_windows, select_samples
from phase2.metrics import cost_matrix


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p3 = load_phase3_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(p3.predictors.torch.source_run))
    ap.add_argument("--out", default=str(p3.predictors.torch.path))
    ap.add_argument("--phase2-config", default="config/phase2_v2.yaml")
    ap.add_argument("--check", type=int, default=2000, help="test samples for the round-trip check")
    a = ap.parse_args()
    cfg = load_phase2_config(ROOT / a.phase2_config)
    assert list(cfg.data.classes) == CLASSES
    run = ROOT / a.run
    d = torch.load(run, map_location="cpu", weights_only=False)
    z = np.load(run.with_suffix(".npz"), allow_pickle=False)
    meta = json.loads(str(z["meta"]))

    s, _ = select_samples(load_raw(cfg), cfg)
    y = s.y.to_numpy()
    cal = fit(str(p3.predictors.torch.calibration), z["val_logits"], y[z["val_idx"]])
    sc = cfg.sequence
    spec = {"state_dict": d["state_dict"], "normalizer": d["normalizer"], "arch": d["arch"], "d_in": d["d_in"],
            "d_ctx": d["d_ctx"], "calibration": cal.to_dict(), "window_s": float(sc.window_s),
            "downsample": int(sc.downsample), "n_cells": int(sc.n_cells), "sequence_cfg": sc.to_dict(),
            "classes": CLASSES, "source_run": a.run, "phase2_meta": meta}
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.save(spec, out / "model.pt")

    # round trip on raw test windows (target moved to column 1 by the Phase 2 rule, as at a Phase 3 decision)
    from phase2.seq import reorder_cells
    pred = TorchPredictor.load(a.out)
    it = z["test_idx"][: a.check]
    st = s.iloc[it]
    W, C = load_windows(st, dtype=np.float16)
    T = int(round(float(sc.window_s) / 0.01))
    Xr, present = reorder_cells(W[:, -T:], C, st.target.to_numpy(), int(sc.n_cells))
    ctx = []
    for (_, r), pr in zip(st.iterrows(), present):
        c = {"mechanism": r.mechanism, "target_col": 1 if pr else -1, "speed_kmh": r.speed_kmh,
             "heading_rad": r.heading_rad}
        c.update({k: r[k] for k in st.columns if k.startswith("p_")})
        ctx.append(c)
    x, cx = pred.prepare(Xr, ctx)
    with torch.no_grad():
        zl = pred.logits(x, cx).numpy()
    diff = float(np.abs(zl - z["test_logits"][: a.check]).max())
    cost = cost_matrix(cfg, CLASSES)
    pt = cal(z["test_logits"])
    yt = y[z["test_idx"]]
    test_cost = float(cost[yt, bayes_decision(pt, cost)].mean())
    info = {"source_run": a.run, "arch": d["arch"], "calibration": cal.to_dict(), "phase2_seed": meta["seed"],
            "val_macro_f1_uncalibrated": meta["val_macro_f1"], "test_cost_decide": test_cost,
            "roundtrip_max_abs_logit_diff": diff, "roundtrip_samples": int(len(it)),
            "n_params": int(sum(p.numel() for p in pred.parameters()))}
    (out / "predictor.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    assert diff < 1e-3, f"round trip failed: max |logit diff| {diff}"


if __name__ == "__main__":
    main()

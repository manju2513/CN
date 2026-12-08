"""Phase 2, milestone 3: sequence models (GRU, LSTM, TCN, Transformer) on the raw window.

  python scripts/phase2_sequence.py --archs gru lstm tcn transformer          # class-weighted CE
  python scripts/phase2_sequence.py --archs gru --loss focal --tag focal       # imbalance comparison
  python scripts/phase2_sequence.py --archs gru --window 0.5 --lr 0.001 --tag w0.5          # ablation (M4)
  python scripts/phase2_sequence.py --archs gru --gen density --lr 0.001 --tag gen_density  # generalisation

Seed 0 trains one model per learning rate in `sequence.lr_grid` and keeps the best on validation
macro-F1; seeds 1..4 reuse that learning rate. Every run is saved to results/phase2/cache/seq_runs/
(validation + test logits, training curve, weights) and skipped if it already exists, so the script can
be restarted.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from hosim.config import Cfg, deep_merge

from phase2.data import ROOT, load_phase2_config, load_raw, load_windows, select_samples
from phase2.seq import (Normalizer, build_model, context_frame, n_params, pool, predict_logits, reorder_cells,
                        train)
from phase2.splits import generalization_splits, main_split


def prepare(cfg):
    sc = cfg.sequence
    s, _ = select_samples(load_raw(cfg), cfg)
    W, C = load_windows(s, dtype=np.float16)
    T = int(round(float(sc.window_s) / 0.01))
    X, present = reorder_cells(W[:, -T:], C, s.target.to_numpy(), int(sc.n_cells))
    del W
    return s, pool(X, int(sc.downsample)), present, context_frame(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=["gru", "lstm", "tcn", "transformer"])
    ap.add_argument("--loss", default=None)
    ap.add_argument("--tag", default="wce")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--window", type=float, default=None, help="window length in s (default sequence.window_s)")
    ap.add_argument("--lr", type=float, default=None, help="fixed learning rate (skips the lr search)")
    ap.add_argument("--gen", default=None, help="generalisation split name instead of the main split")
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 5 %% of the training rows")
    a = ap.parse_args()
    ov = {"sequence": {"max_epochs": 1, "lr_grid": [0.002]}} if a.smoke else {}
    if a.window is not None:
        ov = deep_merge(ov, {"sequence": {"window_s": a.window}})
    cfg = load_phase2_config(a.config, overrides=ov or None)
    sc = cfg.sequence
    loss = a.loss or sc.loss
    torch.set_num_threads(int(sc.threads))
    runs_dir = ROOT / cfg.output_dir / "cache" / "seq_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.seeds if a.seeds is not None else int(cfg.metrics.n_seeds)))
    k = len(cfg.data.classes)

    t0 = time.time()
    s, X, present, ctx = prepare(cfg)
    y = s.y.to_numpy()
    print(f"data ready {time.time() - t0:.0f} s: X {X.shape}")

    for arch in a.archs:
        lr_file = runs_dir / f"{a.tag}_{arch}_lr.json"
        for seed in seeds:
            out = runs_dir / f"{a.tag}_{arch}_s{seed}.npz"
            if out.exists():
                print(f"skip {out.name}")
                continue
            sp = main_split(s, cfg, seed)
            sp = (generalization_splits(s, cfg, sp)[a.gen] if a.gen else sp).to_numpy()
            tr, va, te = sp == "train", sp == "val", sp == "test"
            if a.smoke:
                tr = tr & (np.random.default_rng(seed).random(len(tr)) < 0.05)
            nm = Normalizer.fit(X[tr], ctx[tr])
            Xs, Cs = nm.seq(X, present), nm.ctx(ctx)
            if a.lr is not None:
                lrs = [a.lr]
            elif seed == seeds[0] and not lr_file.exists():
                lrs = [float(v) for v in sc.lr_grid]
            else:
                lrs = [json.loads(lr_file.read_text())["lr"]]
            best = None
            for lr in lrs:
                torch.manual_seed(seed)
                model = build_model(arch, Xs.shape[2], Cs.shape[1], k, sc)
                print(f"{a.tag} {arch} seed {seed} lr {lr} ({n_params(model)} params)")
                c = Cfg(deep_merge(cfg.to_dict(), {"sequence": {"lr": lr}})).sequence
                t = time.time()
                model, hist, f1 = train(model, Xs[tr], Cs[tr], y[tr], Xs[va], Cs[va], y[va], c, loss, seed)
                if best is None or f1 > best[2]:
                    best = (lr, model, f1, hist, time.time() - t)
            lr, model, f1, hist, train_s = best
            if len(lrs) > 1:
                lr_file.write_text(json.dumps({"lr": lr, "val_macro_f1": f1}))
            # single-sample CPU latency (model only; inputs prepared)
            idx = np.flatnonzero(te)[: int(cfg.models.inference_timing_samples)]
            model.eval()
            lat = []
            with torch.no_grad():
                for i in idx:
                    t = time.perf_counter()
                    model(torch.from_numpy(Xs[i:i + 1]), torch.from_numpy(Cs[i:i + 1]))
                    lat.append(time.perf_counter() - t)
            np.savez_compressed(out, val_logits=predict_logits(model, Xs[va], Cs[va]),
                                test_logits=predict_logits(model, Xs[te], Cs[te]),
                                val_idx=np.flatnonzero(va), test_idx=np.flatnonzero(te),
                                history=hist.to_numpy(), history_cols=np.array(hist.columns),
                                meta=json.dumps({"arch": arch, "seed": seed, "lr": lr, "loss": loss,
                                                 "val_macro_f1": f1, "train_s": train_s, "params": n_params(model),
                                                 "latency_ms_single": float(np.median(lat) * 1000),
                                                 "window_s": float(sc.window_s), "split": a.gen or "main"}))
            torch.save({"state_dict": model.state_dict(), "normalizer": nm.to_dict(), "arch": arch,
                        "d_in": Xs.shape[2], "d_ctx": Cs.shape[1]}, runs_dir / f"{a.tag}_{arch}_s{seed}.pt")
            print(f"  -> val macro-F1 {f1:.4f}, {train_s:.0f} s ({time.time() - t0:.0f} s total)")


if __name__ == "__main__":
    main()

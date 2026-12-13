"""Phase 4 training entry point (config/phase4.yaml).

  --step predictor   milestone 1: out-of-fold XGBoost teacher, MLP predictor with / without distillation for each
                     Phase 2 seed, scored against the reference XGBoost with Phase 2's metric code; acceptance check.
                     Outputs: results/phase4/m1/predictor/ (cached per seed; reruns skip finished work).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from joint.config import load_phase4_config  # noqa: E402


def log_to(path: pathlib.Path):
    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def step_predictor(p4, seeds: list[int], log) -> None:
    from phase2.calibration import fit, to_logits
    from phase2.metrics import cost_matrix, summarize
    from phase2.splits import group_keys, main_split
    from joint import predictor as jp
    pc = p4.predictor
    out = ROOT / p4.output_dir / "m1" / "predictor"
    out.mkdir(parents=True, exist_ok=True)
    s, X, y, classes, p2 = jp.load_task_a(p4)
    cost, nb = cost_matrix(p2, classes), int(p2.ece_bins)
    params = json.loads((ROOT / p2.output_dir / "m2" / "tuned_hyperparameters.json").read_text())["history_xgb"]["params"]
    groups = group_keys(s, p2.split.group_by).to_numpy()
    rows = []
    for seed in seeds:
        sp = main_split(s, p2, seed).to_numpy()
        tr, va, te = (np.flatnonzero(sp == k) for k in ("train", "val", "test"))
        ref = np.load(ROOT / str(pc.reference_runs).format(seed=seed))
        assert (ref["val_idx"] == va).all() and (ref["test_idx"] == te).all(), "split differs from the reference run"
        zv_ref, zt_ref = to_logits(ref["val_proba"]), to_logits(ref["test_proba"])
        rows.append({"model": "xgb_reference", "seed": seed, **jp.score(zv_ref, zt_ref, y[va], y[te], classes, cost, nb)})
        # teacher: out-of-fold probabilities on the train rows, calibrated like the reference
        tf = out / f"teacher_s{seed}.npz"
        if not tf.exists():
            log(f"seed {seed}: out-of-fold teacher ({int(pc.teacher.oof_folds)} folds)")
            np.savez_compressed(tf, train_idx=tr, oof_proba=jp.oof_teacher(X, y, groups, sp, p2, params,
                                int(pc.teacher.oof_folds), seed, log))
        t = np.load(tf)
        assert (t["train_idx"] == tr).all()
        P = fit(str(pc.teacher.calibration), zv_ref, y[va])(to_logits(t["oof_proba"]))
        rows.append({"model": "xgb_oof_teacher_train_rows", "seed": seed,
                     "train_acc_vs_labels": float((P.argmax(1) == y[tr]).mean())})
        sc = jp.FeatureScaler(float(pc.scaler.std_floor), float(pc.scaler.clip_sigma)).fit(X.iloc[tr].to_numpy(float))
        Xtr, Xva, Xte = (sc.transform(X.iloc[i].to_numpy(float)) for i in (tr, va, te))
        for name, v in pc.variants.items():
            f = out / f"{name}_s{seed}.pt"
            if not f.exists():
                log(f"seed {seed}: {name}")
                t0 = time.time()
                model, hist = jp.train_mlp(Xtr, y[tr], P, Xva, y[va], pc, float(v.alpha), seed, log)
                zv, zt = jp.predict_logits(model, Xva), jp.predict_logits(model, Xte)
                torch.save({"state_dict": model.state_dict(), "scaler": sc.to_dict(), "classes": classes,
                            "columns": list(X.columns), "hidden": list(pc.mlp.hidden), "dropout": float(pc.mlp.dropout),
                            "alpha": float(v.alpha), "seed": seed, "history": hist, "val_logits": zv, "test_logits": zt,
                            "calibration": {m: fit(m, zv, y[va]).to_dict() for m in ("temperature", "bias_temperature")},
                            "train_s": time.time() - t0, "version": p4.version.to_dict()}, f)
            d = torch.load(f, map_location="cpu", weights_only=False)
            rows.append({"model": name, "seed": seed, "epochs": len(d["history"]), "train_s": d["train_s"],
                         **jp.score(d["val_logits"], d["test_logits"], y[va], y[te], classes, cost, nb)})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    acc = pc.acceptance
    mets = list(acc.metrics) + ["macro_pr_auc", "ece_cal", "ece_temp", "nll_temp", "cost_bayes_cal", "accuracy"]
    summ = summarize(runs[runs.model != "xgb_oof_teacher_train_rows"], ["model"], mets,
                     float(p2.metrics.ci_level)).set_index("model")
    summ.to_csv(out / "summary.csv")
    ref = summ.loc["xgb_reference"]
    lines = [f"# Phase 4 M1: PyTorch predictor vs the reference XGBoost (test split, {len(seeds)} seeds)", "",
             f"Version: {p4.version.simulator}; {p4.version.predictor_data}.", "",
             "Mean ± 95 % CI over seeds. Classification metrics and PR-AUC on uncalibrated probabilities (Phase 2 "
             "procedure); ECE after calibration fitted on validation.", "",
             "| model | " + " | ".join(mets) + " |", "|---" * (len(mets) + 1) + "|"]
    for m, r in summ.iterrows():
        lines.append(f"| {m} | " + " | ".join(f"{r[c]:.3f} ± {r[c + '_ci']:.3f}" for c in mets) + " |")
    lines += ["", f"## Acceptance (rule: {acc.rule}; ECE ({acc.ece_calibration}) <= {acc.ece_max})", ""]
    for m in [k for k in summ.index if k.startswith("mlp")]:
        r = summ.loc[m]
        checks = {c: bool(r[c] >= ref[c] - ref[c + "_ci"]) for c in acc.metrics}
        ece_col = "ece_temp" if str(acc.ece_calibration) == "temperature" else "ece_cal"
        checks[f"{ece_col} <= {acc.ece_max}"] = bool(r[ece_col] <= float(acc.ece_max))
        verdict = "PASS" if all(checks.values()) else "FAIL"
        lines.append(f"- **{m}: {verdict}**; " + ", ".join(f"{c} {'ok' if v else 'FAIL'}" for c, v in checks.items()))
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("predictor step done")
    print("\n".join(lines[-len([k for k in summ.index if k.startswith('mlp')]):]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["predictor"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    p4 = load_phase4_config(a.config)
    torch.set_num_threads(int(p4.torch_threads))
    out = ROOT / p4.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "run_log.txt")
    if a.step == "predictor":
        seeds = a.seeds if a.seeds is not None else list(range(int(p4.predictor.n_seeds)))
        log(f"train_joint --step predictor seeds {seeds}")
        step_predictor(p4, seeds, log)


if __name__ == "__main__":
    main()

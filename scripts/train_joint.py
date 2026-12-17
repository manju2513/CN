"""Phase 4 training entry point (config/phase4.yaml).

  --step predictor   milestone 1: out-of-fold XGBoost teacher, MLP predictor with / without distillation for each
                     Phase 2 seed, scored against the reference XGBoost with Phase 2's metric code; acceptance check.
                     Outputs: results/phase4/m1/predictor/ (cached per seed; reruns skip finished work).
  --step two_stage   milestone 1: the two-stage reference = the Phase 3 dqn_pred agent with the frozen MLP predictor.
                     Stage A trains rounds 1..split_round into two_stage/r{split}/<mech>/seed<j> (kept: every
                     Phase 4 method starts from its checkpoint); stage B copies it and resumes to the full round
                     count in two_stage/ref/<mech>/seed<j> (identical to one uninterrupted run).
  --step m2          milestone 2 on config m2.mechs: DW predictors (regret-weighted fine-tuning with the round-15
                     controller), then the last rounds of DW and of the E2E lambda sweep (e2e.sweep_seeds) side by
                     side from the stage-A checkpoints; lambda chosen by validation cost; then the chosen lambda on
                     the remaining e2e.final_seeds. Runs in joint/<method>/<mech>/seed<j>.
  --step m3          milestone 3: ALT on config m3.alt_mechs; DW and E2E (lambda selected on LTM) on
                     m3.dw_e2e_mechs; the two-stage reference trained from round 1 with the shield on
                     (shield.train_from_scratch). Mechanisms in m3.batches, side by side within a batch.
  --step m4          milestone 4 studies (config m4, training seeds m4.seeds), in m4.batches:
                     ablations  E2E variants (lr ratio, head only, class-weighted CE) and the reference with the
                                non-distilled predictor, rounds 16-20 from the stage-A checkpoint (m4.ablation_mech);
                     cost       TOO_LATE cost variants: reference (frozen M1) and DW (cost-matrix regret) under each
                                cost, rounds 16-20 from the stage-A checkpoint; DW-cost-matrix also at the default;
                     transfer   A3-trained reference / DW fine-tuned on LTM (Phase 3 m4.transfer settings);
                     generalization  stage A (rounds 1-15) on the split's training scenarios only, then the
                                reference and DW (labelled rows of the training scenarios) from that checkpoint.
                     Runs in results/phase4/m4/runs/<study>/<name>/<mech>/seed<j>.
  --smoke            config `smoke` overrides (tiny budget, results/phase4_smoke): wiring check only.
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


def phase3_config(p4, smoke: bool = False):
    """config/phase3.yaml + the MLP predictor (kind `mlp`, frozen) + smoke overrides."""
    from controller.config import load_phase3_config
    from hosim.config import deep_merge
    pc = p4.predictor
    ov = {"predictors": {"mlp": {"path": str(pc.controller_model), "reference": str(pc.reference),
                                 "calibration": str(pc.controller_calibration), "freeze_predictor": True}},
          "output_dir": str(p4.output_dir)}
    if smoke:
        ov = deep_merge(ov, p4.smoke.phase3.to_dict())
    return load_phase3_config(ROOT / p4.phase3_config, overrides=ov)


def two_stage_acfg(p4, p3, rounds: int) -> dict:
    import copy
    a = copy.deepcopy(p3.m3.agents[str(p4.two_stage.agent)].to_dict())
    a.update(name="two_stage", predictor=str(p4.two_stage.predictor_kind), use_predictor=True, rounds=int(rounds))
    return a


def two_stage_dirs(p4, mech: str, seed: int) -> tuple[pathlib.Path, pathlib.Path]:
    base = ROOT / p4.output_dir / "two_stage"
    return base / f"r{int(p4.two_stage.split_round)}" / mech / f"seed{seed}", base / "ref" / mech / f"seed{seed}"


def step_two_stage(p4, p3, workers, log) -> None:
    import shutil
    from controller.train import train_many
    ts = p4.two_stage
    total = int(ts.get("rounds", p3.m3.agents[str(ts.agent)].rounds))
    seeds, mechs = range(int(ts.n_seeds)), list(ts.mechs)
    stage_a = [{"acfg": two_stage_acfg(p4, p3, int(ts.split_round)), "mech": m, "out_dir": two_stage_dirs(p4, m, j)[0],
                "seed": j} for m in mechs for j in seeds]
    log(f"two_stage stage A: {len(stage_a)} runs x {int(ts.split_round)} rounds")
    train_many(stage_a, p3, workers, log)
    stage_b = []
    for m in mechs:
        for j in seeds:
            a, b = two_stage_dirs(p4, m, j)
            if not (b / "ckpt.pt").exists() and not (b / "final.pt").exists():
                b.mkdir(parents=True, exist_ok=True)
                for f in a.iterdir():
                    if f.name not in ("final.pt", "curve.csv"):
                        shutil.copy2(f, b / f.name)
            stage_b.append({"acfg": two_stage_acfg(p4, p3, total), "mech": m, "out_dir": b, "seed": j})
    log(f"two_stage stage B: resume {len(stage_b)} runs to {total} rounds")
    train_many(stage_b, p3, workers, log)
    log("two_stage done")


# ------------------------------------------------------------------ milestone 2: DW and E2E
def joint_dir(p4, method: str, mech: str, seed: int) -> pathlib.Path:
    return ROOT / p4.output_dir / str(p4.joint.methods_dir) / method / mech / f"seed{seed}"


def e2e_name(lam: float) -> str:
    return f"e2e_lam{lam:g}"


def start_from_split(p4, mech: str, seed: int, out: pathlib.Path) -> None:
    """Copy the stage-A checkpoint (agent, optimiser, replay, RNG, curve) into a joint run's directory."""
    import shutil
    if (out / "ckpt.pt").exists() or (out / "final.pt").exists():
        return
    src = two_stage_dirs(p4, mech, seed)[0]
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("final.pt", "curve.csv"):
            shutil.copy2(f, out / f.name)


def e2e_mcfg(p4, lam: float) -> dict:
    e = p4.e2e
    return {"method": "e2e", "trainable": True, "lam": float(lam), "lr_ratio": float(e.lr_ratio),
            "unfreeze": str(e.unfreeze), "ce_class_weight": str(e.ce_class_weight), "ce_batch": int(e.ce_batch),
            "grad_clip": float(e.grad_clip), "feature_dtype": str(p4.joint.feature_store_dtype)}


def select_lambda(p4, mech: str, log) -> float:
    e = p4.e2e
    k = int(e.select_last_validations)
    rows = []
    for lam in e.lambdas:
        for j in e.sweep_seeds:
            c = pd.read_csv(joint_dir(p4, e2e_name(float(lam)), mech, int(j)) / "curve.csv")
            v = c.val_cost.dropna().to_numpy()[-k:]
            rows.append({"mech": mech, "lam": float(lam), "seed": int(j), "val_cost_last": float(v.mean())})
    df = pd.DataFrame(rows)
    out = ROOT / p4.output_dir / "m2"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"lambda_selection_{mech}.csv"
    df.to_csv(f, index=False)
    m = df.groupby("lam").val_cost_last.mean()
    best = float(m.idxmin())
    log(f"{mech}: validation cost by lambda " + ", ".join(f"{l:g}: {v:.3f}" for l, v in m.items()) + f" -> {best:g}")
    return best


def step_m2(p4, p3, workers, log) -> None:
    from controller.actions import ActionSpace
    from joint.data import load_label_data
    from joint.dw import make_dw_predictor
    from joint.predictor import FeatureScaler
    from joint.trainer import joint_train_many
    total = int(p4.two_stage.get("rounds", p3.m3.agents[str(p4.two_stage.agent)].rounds))
    acfg = two_stage_acfg(p4, p3, total)
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    scaler = FeatureScaler.from_dict(base["scaler"])
    runs = []
    labels = {}
    for mech in p4.m2.mechs:
        labels[mech] = load_label_data(p4, scaler, mech if str(p4.joint.label_rows) == "mechanism" else None)
        log(f"{mech}: labelled rows train {len(labels[mech].train.y)}, val {len(labels[mech].val.y)}, "
            f"test {len(labels[mech].test.y)}")
        for j in range(int(p4.dw.n_seeds)):
            out = joint_dir(p4, "dw", mech, j)
            out.mkdir(parents=True, exist_ok=True)
            pf = out / "dw_predictor.pt"
            if not pf.exists():
                r15 = torch.load(two_stage_dirs(p4, mech, j)[0] / "ckpt.pt", map_location="cpu", weights_only=False)
                torch.save(make_dw_predictor(p4, base, labels[mech], r15, ActionSpace(p3, mech), j, log), pf)
            start_from_split(p4, mech, j, out)
            dwp = torch.load(pf, map_location="cpu", weights_only=False)
            runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j, "base_pred": dwp,
                         "mcfg": {"method": "dw", "trainable": False}})
        for lam in p4.e2e.lambdas:
            for j in p4.e2e.sweep_seeds:
                out = joint_dir(p4, e2e_name(float(lam)), mech, int(j))
                start_from_split(p4, mech, int(j), out)
                runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": int(j), "base_pred": base,
                             "mcfg": e2e_mcfg(p4, float(lam)), "labels": labels[mech]})
    log(f"m2: {len(runs)} runs (DW + E2E sweep), rounds {int(p4.two_stage.split_round) + 1}..{total}")
    joint_train_many(runs, p3, workers, log)
    final = []
    for mech in p4.m2.mechs:
        lam = select_lambda(p4, mech, log)
        for j in p4.e2e.final_seeds:
            if int(j) in [int(s) for s in p4.e2e.sweep_seeds]:
                continue
            out = joint_dir(p4, e2e_name(lam), mech, int(j))
            start_from_split(p4, mech, int(j), out)
            final.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": int(j), "base_pred": base,
                          "mcfg": e2e_mcfg(p4, lam), "labels": labels[mech]})
    if final:
        log(f"m2: chosen lambda on the remaining seeds: {len(final)} runs")
        joint_train_many(final, p3, workers, log)
    log("m2 done")


# ------------------------------------------------------------------ milestone 3: ALT, CHO / A3, shield training
def alt_mcfg(p4) -> dict:
    a = p4.alt
    return {"method": "alt", "trainable": False, "predictor_steps": a.predictor_steps, "batch": int(a.batch),
            "lr_ratio": float(a.lr_ratio), "regret": str(a.regret), "weight_kappa": float(a.weight_kappa),
            "distill_alpha": float(a.distill_alpha), "grad_clip": float(a.grad_clip),
            "calibration": str(a.calibration), "refresh_replay": bool(a.refresh_replay),
            "rows_max_candidates": int(p4.joint.rows_max_candidates),
            "feature_dtype": str(p4.joint.feature_store_dtype)}


def m3_lambda(p4) -> float:
    """The E2E lambda chosen on the LTM sweep (milestone 2, results/phase4/m2/lambda_selection_<mech>.csv)."""
    f = ROOT / p4.output_dir / "m2" / f"lambda_selection_{p4.m3.e2e_lambda_from}.csv"
    if f.exists():
        return float(pd.read_csv(f).groupby("lam").val_cost_last.mean().idxmin())
    return float(p4.e2e.lambdas[0])          # smoke: no sweep file


def shield_spec(p4, mech: str, P_val: np.ndarray, y_val: np.ndarray, rate: float | None = None) -> dict:
    from joint.shield import fit_thresholds
    r = float(p4.shield.false_block_rate if rate is None else rate)
    return {"thresholds": fit_thresholds(P_val, y_val, r), "timing_params": list(p4.shield.timing_params[mech])}


def val_probs(pred_dict: dict, data, cal_name: str) -> np.ndarray:
    """Calibrated probabilities (as the controller sees them) of a predictor file on the validation rows."""
    from joint.dw import calibrated_probs
    from joint.predictor import MLPPredictor
    m = MLPPredictor(len(pred_dict["columns"]), list(pred_dict["hidden"]), len(pred_dict["classes"]),
                     float(pred_dict["dropout"]))
    m.load_state_dict(pred_dict["state_dict"])
    return calibrated_probs(m, data.val.X, pred_dict["calibration"][cal_name]).numpy()


def step_m3(p4, p3, workers, log) -> None:
    from controller.actions import ActionSpace
    from controller.train import get_normalizer
    from joint.data import load_label_data
    from joint.dw import make_dw_predictor
    from joint.predictor import FeatureScaler
    from joint.trainer import joint_train_many
    m3 = p4.m3
    total = int(p4.two_stage.get("rounds", p3.m3.agents[str(p4.two_stage.agent)].rounds))
    acfg = two_stage_acfg(p4, p3, total)
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    scaler = FeatureScaler.from_dict(base["scaler"])
    lam = m3_lambda(p4)
    log(f"m3: E2E lambda {lam:g} (selected on {p4.m3.e2e_lambda_from})")
    seeds = [int(j) for j in m3.seeds]
    batches = [list(b) for b in m3.batches]
    sh = p4.shield.train_from_scratch
    for bi, mechs in enumerate(batches):
        runs = []
        for mech in mechs:
            lab = load_label_data(p4, scaler, mech if str(p4.joint.label_rows) == "mechanism" else None)
            log(f"{mech}: labelled rows train {len(lab.train.y)}, val {len(lab.val.y)}, test {len(lab.test.y)}")
            if mech in list(m3.dw_e2e_mechs):
                for j in seeds:
                    out = joint_dir(p4, "dw", mech, j)
                    out.mkdir(parents=True, exist_ok=True)
                    pf = out / "dw_predictor.pt"
                    if not pf.exists():
                        r15 = torch.load(two_stage_dirs(p4, mech, j)[0] / "ckpt.pt", map_location="cpu",
                                         weights_only=False)
                        torch.save(make_dw_predictor(p4, base, lab, r15, ActionSpace(p3, mech), j, log), pf)
                    start_from_split(p4, mech, j, out)
                    runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j,
                                 "base_pred": torch.load(pf, map_location="cpu", weights_only=False),
                                 "mcfg": {"method": "dw", "trainable": False}})
                    out = joint_dir(p4, e2e_name(lam), mech, j)
                    start_from_split(p4, mech, j, out)
                    runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j, "base_pred": base,
                                 "mcfg": e2e_mcfg(p4, lam), "labels": lab})
            if mech in list(m3.alt_mechs):
                for j in seeds:
                    out = joint_dir(p4, "alt", mech, j)
                    start_from_split(p4, mech, j, out)
                    runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j, "base_pred": base,
                                 "mcfg": alt_mcfg(p4), "labels": lab})
        if bi == len(batches) - 1:              # shield on from round 1 (two-stage reference, frozen M1 predictor)
            for mech in sh.mechs:
                lab = load_label_data(p4, scaler, mech if str(p4.joint.label_rows) == "mechanism" else None)
                spec = shield_spec(p4, mech, val_probs(base, lab, str(p4.predictor.controller_calibration)), lab.val.y)
                log(f"{mech}: shield thresholds (false-block rate {spec['thresholds']['false_block_rate']}): "
                    f"late {spec['thresholds']['theta_late']:.3f}, early {spec['thresholds']['theta_early']:.3f}")
                norm = get_normalizer(acfg, p3, mech, workers)
                for j in [int(x) for x in sh.seeds]:
                    out = joint_dir(p4, str(sh.method_name), mech, j)
                    runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j, "base_pred": base,
                                 "mcfg": {"method": "shield_train", "trainable": False, "shield": spec},
                                 "norm": norm})
        log(f"m3 batch {bi + 1}/{len(batches)} ({', '.join(mechs)}): {len(runs)} runs")
        joint_train_many(runs, p3, workers, log)
    log("m3 done")


# ------------------------------------------------------------------ milestone 4: ablations, cost, transfer, generalisation
def m4_dir(p4, study: str, name: str, mech: str, seed: int) -> pathlib.Path:
    return ROOT / p4.output_dir / "m4" / "runs" / study / name / mech / f"seed{seed}"


def copy_start(src: pathlib.Path, out: pathlib.Path) -> None:
    """Copy a round-15 checkpoint (agent, optimiser, replay, RNG) into a new run directory (once)."""
    import shutil
    if (out / "ckpt.pt").exists() or (out / "final.pt").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("final.pt", "curve.csv"):
            shutil.copy2(f, out / f.name)


def cost_variant(p4, p3, cost: float):
    """(phase-3 config, Phase 2 cost matrix) with the TOO_LATE cost set to `cost`."""
    from hosim.config import Cfg, deep_merge
    c = p4.m4.cost
    p3c = Cfg(deep_merge(p3.to_dict(), {"reward": {"outcome_cost": {str(l): float(cost) for l in c.outcome_labels}}}))
    return p3c


def cost_matrix_variant(C: np.ndarray, classes: list[str], p4, cost: float) -> np.ndarray:
    c = p4.m4.cost
    C = np.array(C, dtype=float, copy=True)
    i = classes.index(str(c.matrix_row))
    for col in c.matrix_cols:
        C[i, classes.index(str(col))] = float(cost)
    return C


def default_too_late_cost(p3, p4) -> float:
    return float(p3.reward.outcome_cost[str(p4.m4.cost.outcome_labels[0])])


def m4_runs(p4, p3, study: str, workers, log, base: dict, scaler, acfg: dict) -> list[dict]:
    import copy
    import dataclasses
    from hosim.config import Cfg, deep_merge
    from controller.actions import ActionSpace
    from controller.train import transfer_normalizer
    from joint.data import load_label_data
    from joint.dw import make_dw_predictor
    m4 = p4.m4
    seeds = [int(j) for j in m4.seeds]
    runs = []
    frozen = {"method": "frozen", "trainable": False}

    def labels(mech, **kw):
        return load_label_data(p4, scaler, mech if str(p4.joint.label_rows) == "mechanism" else None, **kw)

    if study == "ablations":
        mech = str(m4.ablation_mech)
        lab = labels(mech)
        lam = m3_lambda(p4)
        for name, v in m4.ablations.items():
            v = v.to_dict()
            for j in seeds:
                out = m4_dir(p4, study, name, mech, j)
                copy_start(two_stage_dirs(p4, mech, j)[0], out)
                if v["base"] == "e2e":
                    mc = {**e2e_mcfg(p4, lam), **{k: x for k, x in v.items() if k != "base"}}
                    runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j, "base_pred": base,
                                 "mcfg": mc, "labels": lab})
                else:
                    bp = torch.load(ROOT / v["predictor"], map_location="cpu", weights_only=False)
                    runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j, "base_pred": bp, "mcfg": frozen})
    elif study == "cost":
        c = m4.cost
        mech = str(c.mech)
        lab = labels(mech)
        p4cm = Cfg(deep_merge(p4.to_dict(), {"dw": {"regret": str(c.dw_regret)}}))
        dflt = default_too_late_cost(p3, p4)
        for cost in [dflt] + [float(x) for x in c.too_late_costs]:
            p3c = cost_variant(p4, p3, cost)
            labc = dataclasses.replace(lab, cost=cost_matrix_variant(lab.cost, lab.classes, p4, cost))
            tag = f"tl{cost:g}"
            for j in seeds:
                r15 = two_stage_dirs(p4, mech, j)[0]
                if cost != dflt:            # default-cost reference: two_stage/ref (M1)
                    out = m4_dir(p4, study, f"ref_{tag}", mech, j)
                    copy_start(r15, out)
                    runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j, "base_pred": base,
                                 "mcfg": frozen, "p3": p3c})
                out = m4_dir(p4, study, f"dwcm_{tag}", mech, j)
                out.mkdir(parents=True, exist_ok=True)
                pf = out / "dw_predictor.pt"
                if not pf.exists():
                    ck = torch.load(r15 / "ckpt.pt", map_location="cpu", weights_only=False)
                    torch.save(make_dw_predictor(p4cm, base, labc, ck, ActionSpace(p3c, mech), j, log), pf)
                copy_start(r15, out)
                runs.append({"acfg": acfg, "mech": mech, "out_dir": out, "seed": j,
                             "base_pred": torch.load(pf, map_location="cpu", weights_only=False),
                             "mcfg": {"method": "dw", "trainable": False}, "p3": p3c})
    elif study == "transfer":
        t = m4.transfer
        for meth in t.methods:
            for j in seeds:
                src_dir = two_stage_dirs(p4, str(t["from"]), j)[1] if meth == "ref" else joint_dir(p4, "dw", str(t["from"]), j)
                src = src_dir / "final.pt"
                a = {**copy.deepcopy(acfg), "rounds": int(t.finetune_rounds), "eps_round_offset": int(t.eps_round_offset),
                     "init_from": str(src.relative_to(ROOT))}
                d = torch.load(src, map_location="cpu", weights_only=False)
                bp = base if meth == "ref" else torch.load(src_dir / "predictor.pt", map_location="cpu", weights_only=False)
                out = m4_dir(p4, study, f"{meth}_ft", str(t.to), j)
                runs.append({"acfg": a, "mech": str(t.to), "out_dir": out, "seed": j, "base_pred": bp, "mcfg": frozen,
                             "norm": transfer_normalizer(a, d["normalizer"], p3, str(t.to), workers)})
    elif study == "generalization":
        g = m4.generalization
        mech = str(g.mech)
        for split, sv in g.splits.items():
            sv = sv.to_dict()
            lab = labels(mech, speeds=sv.get("speeds"), isds=sv.get("isds"))
            log(f"generalization {split}: DW labelled rows train {len(lab.train.y)}, val {len(lab.val.y)}")
            for j in seeds:
                r15 = ROOT / p4.output_dir / "m4" / "runs" / study / split / "r15" / mech / f"seed{j}"
                for meth in g.methods:
                    out = m4_dir(p4, study, f"{split}/{meth}", mech, j)
                    copy_start(r15, out)
                    if meth == "ref":
                        runs.append({"acfg": gen_acfg(p4, p3, split, int(acfg["rounds"])), "mech": mech, "out_dir": out,
                                     "seed": j, "base_pred": base, "mcfg": frozen})
                    else:
                        pf = out / "dw_predictor.pt"
                        if not pf.exists():
                            ck = torch.load(r15 / "ckpt.pt", map_location="cpu", weights_only=False)
                            torch.save(make_dw_predictor(p4, base, lab, ck, ActionSpace(p3, mech), j, log), pf)
                        runs.append({"acfg": gen_acfg(p4, p3, split, int(acfg["rounds"])), "mech": mech, "out_dir": out,
                                     "seed": j, "base_pred": torch.load(pf, map_location="cpu", weights_only=False),
                                     "mcfg": {"method": "dw", "trainable": False}})
    return runs


def gen_scenarios(p4, p3, split: str) -> list[str]:
    from controller.evaluate import scenarios
    sv = p4.m4.generalization.splits[split].to_dict()
    sp, isd = sv.get("speeds"), sv.get("isds")
    return [s["name"] for s in scenarios(p3) if (sp is None or s["speed_kmh"] in [float(v) for v in sp])
            and (isd is None or s["isd_m"] in [float(v) for v in isd])]


def gen_acfg(p4, p3, split: str, rounds: int) -> dict:
    return {**two_stage_acfg(p4, p3, rounds), "train_scenarios": gen_scenarios(p4, p3, split)}


def step_m4_gen_stage_a(p4, p3, workers, log) -> None:
    """Generalisation stage A: rounds 1..split_round on the split's training scenarios (Phase 3 trainer)."""
    from controller.train import train_many
    g = p4.m4.generalization
    mech = str(g.mech)
    runs = []
    for split in g.splits.keys():
        log(f"generalization {split}: training scenarios {gen_scenarios(p4, p3, split)}")
        for j in [int(x) for x in p4.m4.seeds]:
            runs.append({"acfg": gen_acfg(p4, p3, split, int(p4.two_stage.split_round)), "mech": mech, "seed": j,
                         "out_dir": ROOT / p4.output_dir / "m4" / "runs" / "generalization" / split / "r15" / mech / f"seed{j}"})
    log(f"m4 generalization stage A: {len(runs)} runs x {int(p4.two_stage.split_round)} rounds")
    train_many(runs, p3, workers, log)


def step_m4(p4, p3, workers, log, only: list[str] | None = None) -> None:
    from joint.predictor import FeatureScaler
    from joint.trainer import joint_train_many
    total = int(p4.two_stage.get("rounds", p3.m3.agents[str(p4.two_stage.agent)].rounds))
    acfg = two_stage_acfg(p4, p3, total)
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    scaler = FeatureScaler.from_dict(base["scaler"])
    for bi, studies in enumerate(p4.m4.batches):
        studies = [s for s in studies if only is None or s in only]
        if not studies:
            continue
        if "generalization" in studies:
            step_m4_gen_stage_a(p4, p3, workers, log)
        runs = [r for s in studies for r in m4_runs(p4, p3, s, workers, log, base, scaler, acfg)]
        log(f"m4 batch {bi + 1} ({', '.join(studies)}): {len(runs)} runs")
        joint_train_many(runs, p3, workers, log)
    log("m4 training done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["predictor", "two_stage", "m2", "m3", "m4"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--studies", nargs="*", default=None, help="m4: run only these studies")
    a = ap.parse_args()
    p4 = load_phase4_config(a.config)
    if a.smoke:
        from hosim.config import Cfg, deep_merge
        p4 = Cfg(deep_merge(p4.to_dict(), {k: v for k, v in p4.smoke.to_dict().items() if k != "phase3"}))
    torch.set_num_threads(int(p4.torch_threads))
    out = ROOT / p4.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "run_log.txt")
    if a.step == "predictor":
        seeds = a.seeds if a.seeds is not None else list(range(int(p4.predictor.n_seeds)))
        log(f"train_joint --step predictor seeds {seeds}")
        step_predictor(p4, seeds, log)
    elif a.step == "two_stage":
        log(f"train_joint --step two_stage smoke {a.smoke}")
        step_two_stage(p4, phase3_config(p4, a.smoke), a.workers, log)
    elif a.step == "m2":
        log(f"train_joint --step m2 smoke {a.smoke}")
        step_m2(p4, phase3_config(p4, a.smoke), a.workers, log)
    elif a.step == "m3":
        log(f"train_joint --step m3 smoke {a.smoke}")
        step_m3(p4, phase3_config(p4, a.smoke), a.workers, log)
    elif a.step == "m4":
        log(f"train_joint --step m4 smoke {a.smoke} studies {a.studies}")
        step_m4(p4, phase3_config(p4, a.smoke), a.workers, log, a.studies)


if __name__ == "__main__":
    main()

"""Labelled rows for the joint methods' predictor losses: the Phase 2 Task A rows of the controller predictor's
split (config joint.label_split_seed), scaled with the controller predictor's own scaler."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from controller.simpath import ROOT


@dataclass
class Rows:
    X: np.ndarray            # scaled predictor inputs (n, 181) float32
    F: pd.DataFrame          # raw predictor features (for controller states)
    y: np.ndarray            # class index
    idx: np.ndarray          # row index in the Phase 2 sample table


@dataclass
class LabelData:
    train: Rows
    val: Rows
    test: Rows
    teacher: np.ndarray      # calibrated out-of-fold XGBoost probabilities of the train rows (M1 distillation)
    classes: list
    cost: np.ndarray         # Phase 2 cost matrix C[true, predicted]
    ece_bins: int


def load_label_data(p4, scaler, mech: str | None, speeds=None, isds=None) -> LabelData:
    """mech: keep that mechanism's rows only (config joint.label_rows = mechanism); None = all rows.
    speeds / isds: keep rows of these speeds (km/h) / inter-site distances (m) only (M4 generalisation)."""
    from phase2.calibration import fit, to_logits
    from phase2.metrics import cost_matrix
    from phase2.splits import main_split
    from joint.predictor import load_task_a
    s, X, y, classes, p2 = load_task_a(p4)
    seed = int(p4.joint.label_split_seed)
    sp = main_split(s, p2, seed).to_numpy()
    keep = np.ones(len(s), bool) if mech is None else (s.mechanism.to_numpy() == mech)
    if speeds is not None:
        keep &= s.speed_kmh.isin([float(v) for v in speeds]).to_numpy()
    if isds is not None:
        keep &= s.isd_m.isin([float(v) for v in isds]).to_numpy()
    ref = np.load(ROOT / str(p4.predictor.reference_runs).format(seed=seed))
    t = np.load((ROOT / p4.predictor.controller_model).parent / f"teacher_s{seed}.npz")   # the M1 teacher
    tr_all, va_all = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val")
    assert (t["train_idx"] == tr_all).all() and (ref["val_idx"] == va_all).all()
    P_all = fit(str(p4.predictor.teacher.calibration), to_logits(ref["val_proba"]), y[va_all])(to_logits(t["oof_proba"]))

    def rows(name):
        i = np.flatnonzero((sp == name) & keep)
        F = X.iloc[i].reset_index(drop=True)
        return Rows(scaler.transform(F.to_numpy(float)), F, y[i].astype(np.int64), i)

    tr = rows("train")
    teacher = P_all[np.searchsorted(tr_all, tr.idx)].astype(np.float32)
    return LabelData(tr, rows("val"), rows("test"), teacher, list(classes), cost_matrix(p2, classes),
                     int(p2.ece_bins))


def balanced_class_weights(y: np.ndarray, k: int) -> np.ndarray:
    """Phase 2 'balanced': N / (k * n_c) per class."""
    n = np.bincount(y, minlength=k).astype(float)
    return (len(y) / (k * np.maximum(n, 1.0))).astype(np.float32)

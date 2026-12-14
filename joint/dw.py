"""Decision-weighted predictor (DW): keep the controller fixed (the round-15 checkpoint), fine-tune the predictor
with every labelled row weighted by the decision regret of its prediction (joint.regret), then the controller
trains its last rounds on the new, frozen predictor (joint.trainer).

Loss per row: w_i [(1 - alpha) CE(y_i) + alpha KL(teacher_i || predictor_i)] (the M1 distillation loss with the
regret weights), normalised by the batch's weight sum. Fine-tuned from the M1 predictor; early stopping on the
weighted validation NLL; then bias + temperature calibration refitted on validation (as the M1 controller
predictor). Regrets are computed once, with the M1 predictor and the round-15 controller.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from controller.agents import QNet
from controller.state import Normalizer
from joint import features as jf
from joint.predictor import MLPPredictor, predict_logits
from joint.regret import cost_regret, q_regret, regret_weights


def calibrated_probs(model: MLPPredictor, X: np.ndarray, cal: dict) -> torch.Tensor:
    z = torch.from_numpy(predict_logits(model, X))
    b = torch.tensor(cal["b"] if cal.get("b") is not None else [0.0] * z.shape[1], dtype=torch.float32)
    return torch.softmax(z / float(cal["T"]) + b, dim=1)


def row_regrets(kind: str, rows, probs: torch.Tensor, qnet: QNet, norm: Normalizer, actions, load_value: float,
                C: np.ndarray, max_candidates: int = 0, other: np.ndarray | None = None) -> np.ndarray:
    if kind == "cost_matrix":
        return cost_regret(probs.numpy(), rows.y, C)
    if kind != "q_values":
        raise ValueError(kind)
    if other is None:
        other = jf.other_from_rows(rows.F, actions, load_value, max_candidates)
    onehot = torch.nn.functional.one_hot(torch.from_numpy(rows.y), probs.shape[1]).float()
    return q_regret(qnet, jf.states_from_rows(probs, other, norm), jf.states_from_rows(onehot, other, norm))


def weighted_loss(logits, y, w, teacher, alpha: float) -> torch.Tensor:
    ce = F.cross_entropy(logits, y, reduction="none")
    if teacher is not None and alpha > 0:
        kl = (teacher * (torch.log(teacher.clamp_min(1e-12)) - F.log_softmax(logits, dim=1))).sum(dim=1)
        ce = (1 - alpha) * ce + alpha * kl
    return (w * ce).sum() / w.sum()


def train_dw(base: dict, data, w_tr: np.ndarray, w_va: np.ndarray, dc, seed: int, log=print):
    """-> (fine-tuned MLPPredictor, history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MLPPredictor(len(base["columns"]), list(base["hidden"]), len(base["classes"]), float(base["dropout"]))
    model.load_state_dict(base["state_dict"])
    opt = torch.optim.Adam(model.parameters(), lr=float(dc.lr))
    Xt, yt = torch.from_numpy(data.train.X), torch.from_numpy(data.train.y)
    Pt, wt = torch.from_numpy(data.teacher), torch.from_numpy(w_tr.astype(np.float32))
    Xv, yv, wv = torch.from_numpy(data.val.X), torch.from_numpy(data.val.y), torch.from_numpy(w_va.astype(np.float32))
    alpha = float(dc.distill_alpha)

    def val_loss():
        with torch.no_grad():
            model.eval()
            return float(weighted_loss(model(Xv), yv, wv, None, 0.0))

    best, best_state, wait = val_loss(), copy.deepcopy(model.state_dict()), 0
    hist = [{"epoch": -1, "train_loss": np.nan, "val_wnll": best}]
    for ep in range(int(dc.max_epochs)):
        model.train()
        perm = rng.permutation(len(yt))
        tot = 0.0
        for i in range(0, len(perm), int(dc.batch)):
            b = torch.from_numpy(perm[i:i + int(dc.batch)])
            loss = weighted_loss(model(Xt[b]), yt[b], wt[b], Pt[b], alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        v = val_loss()
        hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_wnll": v})
        if v < best - 1e-5:
            best, wait, best_state = v, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= int(dc.patience):
                break
    model.load_state_dict(best_state)
    model.eval()
    log(f"    DW: {len(hist) - 1} epochs, weighted val NLL {hist[0]['val_wnll']:.4f} -> {best:.4f}")
    return model, hist


def make_dw_predictor(p4, base: dict, data, r15: dict, actions, seed: int, log=print) -> dict:
    """base: the M1 controller predictor file (dict); r15: the round-15 checkpoint (dict). -> predictor dict in
    the joint.runtime format, plus diagnostics."""
    from phase2.calibration import fit
    dc = p4.dw
    t0 = time.time()
    base_model = MLPPredictor(len(base["columns"]), list(base["hidden"]), len(base["classes"]), float(base["dropout"]))
    base_model.load_state_dict(base["state_dict"])
    cal = base["calibration"][str(p4.predictor.controller_calibration)]
    c = r15["agent"]["cfg"]
    q = QNet(c["state_dim"], c["n_actions"], c["hidden"], c["dueling"])
    q.load_state_dict(r15["agent"]["net"])
    q.eval()
    norm = Normalizer.from_dict(r15["normalizer"])
    load_value = jf.load_column(r15["normalizer"])
    reg = {k: row_regrets(str(dc.regret), getattr(data, k), calibrated_probs(base_model, getattr(data, k).X, cal),
                          q, norm, actions, load_value, data.cost, int(p4.joint.rows_max_candidates))
           for k in ("train", "val")}
    m = float(reg["train"].mean())
    w_tr = regret_weights(reg["train"], float(dc.weight_kappa))
    w_va = regret_weights(reg["val"], float(dc.weight_kappa), ref_mean=m)
    k = len(data.classes)
    by_class = {data.classes[j]: float(reg["train"][data.train.y == j].mean()) if (data.train.y == j).any() else 0.0
                for j in range(k)}
    log(f"  seed {seed}: regret mean {m:.3f}, >0 on {100 * (reg['train'] > 0).mean():.1f} % of "
        f"{len(reg['train'])} train rows; by class " + ", ".join(f"{c} {v:.2f}" for c, v in by_class.items()))
    model, hist = train_dw(base, data, w_tr, w_va, dc, seed, log)
    zv, zt = predict_logits(model, data.val.X), predict_logits(model, data.test.X)
    out = {k2: v for k2, v in base.items() if k2 not in ("state_dict", "history", "val_logits", "test_logits",
                                                          "calibration", "train_s")}
    out.update(state_dict={k2: v.clone() for k2, v in model.state_dict().items()}, history=hist,
               val_logits=zv, test_logits=zt,
               calibration={mth: fit(mth, zv, data.val.y).to_dict() for mth in ("temperature", "bias_temperature")},
               method="dw", regret=str(dc.regret), weight_kappa=float(dc.weight_kappa),
               regret_train_mean=m, regret_train_pos_frac=float((reg["train"] > 0).mean()),
               regret_by_class=by_class, train_s=time.time() - t0, version=p4.version.to_dict(),
               controller_seed=seed, label_rows=str(p4.joint.label_rows))
    return out

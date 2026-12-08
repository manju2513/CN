"""Phase 2, milestone 4, Task B: rolling early warning for LTM.

Every 0.1 s, for every connected (recorded) UE: will the UE's next link failure (RLF or HOF) start within H s?
H in taskb.horizons_s. Snapshots with t + H beyond the end of the episode and no failure seen are censored
(dropped for that H). Splits by simulator seed (70/15/15, test fixed by `seed`, 5 re-partitions).

Models (all get mechanism parameters, speed and heading as context):
  snapshot_xgb   last 40 ms step of serving and neighbour L1/L3/SINR + margins          (one model per H)
  history_xgb    per-cell window statistics (predictor.history_features, dt 40 ms)     (one model per H)
  gru            GRU on the pooled 2 s window, one sigmoid output per H (masked BCE)
Calibration: bias + temperature on validation (binary = Platt scaling on the log-odds).
Evaluation on all snapshots and on the "pre-T310" subset (T310 not running at the snapshot: the failure has not
started yet, which is the actionable early warning). t310_running is never an input.

  python scripts/phase2_taskb.py            # train (resumable) + report -> results/phase2/taskb/
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from xgboost import XGBClassifier

from hosim.config import Cfg, deep_merge
from phase2.calibration import fit
from phase2.data import ROOT, load_phase2_config
from phase2.metrics import summarize
from phase2.seq import Normalizer, build_model, n_params
from phase2.splits import main_split
from predictor import history_features

INK2, GRID = "#666666", "#e6e6e6"
COLORS = {"snapshot_xgb": "#f47230", "history_xgb": "#257de0", "gru": "#00b894"}
LABEL = {"snapshot_xgb": "Snapshot XGBoost", "history_xgb": "History-feature XGBoost", "gru": "GRU"}
P_COLS = ["p_candidate_add_offset_dB", "p_candidate_add_hysteresis_dB", "p_candidate_add_time_to_trigger_ms",
          "p_candidate_release_offset_dB", "p_candidate_release_time_to_trigger_ms", "p_ltm_offset_dB",
          "p_ltm_time_to_trigger_ms"]


# ----------------------------------------------------------------------------- data
def load(cfg):
    frames, wins = [], []
    for name, d in cfg.taskb.sources.items():
        idx = pd.read_csv(ROOT / d / "periodic_index.csv")
        idx["source"] = name
        for shard, g in idx.groupby("shard", sort=False):
            with np.load(ROOT / d / shard) as z:
                assert (z["p_sample_id"][g.row_in_shard.to_numpy()] == g.sample_id.to_numpy()).all()
                wins.append(z["p_windows"][g.row_in_shard.to_numpy()])
            frames.append(g)
    s = pd.concat(frames, ignore_index=True)
    s["env_group"] = s.seed
    s["sample_key"] = s.source + ":" + s.sample_id.astype(str)
    s["lead_s"] = (s.next_failure_t_s - s.t_s).fillna(np.inf)
    return s, np.concatenate(wins)


def labels(s, horizons):
    Y = np.zeros((len(s), len(horizons)), np.float32)
    M = np.zeros_like(Y, dtype=bool)
    for j, H in enumerate(horizons):
        pos = s.lead_s.to_numpy() <= H
        Y[:, j] = pos
        M[:, j] = pos | (s.t_s.to_numpy() + H <= s.duration_s.to_numpy() + 1e-9)
    return Y, M


def context(s):
    c = s[P_COLS].fillna(0.0).copy()
    c["speed_kmh"] = s.speed_kmh.to_numpy()
    c["heading_sin"], c["heading_cos"] = np.sin(s.heading_rad.to_numpy()), np.cos(s.heading_rad.to_numpy())
    c.index = s.index
    return c


def features(s, W, cfg):
    cache = ROOT / cfg.output_dir / "cache" / "taskb_features.parquet"
    if cache.exists():
        f = pd.read_parquet(cache)
        if len(f) == len(s):
            return f
    tb = cfg.taskb
    dt = float(tb.dt_s)
    n_last = int(round(float(tb.slope_recent_s) / dt))
    parts = []
    for a in range(0, len(W), 16384):
        w = W[a:a + 16384].astype(np.float32)
        d = history_features(w, np.full(len(w), -1), n_last, dt)
        d = {f"hist__{k}": v for k, v in d.items() if not k.startswith("tgt") and k != "tgt_rank"}
        last = w[:, -1]
        d["snap__srv_l1"], d["snap__srv_l3"], d["snap__srv_sinr"] = last[:, 0, 0], last[:, 0, 1], last[:, 0, 2]
        d["snap__nb1_l1"], d["snap__nb1_l3"], d["snap__nb1_sinr"] = last[:, 1, 0], last[:, 1, 1], last[:, 1, 2]
        d["snap__margin_l3"] = last[:, 1, 1] - last[:, 0, 1]
        d["snap__margin_l1"] = np.nanmax(last[:, 1:, 0], axis=1) - last[:, 0, 0]
        parts.append(pd.DataFrame(d))
    f = pd.concat(parts, ignore_index=True)
    f.to_parquet(cache)
    return f


# ----------------------------------------------------------------------------- models
def fit_xgb(Xtr, ytr, Xva, yva, params, seed):
    m = XGBClassifier(objective="binary:logistic", n_estimators=2000, early_stopping_rounds=50,
                      eval_metric="logloss", tree_method="hist", n_jobs=11, random_state=seed, **params)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def train_gru(Xtr, Ctr, Ytr, Mtr, Xva, Cva, Yva, Mva, cfg, seed, log=print):
    gc, sc = cfg.taskb.gru, cfg.sequence
    torch.manual_seed(seed)
    k = Ytr.shape[1]
    model = build_model("gru", Xtr.shape[2], Ctr.shape[1], k, sc)
    pos = (Ytr * Mtr).sum(0) / np.maximum(Mtr.sum(0), 1)
    pw = torch.tensor((1 - pos) / np.maximum(pos, 1e-6), dtype=torch.float32).sqrt()   # mild re-weighting
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=float(gc.lr), weight_decay=float(sc.weight_decay))
    g = torch.Generator().manual_seed(seed)
    Xt, Ct = torch.from_numpy(Xtr), torch.from_numpy(Ctr)
    Yt, Mt = torch.from_numpy(Ytr), torch.from_numpy(Mtr.astype(np.float32))
    best, state, wait, hist = -1.0, None, 0, []
    for ep in range(int(gc.max_epochs)):
        model.train()
        t = time.time()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(perm), int(sc.batch_size)):
            idx = perm[i:i + int(sc.batch_size)]
            opt.zero_grad()
            l = (bce(model(Xt[idx], Ct[idx]), Yt[idx]) * Mt[idx]).sum() / Mt[idx].sum().clamp(min=1)
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(l) * len(idx)
        z = predict(model, Xva, Cva)
        ap = float(np.mean([average_precision_score(Yva[Mva[:, j], j], z[Mva[:, j], j]) for j in range(k)]))
        hist.append({"epoch": ep, "loss": tot / len(perm), "val_mean_pr_auc": ap, "s": time.time() - t})
        log(f"    epoch {ep:2d} loss {tot / len(perm):.4f} val mean PR-AUC {ap:.4f} ({time.time() - t:.0f} s)")
        if ap > best + 1e-4:
            best, state, wait = ap, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= int(gc.patience):
                break
    model.load_state_dict(state)
    return model, best, n_params(model)


def predict(model, X, C, batch=8192):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[i:i + batch]), torch.from_numpy(C[i:i + batch])).numpy()
                               for i in range(0, len(X), batch)])


def to2(z):                      # binary log-odds -> 2-class logits for the shared calibrator
    return np.stack([np.zeros_like(z), z], axis=1)


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- evaluation
def binary_ece(y, p, n_bins):
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean()) for i in range(n_bins) if (b == i).any()))


def best_threshold(y, p):
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / max(ys.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1))
    return float(p[order][i])


def scores(y, p, thr, n_bins):
    if y.sum() == 0 or y.sum() == len(y):
        return {}
    pred = p >= thr
    tp = float((pred & (y == 1)).sum())
    prec = tp / max(pred.sum(), 1)
    rec = tp / max((y == 1).sum(), 1)
    return {"prevalence": float(y.mean()), "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier": float(np.mean((p - y) ** 2)), "ece": binary_ece(y, p, n_bins), "precision": prec,
            "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12), "n": len(y)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Phase 2 config file (default: config/phase2.yaml)")
    cfg = load_phase2_config(ap.parse_args().config)
    split_cfg = Cfg(deep_merge(cfg.to_dict(), {"split": {"stratify_by": list(cfg.taskb.stratify_by)}}))
    tb = cfg.taskb
    H = [float(h) for h in tb.horizons_s]
    out = ROOT / cfg.output_dir / "taskb"
    runs = ROOT / cfg.output_dir / "cache" / "taskb_runs"
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.sequence.threads))
    t0 = time.time()
    s, W = load(cfg)
    Y, M = labels(s, H)
    f = features(s, W, cfg)
    ctx = context(s)
    print(f"{len(s)} snapshots, {s.env_group.nunique()} environments, features {f.shape[1]} ({time.time() - t0:.0f} s)")
    sets = {"snapshot_xgb": [c for c in f.columns if c.startswith("snap__")],
            "history_xgb": [c for c in f.columns if c.startswith("hist__")]}
    Xtab = pd.concat([f, ctx.reset_index(drop=True)], axis=1)
    pre = ~s.t310_running.to_numpy(bool)

    rows = []
    for seed in range(int(cfg.metrics.n_seeds)):
        sp = main_split(s, split_cfg, seed).to_numpy()
        tr, va, te = sp == "train", sp == "val", sp == "test"
        preds = {}
        for name, cols in sets.items():
            cols = cols + list(ctx.columns)
            for j, h in enumerate(H):
                path = runs / f"{name}_H{h}_s{seed}.npz"
                if not path.exists():
                    a, b = tr & M[:, j], va & M[:, j]
                    m = fit_xgb(Xtab.loc[a, cols].to_numpy(np.float32), Y[a, j], Xtab.loc[b, cols].to_numpy(np.float32),
                                Y[b, j], dict(tb.xgb), seed)
                    np.savez_compressed(path, zv=logit(m.predict_proba(Xtab.loc[va, cols].to_numpy(np.float32))[:, 1]),
                                        zt=logit(m.predict_proba(Xtab.loc[te, cols].to_numpy(np.float32))[:, 1]))
                    print(f"{name} H={h} seed {seed}: {m.best_iteration} rounds ({time.time() - t0:.0f} s)")
                z = np.load(path)
                preds[(name, h)] = (z["zv"], z["zt"])
        path = runs / f"gru_s{seed}.npz"
        if not path.exists():
            trs = tr & (np.arange(len(s)) % int(tb.gru.train_stride) == 0)
            nm = Normalizer.fit(W[trs].astype(np.float32), ctx[trs])      # training rows only
            ones = np.ones(len(s), bool)
            Xs = np.concatenate([nm.seq(W[a:a + 65536].astype(np.float32), ones[a:a + 65536])
                                 for a in range(0, len(W), 65536)])
            Cs = nm.ctx(ctx)
            print(f"gru seed {seed}: {trs.sum()} training snapshots")
            model, best, npar = train_gru(Xs[trs], Cs[trs], Y[trs], M[trs], Xs[va], Cs[va], Y[va], M[va], cfg, seed)
            np.savez_compressed(path, zv=predict(model, Xs[va], Cs[va]), zt=predict(model, Xs[te], Cs[te]),
                                meta=json.dumps({"val_mean_pr_auc": best, "params": npar}))
            del Xs
            print(f"  gru seed {seed}: val mean PR-AUC {best:.4f} ({time.time() - t0:.0f} s)")
        z = np.load(path)
        for j, h in enumerate(H):
            preds[("gru", h)] = (z["zv"][:, j], z["zt"][:, j])

        for (name, h), (zv, zt) in preds.items():
            j = H.index(h)
            mv, mt = M[va, j], M[te, j]
            yv, yt = Y[va, j][mv].astype(int), Y[te, j][mt].astype(int)
            cal = fit("bias_temperature", to2(zv[mv]), yv)
            pv, pt = cal(to2(zv[mv]))[:, 1], cal(to2(zt[mt]))[:, 1]
            thr = best_threshold(yv, pv)                               # chosen on validation
            pre_t = pre[te][mt]
            lead = s.lead_s.to_numpy()[te][mt]
            for subset, msk in (("all", np.ones(len(yt), bool)), ("pre_t310", pre_t)):
                sc_ = scores(yt[msk], pt[msk], thr, int(tb.ece_bins))
                if sc_:
                    rows.append({"model": name, "H": h, "seed": seed, "subset": subset, **sc_})
            if h == max(H):
                edges = [0, 0.25, 0.5, 1.0, 1.5, 2.0]
                for subset, msk in (("all", np.ones(len(yt), bool)), ("pre_t310", pre_t)):
                    for lo, hi in zip(edges[:-1], edges[1:]):
                        b = msk & (lead > lo) & (lead <= hi)
                        if b.any():
                            rows.append({"model": name, "H": h, "seed": seed, "subset": f"lead_{subset}_{lo}-{hi}",
                                         "recall": float((pt[b] >= thr).mean()), "n": int(b.sum())})

    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    met = ["prevalence", "pr_auc", "roc_auc", "brier", "ece", "precision", "recall", "f1", "n"]
    summ = summarize(df, ["model", "H", "subset"], met, float(cfg.metrics.ci_level))
    summ.to_csv(out / "summary.csv", index=False)
    fmt = lambda r, m: f"{r[m]:.3f} ± {r[m + '_ci']:.3f}"
    lines = ["# Task B: rolling early warning (LTM), test split", "",
             "Positive: the UE's next link failure (RLF or HOF) starts within H s of the snapshot. Calibrated "
             "(bias + temperature on validation); threshold maximises validation F1. Mean ± 95 % CI over 5 seeds.", ""]
    for subset, title in (("all", "All snapshots"), ("pre_t310", "Pre-T310 snapshots (failure not yet under way)")):
        lines += [f"## {title}", "", "| H (s) | model | prevalence | PR-AUC | ROC-AUC | precision | recall | F1 | Brier | ECE |",
                  "|---|" + "---|" * 9]
        for _, r in summ[summ.subset == subset].sort_values(["H", "model"]).iterrows():
            lines.append(f"| {r.H} | {LABEL[r.model]} | {r.prevalence:.4f} | " + " | ".join(
                fmt(r, m) for m in ("pr_auc", "roc_auc", "precision", "recall", "f1", "brier", "ece")) + " |")
        lines.append("")
    lead = summ[summ.subset.str.startswith("lead_")]
    lines += [f"## Recall by time to failure (H = {max(H)} s)", "", "| subset | time to failure (s) | " +
              " | ".join(LABEL[m] for m in COLORS) + " | n |", "|---|---|" + "---|" * (len(COLORS) + 1)]
    for sub in sorted(lead.subset.unique(), key=lambda v: (v.split("_")[1], float(v.rsplit("_", 1)[1].split("-")[0]))):
        g = lead[lead.subset == sub].set_index("model")
        parts = sub.split("_")
        lines.append(f"| {'pre-T310' if 'pre' in sub else 'all'} | {sub.rsplit('_', 1)[1]} | " +
                     " | ".join(f"{g.loc[m, 'recall']:.3f}" if m in g.index else "" for m in COLORS) +
                     f" | {int(g['n'].iloc[0])} |")
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, subset, title in ((axs[0], "all", "all snapshots"), (axs[1], "pre_t310", "pre-T310 snapshots")):
        g = summ[summ.subset == subset]
        for i, m in enumerate(COLORS):
            r = g[g.model == m].sort_values("H")
            x = np.arange(len(r)) + (i - 1) * 0.26
            ax.bar(x, r.pr_auc, 0.24, yerr=r.pr_auc_ci, color=COLORS[m], label=LABEL[m], capsize=2,
                   error_kw={"elinewidth": 1, "ecolor": INK2})
            ax.scatter(x, r.prevalence, marker="_", s=120, color="#191919", zorder=3,
                       label="prevalence (chance PR-AUC)" if i == 0 else None)
        ax.set_xticks(np.arange(len(H)), [f"H = {h:g} s" for h in H], fontsize=8)
        ax.set_title(f"PR-AUC, {title} (test, mean ± 95 % CI)", loc="left", fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "pr_auc.png", dpi=130)
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()

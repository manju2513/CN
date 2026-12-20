"""Phase 5 M3: real-data predictor transfer on NUWiNS trip2 (approved label mapping, config/phase5_m3.yaml).

Steps:
  labels    real handovers / failures -> SUCCESS, PING_PONG, TOO_LATE, TOO_EARLY, WRONG_CELL (+ excluded rows)
  features  rebuilt Phase 2 history features (phase5/realdata.py)
  zeroshot  frozen predictors (two-stage MLP, DW predictors) on the test runs of every split seed
  finetune  10 % / 25 % of runs: fine-tune two-stage and DW-A3 predictors, and an MLP from scratch
  replay    supporting evidence: A3 rule replayed on real 5G series, with and without a predictor veto

usage: python scripts/phase5_m3.py [--steps labels,features,zeroshot,finetune,replay]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controller import simpath  # noqa: E402,F401  (import order: controller before hosim)
from hosim.config import Cfg  # noqa: E402
from joint.predictor import FeatureScaler, MLPPredictor  # noqa: E402
from phase5 import realdata as rd  # noqa: E402

CLASSES = rd.CLASSES


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


# ------------------------------------------------------------------ predictors
class Frozen:
    def __init__(self, path, calibration):
        d = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        assert list(d["classes"]) == CLASSES
        self.columns = list(d["columns"])
        self.hidden, self.dropout = list(d["hidden"]), float(d["dropout"])
        self.model = MLPPredictor(len(self.columns), self.hidden, len(CLASSES), self.dropout)
        self.model.load_state_dict(d["state_dict"])
        self.model.eval()
        self.scaler = FeatureScaler.from_dict(d["scaler"])
        cal = d["calibration"][calibration]
        self.T = float(cal["T"])
        self.b = torch.tensor(cal["b"] if cal.get("b") is not None else [0.0] * len(CLASSES), dtype=torch.float32)

    def proba(self, X: pd.DataFrame, model=None) -> np.ndarray:
        m = model or self.model
        m.eval()
        with torch.no_grad():
            z = m(torch.from_numpy(self.scaler.transform(X[self.columns].to_numpy())))
            return torch.softmax(z / self.T + self.b, 1).numpy()


# ------------------------------------------------------------------ metrics
def metrics(y: np.ndarray, p: np.ndarray, cost: np.ndarray) -> dict:
    pred = p.argmax(1)
    present = [c for c in range(len(CLASSES)) if (y == c).any()]
    f1, rec = {}, {}
    for c in present:
        tp = np.sum((pred == c) & (y == c))
        fp, fn = np.sum((pred == c) & (y != c)), np.sum((pred != c) & (y == c))
        f1[CLASSES[c]] = 2 * tp / max(2 * tp + fp + fn, 1)
        rec[CLASSES[c]] = tp / max(tp + fn, 1)
    out = {"n": int(len(y)), "macro_f1": float(np.mean(list(f1.values()))),
           "balanced_acc": float(np.mean(list(rec.values()))), "accuracy": float(np.mean(pred == y)),
           "mean_cost": float(np.mean(cost[y, pred]))}
    out.update({f"f1_{k}": float(v) for k, v in f1.items()})
    out.update({f"recall_{k}": float(v) for k, v in rec.items()})
    # ping-pong detection quality (the only failure-like class with many real cases)
    pp = CLASSES.index("PING_PONG")
    if (y == pp).any() and (y != pp).any():
        out["auroc_ping_pong"] = auroc((y == pp).astype(int), p[:, pp])
    bad = np.isin(y, [1, 2, 3, 4])
    if bad.any() and (~bad).any():
        out["auroc_not_success"] = auroc(bad.astype(int), 1 - p[:, 0])
    return out


def auroc(t: np.ndarray, s: np.ndarray) -> float:
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    # average ranks for ties
    ss = s[o]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[o[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1, n0 = t.sum(), len(t) - t.sum()
    return float((r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_ci(runs, y, p, cost, B, level, seed=0) -> dict:
    """Cluster bootstrap over runs for macro_f1, balanced_acc, auroc_ping_pong, mean_cost."""
    rng = np.random.default_rng(seed)
    u = np.unique(runs)
    idx = {r: np.flatnonzero(runs == r) for r in u}
    keys = ["macro_f1", "balanced_acc", "auroc_ping_pong", "auroc_not_success", "mean_cost"]
    vals = {k: [] for k in keys}
    for _ in range(B):
        ii = np.concatenate([idx[r] for r in rng.choice(u, len(u))])
        m = metrics(y[ii], p[ii], cost)
        for k in keys:
            if k in m:
                vals[k].append(m[k])
    a = (1 - level) / 2
    return {f"{k}_ci": [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))] for k, v in vals.items() if v}


# ------------------------------------------------------------------ splits / training
def splits(runs: np.ndarray, seed: int, sc) -> dict:
    rng = np.random.default_rng(1000 + seed)
    u = rng.permutation(np.unique(runs))
    n = len(u)
    n_test, n_val = int(round(sc.test_frac * n)), int(round(sc.val_frac * n))
    test, val, pool = u[:n_test], u[n_test:n_test + n_val], u[n_test + n_val:]
    out = {"test": test, "val": val}
    for f in sc.train_fracs:
        k = int(round(f * n))
        assert k <= len(pool), "train fraction larger than the non-test pool"
        out[f"train_{f:.2f}"] = pool[:k]                   # nested: 10 % subset of 25 %
    return out


def class_weights(y: np.ndarray) -> torch.Tensor:
    w = np.zeros(len(CLASSES))
    for c in range(len(CLASSES)):
        n = np.sum(y == c)
        w[c] = len(y) / (len(CLASSES) * n) if n else 0.0
    return torch.tensor(w, dtype=torch.float32)


def train(model, Xtr, ytr, Xva, yva, lr, fc, seed, cost):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=fc.weight_decay)
    w = class_weights(ytr)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best, best_state, bad, hist = -1.0, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(int(fc.max_epochs)):
        model.train()
        perm = torch.randperm(len(yt), generator=g)
        for a in range(0, len(yt), int(fc.batch_size)):
            b = perm[a:a + int(fc.batch_size)]
            loss = Fnn.cross_entropy(model(Xt[b]), yt[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(torch.from_numpy(Xva)), 1).numpy()
        f1 = metrics(yva, pv, cost)["macro_f1"]
        hist.append(f1)
        if f1 > best:
            best, best_state, bad = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= int(fc.patience):
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"epochs": len(hist), "best_val_macro_f1": best}


# ------------------------------------------------------------------ replay (supporting evidence)
def replay(kpi: pd.DataFrame, rc, veto_fn=None) -> dict:
    """A3 on the real 5G serving vs strongest-neighbour series (event-driven, TTT on sample times).
    Counts replayed handovers and replayed ping-pongs (return to the previous cell within 1 s). Optional veto:
    veto_fn(run, t, src, dst) -> True suppresses the handover."""
    n_ho = n_pp = n_veto = 0
    dur = 0.0
    for run, g in kpi.groupby("run"):
        t = g.Timestamp.to_numpy(float)
        dur += t[-1] - t[0]
        srv_v = g[rd.C_SRV].to_numpy(float)
        nb = [(g[pc].to_numpy(), g[rcol].to_numpy(float)) for pc, rcol in rd.C_NB]
        # replayed serving cell starts as the logged one; its RSRP is the logged serving value while the replay
        # agrees with the log, otherwise the neighbour report of that cell (NaN if not reported)
        cur = g[rd.C_SRV_PCI].dropna()
        if not len(cur):
            continue
        cur, prev, t_last, cand, since = int(cur.iloc[0]), None, -1e9, None, None
        logged = g[rd.C_SRV_PCI].to_numpy()
        for i in range(len(t)):
            rs = {}
            if pd.notna(logged[i]):
                rs[int(logged[i])] = srv_v[i]
            for pc, rv in nb:
                if pd.notna(pc[i]) and not np.isnan(rv[i]):
                    rs.setdefault(int(pc[i]), rv[i])
            if cur not in rs or len(rs) < 2:
                cand = None
                continue
            best = max((c for c in rs if c != cur), key=lambda c: rs[c])
            if rs[best] > rs[cur] + rc.a3_offset_dB + rc.hysteresis_dB:
                if cand != best:
                    cand, since = best, t[i]
                if t[i] - since >= rc.ttt_s:
                    if veto_fn is not None and veto_fn(run, t[i], cur, best):
                        n_veto += 1
                        cand = None
                        continue
                    n_ho += 1
                    if best == prev and t[i] - t_last <= 1.0:
                        n_pp += 1
                    prev, cur, t_last, cand = cur, best, t[i], None
            else:
                cand = None
    hours = dur / 3600
    return {"hours": hours, "handovers": n_ho, "ping_pongs": n_pp, "vetoed": n_veto,
            "ho_per_h": n_ho / hours, "pp_per_h": n_pp / hours, "pp_share": n_pp / max(n_ho, 1)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/phase5_m3.yaml")
    ap.add_argument("--steps", default="labels,features,zeroshot,finetune,replay")
    a = ap.parse_args()
    raw = yaml.safe_load(open(ROOT / a.config))
    C = Cfg(raw)
    out = ROOT / C.out_dir
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "m3_run_log.txt")
    steps = a.steps.split(",")
    meta = {"git": git_head(), "config": a.config, "config_sha1": hashlib.sha1(open(ROOT / a.config, "rb").read()).hexdigest(),
            "data": C.data.compact, "data_source_sha256": C.data.source_sha256, "started": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}
    log("M3 start", json.dumps(meta))
    cost_raw = yaml.safe_load(open(ROOT / C.eval.cost_matrix_from))["metrics"]["cost_matrix"]
    cost = np.array([[cost_raw[t][p] for p in CLASSES] for t in CLASSES], float)
    cols = json.load(open(ROOT / C.features.reference))["feature_columns"]

    df = pd.read_parquet(ROOT / C.data.compact)
    log(f"compact table: {len(df)} rows, {df.run.nunique()} runs")
    ho = rd.parse_handovers(df)
    fail = rd.parse_failures(df, list(C.labels.failure_events), float(C.labels.failure_merge_s))
    kpi = rd.kpi_table(df)

    if "labels" in steps:
        s = rd.label_samples(ho, fail, kpi, C.labels)
        s.to_parquet(out / "real_samples.parquet", index=False)
        cnt = s.groupby("label").size().to_dict()
        by_op = s.merge(df.groupby("run").Operator.first().rename("op"), left_on="run", right_index=True)
        tab = by_op.groupby(["label", "op"]).size().unstack(fill_value=0)
        tab.to_csv(out / "real_label_counts.csv")
        json.dump({"meta": meta, "handovers": len(ho), "dropped_unknown_source": ho.attrs["n_unknown_source"],
                   "dropped_same_cell": ho.attrs["n_same_cell"], "failures": len(fail),
                   "failure_events": fail.event.value_counts().to_dict(), "labels": cnt},
                  open(out / "real_labels_summary.json", "w"), indent=1)
        log("labels:", cnt)
    s = pd.read_parquet(out / "real_samples.parquet")

    if "features" in steps:
        F = rd.build_features(s, df, kpi, ho, C.features, cols)
        F.to_parquet(out / "real_features.parquet")
        cover = F.notna().mean()
        cover.rename("non_missing_share").to_csv(out / "real_feature_coverage.csv")
        log(f"features: {F.shape}, columns never available: {int((cover == 0).sum())} of {len(cols)}")
    F = pd.read_parquet(out / "real_features.parquet")

    keep = s.label.isin(CLASSES).to_numpy()
    s, F = s[keep].reset_index(drop=True), F[keep].reset_index(drop=True)
    y = s.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    runs = s.run.to_numpy()
    sp = {k: splits(runs, k, C.split) for k in C.split.seeds}
    B, lvl = int(C.eval.bootstrap), float(C.eval.ci_level)

    if "zeroshot" in steps:
        rows = []
        for name in ["two_stage", "dw_a3", "dw_ltm", "dw_cho"]:
            for k in C.split.seeds:
                fp = Frozen(C.predictors[name].format(seed=k), C.predictors.calibration)
                te = np.isin(runs, sp[k]["test"])
                p = fp.proba(F[te])
                m = metrics(y[te], p, cost)
                m.update(cluster_ci(runs[te], y[te], p, cost, B, lvl, seed=k))
                rows.append({"predictor": name, "split_seed": k, **m})
                log(f"zeroshot {name} s{k}: macroF1 {m['macro_f1']:.3f} auroc_pp {m.get('auroc_ping_pong', np.nan):.3f}")
            # prior baseline: always SUCCESS
        for k in C.split.seeds:
            te = np.isin(runs, sp[k]["test"])
            p = np.zeros((te.sum(), len(CLASSES)))
            p[:, 0] = 1.0
            rows.append({"predictor": "always_success", "split_seed": k, **metrics(y[te], p, cost)})
        pd.DataFrame(rows).to_csv(out / "zeroshot.csv", index=False)

    if "finetune" in steps:
        fc = C.finetune
        rows = []
        for k in C.split.seeds:
            te, va = np.isin(runs, sp[k]["test"]), np.isin(runs, sp[k]["val"])
            for f in C.split.train_fracs:
                tr = np.isin(runs, sp[k][f"train_{f:.2f}"])
                for arm in fc.arms:
                    if arm == "scratch":
                        base = Frozen(C.predictors.two_stage.format(seed=k), C.predictors.calibration)
                        base.scaler = FeatureScaler(1e-6, 5.0).fit(F[tr][base.columns].to_numpy())
                        base.T, base.b = 1.0, torch.zeros(len(CLASSES))
                        torch.manual_seed(k)
                        model = MLPPredictor(len(base.columns), base.hidden, len(CLASSES), base.dropout)
                        lr = fc.lr_scratch
                    else:
                        base = Frozen(C.predictors[arm].format(seed=k), C.predictors.calibration)
                        base.T, base.b = 1.0, torch.zeros(len(CLASSES))   # recalibration is part of fine-tuning
                        model = base.model
                        lr = fc.lr_finetune
                    Xtr = base.scaler.transform(F[tr][base.columns].to_numpy())
                    Xva = base.scaler.transform(F[va][base.columns].to_numpy())
                    model, info = train(model, Xtr, y[tr], Xva, y[va], lr, fc, k, cost)
                    p = base.proba(F[te], model)
                    m = metrics(y[te], p, cost)
                    m.update(cluster_ci(runs[te], y[te], p, cost, B, lvl, seed=k))
                    rows.append({"arm": arm, "train_frac": f, "split_seed": k, "n_train": int(tr.sum()),
                                 "n_train_runs": int(len(sp[k][f"train_{f:.2f}"])), **info, **m})
                    log(f"finetune {arm} f{f} s{k}: macroF1 {m['macro_f1']:.3f} (val {info['best_val_macro_f1']:.3f}, "
                        f"{info['epochs']} ep)")
        pd.DataFrame(rows).to_csv(out / "finetune.csv", index=False)

    if "replay" in steps:
        rc = C.replay
        res = [{"policy": "a3_replay", **replay(kpi, rc)}]
        df_run = {r: g for r, g in df.groupby("run")}
        kpi_run = {r: g for r, g in kpi.groupby("run")}
        ho_run = {r: g for r, g in ho.groupby("run")}
        for name in ["two_stage", "dw_a3"]:
            fp = Frozen(C.predictors[name].format(seed=0), C.predictors.calibration)

            def veto(run, t, src, dst, fp=fp):
                one = pd.DataFrame([{"run": run, "t": t + 1e-6, "src": src, "dst": dst}])
                X = rd.build_features(one, df_run[run], kpi_run[run], ho_run.get(run, ho.iloc[:0]), C.features, cols)
                p = fp.proba(X)[0]
                return (1 - p[0]) >= rc.veto_threshold
            res.append({"policy": f"a3_replay+veto_{name}_s0", **replay(kpi, rc, veto)})
            log("replay", res[-1])
        pd.DataFrame(res).to_csv(out / "replay.csv", index=False)
    log("M3 done")


if __name__ == "__main__":
    main()

"""Phase 4 evaluation entry point (config/phase4.yaml).

  --step two_stage   milestone 1: the two-stage reference (two_stage/ref/<mech>/seed<j>/final.pt) on the Phase 3
                     evaluation seeds (all `two_stage.eval_episodes_per_scenario` per scenario), next to the Phase 3
                     M4 full-evaluation rows on the same seeds (XGBoost two-stage dqn_pred, baselines).
                     Outputs: results/phase4/m1/two_stage_eval/<mech>_episodes.csv, summary.md.
  --step m2          milestone 2: every finished DW / E2E run of config m2.mechs (joint/<method>/<mech>/seed<j>,
                     each with its own trained predictor) on the same evaluation episodes, next to the M1 rows
                     (reference and baselines); paired tests against the reference on the same training seeds;
                     predictor metrics (Phase 2 test rows of the mechanism) before / after joint training.
                     Outputs: results/phase4/m2/<mech>_episodes.csv, predictor_metrics.csv, summary.md.
  --smoke            config `smoke` overrides.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from joint.config import load_phase4_config  # noqa: E402
from train_joint import joint_dir, log_to, phase3_config, two_stage_dirs  # noqa: E402

REF_GROUPS = ["dqn_pred", "dqn_nopred", "default", "mro", "oracle_static", "bayes_opt", "huang", "base_paper_fix"]


def paired(ep: pd.DataFrame, a: str, b: str, level: float) -> dict:
    """ep: episode-level costs (rows = (scenario, seed), columns = controller groups)."""
    d = (ep[a] - ep[b]).dropna()
    n = len(d)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    w = stats.wilcoxon(d) if n > 5 and (d != 0).any() else None
    return {"vs": b, "n_episodes": n, f"{a}_minus_other": d.mean(), "ci": half,
            "effect_size_dz": d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan,
            "wilcoxon_p": np.nan if w is None else w.pvalue}


def step_two_stage(p4, p3, workers, log) -> None:
    from controller.evaluate import aggregate_over_scenarios, eval_seeds, evaluate
    ts = p4.two_stage
    n_ep = int(ts.eval_episodes_per_scenario)
    out = ROOT / p4.output_dir / "m1" / "two_stage_eval"
    out.mkdir(parents=True, exist_ok=True)
    level = 0.95
    md = ["# Phase 4 M1: two-stage reference (frozen MLP predictor) on the Phase 3 evaluation seeds", "",
          f"Version: {p4.version.simulator}; predictor data {p4.version.predictor_data}.", "",
          "`two_stage_mlp` = this reference (Phase 3 dqn_pred agent, MLP predictor); `dqn_pred` = Phase 3 two-stage "
          "with the XGBoost predictor; both 5 training seeds, averaged per episode for paired tests.", ""]
    for mech in ts.mechs:
        f = out / f"{mech}_episodes.csv"
        if not f.exists():
            specs = [{"name": f"two_stage_mlp_seed{j}", "kind": "agent",
                      "path": str(two_stage_dirs(p4, mech, j)[1] / "final.pt")} for j in range(int(ts.n_seeds))]
            log(f"evaluate two_stage {mech}: {len(specs)} agents x {n_ep} episodes per scenario")
            new = evaluate(specs, p3, mech, seeds_fn=lambda p, sc: eval_seeds(p, sc)[:n_ep], workers=workers)
            ref_f = ROOT / "results/phase3/m4/full_eval" / f"{mech}_episodes.csv"
            if ref_f.exists():
                ref = pd.read_csv(ref_f)
                ref = ref[ref.seed.isin(new.seed.unique()) & ref.controller.str.replace(r"_seed\d+$", "", regex=True)
                          .isin(REF_GROUPS)]
                new = pd.concat([ref, new], ignore_index=True)
            new["version"] = p4.version.simulator
            new.to_csv(f, index=False)
        e = pd.read_csv(f)
        e["controller_group"] = e.controller.str.replace(r"_seed\d+$", "", regex=True)
        ov = aggregate_over_scenarios(e, ["controller_group"], level, ["total_cost_per_ue_min", "rlf_per_ue_min",
                                                                     "ping_pong_per_ue_min", "ho_per_ue_s"])
        ep = e.groupby(["controller_group", "scenario", "seed"]).total_cost_per_ue_min.mean().unstack("controller_group")
        pr = pd.DataFrame([paired(ep, "two_stage_mlp", b, level) for b in ep.columns if b != "two_stage_mlp"])
        md += [f"## {mech.upper()}", "", ov.round(3).to_string(index=False), "",
               "Paired (two_stage_mlp minus other; negative = reference better; dz = mean / sd of the differences):",
               "", pr.round(4).to_string(index=False), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    log("evaluate two_stage done")


# ------------------------------------------------------------------ milestone 2
def _sha1(path: pathlib.Path) -> str:
    import hashlib
    return hashlib.sha1(path.read_bytes()).hexdigest()


def joint_runs(p4, mech: str) -> list[dict]:
    """Finished joint runs of one mechanism: [{method, seed, dir}] (methods = subdirectories of joint/)."""
    base = ROOT / p4.output_dir / str(p4.joint.methods_dir)
    out = []
    for mdir in sorted(base.iterdir()) if base.exists() else []:
        for sdir in sorted((mdir / mech).glob("seed*")):
            if (sdir / "final.pt").exists() and (sdir / "predictor.pt").exists():
                out.append({"method": mdir.name, "seed": int(sdir.name[4:]), "dir": sdir})
    return out


def evaluate_joint_runs(p4, p3, mech: str, runs: list[dict], n_ep: int, workers, log) -> pd.DataFrame:
    """Each agent with its own predictor (per-job config: predictors.mlp.path = the run's predictor.pt)."""
    from controller.evaluate import run_jobs
    jobs = m2_jobs(p3, mech, runs, n_ep)
    log(f"evaluate m2 {mech}: {len(runs)} agents, {len(jobs)} episodes")
    return pd.DataFrame(run_jobs(jobs, workers, p3, progress=f"evaluate m2 {mech}"))


def m2_jobs(p3, mech: str, runs: list[dict], n_ep: int) -> list[dict]:
    from hosim.config import Cfg, deep_merge
    from controller.evaluate import eval_seeds, scenarios
    jobs = []
    for r in runs:
        pf, af = r["dir"] / "predictor.pt", r["dir"] / "final.pt"
        pp3 = Cfg(deep_merge(p3.to_dict(), {"predictors": {"mlp": {"path": str(pf.relative_to(ROOT))}}})).to_dict()
        spec = {"name": f"{r['method']}_seed{r['seed']}", "kind": "agent", "path": str(af),
                "weights_sha1": _sha1(af), "predictor_sha1": _sha1(pf)}
        for sc in scenarios(p3):
            for s in eval_seeds(p3, sc)[:n_ep]:
                jobs.append({"mech": mech, "scenario": sc, "spec": spec, "seed": s, "p3": pp3})
    return jobs


def predictor_metrics(p4, mech: str, runs: list[dict]) -> pd.DataFrame:
    """Phase 2 metrics on the mechanism's test rows of the label split: classification metrics / PR-AUC on the
    model's own (pre-calibration) probabilities and ECE after refitting calibration on validation (Phase 2
    procedure), plus ECE / NLL / mean probabilities of the calibrated output the controller actually used."""
    import torch
    from phase2.metrics import evaluate as p2eval
    from joint.data import load_label_data
    from joint.dw import calibrated_probs
    from joint.predictor import FeatureScaler, MLPPredictor, predict_logits, score
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    data = load_label_data(p4, FeatureScaler.from_dict(base["scaler"]), mech)
    cal_name = str(p4.predictor.controller_calibration)
    items = [{"method": "m1_predictor", "seed": -1, "d": base}]
    items += [{"method": r["method"], "seed": r["seed"],
               "d": torch.load(r["dir"] / "predictor.pt", map_location="cpu", weights_only=False)} for r in runs]
    rows = []
    for it in items:
        d = it["d"]
        m = MLPPredictor(len(d["columns"]), list(d["hidden"]), len(d["classes"]), float(d["dropout"]))
        m.load_state_dict(d["state_dict"])
        zv, zt = predict_logits(m, data.val.X), predict_logits(m, data.test.X)
        sc = score(zv, zt, data.val.y, data.test.y, data.classes, data.cost, data.ece_bins)
        P = calibrated_probs(m, data.test.X, d["calibration"][cal_name]).numpy()
        used = p2eval(data.test.y, P, data.classes, data.cost, data.ece_bins)
        rows.append({"method": it["method"], "seed": it["seed"], **{k: v for k, v in sc.items() if np.isscalar(v)},
                     "ece_as_used": used["ece"], "nll_as_used": used["nll"],
                     **{f"mean_p_{c}": float(P[:, j].mean()) for j, c in enumerate(data.classes)}})
    out = pd.DataFrame(rows)
    out.insert(0, "mech", mech)
    return out


def paired_same_seeds(e: pd.DataFrame, method: str, ref: str, level: float) -> dict:
    """Method vs reference on the same evaluation episodes, both averaged over the method's training seeds."""
    seeds = sorted(int(s) for s in e[e.method == method].train_seed.unique())
    sub = e[e.method.isin([method, ref]) & e.train_seed.isin(seeds)]
    ep = sub.groupby(["method", "scenario", "seed"]).total_cost_per_ue_min.mean().unstack("method")
    r = paired(ep, method, ref, level)
    r.update(method=method, train_seeds=",".join(map(str, seeds)))
    r["method_minus_reference"] = r.pop(f"{method}_minus_other")
    return r


def step_m2(p4, p3, workers, log) -> None:
    from controller.evaluate import aggregate_over_scenarios
    n_ep = int(p4.two_stage.eval_episodes_per_scenario)
    out = ROOT / p4.output_dir / "m2"
    out.mkdir(parents=True, exist_ok=True)
    level = 0.95
    mets = ["total_cost_per_ue_min", "rlf_per_ue_min", "too_late_per_ue_min", "too_early_per_ue_min",
            "wrong_cell_per_ue_min", "ping_pong_per_ue_min", "ho_per_ue_s"]
    md = ["# Phase 4 M2: DW and E2E vs the two-stage reference", "",
          f"Version: {p4.version.simulator}; predictor data {p4.version.predictor_data}.", "",
          "Every method: the same stage-A checkpoint (round 15), the same last rounds, the same evaluation episodes "
          f"({n_ep} per scenario, Phase 3 evaluation seeds). Paired differences: method minus reference, both "
          "averaged over the method's training seeds per episode (negative = method better).", ""]
    pms = []
    for mech in p4.m2.mechs:
        runs = joint_runs(p4, mech)
        f = out / f"{mech}_episodes.csv"
        new = evaluate_joint_runs(p4, p3, mech, runs, n_ep, workers, log)
        new["version"] = p4.version.simulator
        new.to_csv(f, index=False)
        m1 = pd.read_csv(ROOT / p4.output_dir / "m1" / "two_stage_eval" / f"{mech}_episodes.csv")
        e = pd.concat([m1, new], ignore_index=True)
        e["method"] = e.controller.str.replace(r"_seed\d+$", "", regex=True)
        e["train_seed"] = pd.to_numeric(e.controller.str.extract(r"_seed(\d+)$")[0], errors="coerce")
        ov = aggregate_over_scenarios(e, ["method"], level, mets)
        md += [f"## {mech.upper()}: cost per UE-minute (mean over scenarios ± 95 % CI)", "",
               ov[["method", "n"] + [c for m in mets for c in (m, m + "_ci")]].round(3).to_string(index=False), ""]
        jm = sorted(e[e.controller.isin(new.controller.unique())].method.unique())
        pr = pd.DataFrame([paired_same_seeds(e, m, "two_stage_mlp", level) for m in jm])
        md += ["Paired against the reference (two_stage_mlp):", "",
               pr[["method", "train_seeds", "n_episodes", "method_minus_reference", "ci", "effect_size_dz",
                   "wilcoxon_p"]].round(4).to_string(index=False), ""]
        sp = []
        for m in jm:
            for v, g in e.groupby("speed_kmh"):
                r = paired_same_seeds(g, m, "two_stage_mlp", level)
                sp.append({"method": m, "speed_kmh": v, "diff": r["method_minus_reference"], "ci": r["ci"],
                           "wilcoxon_p": r["wilcoxon_p"]})
        md += ["By speed (method minus reference):", "", pd.DataFrame(sp).round(4).to_string(index=False), ""]
        pm = predictor_metrics(p4, mech, runs)
        pms.append(pm)
        cols = ["macro_f1", "macro_pr_auc"] + [c for c in pm.columns if c.startswith("pr_auc_")] + \
               ["ece_temp", "ece_as_used", "nll_as_used"] + [c for c in pm.columns if c.startswith("mean_p_")]
        g = pm.groupby("method")[cols].mean().round(4)
        md += [f"Predictor on the {mech.upper()} test rows (mean over seeds; classification metrics on the model's "
               "pre-calibration output; ece_temp after refitting temperature on validation; *_as_used = the "
               "calibrated probabilities the controller saw):", "", g.to_string(), ""]
    pd.concat(pms).to_csv(out / "predictor_metrics.csv", index=False)
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    log("evaluate m2 done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["two_stage", "m2"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    p4 = load_phase4_config(a.config)
    if a.smoke:
        from hosim.config import Cfg, deep_merge
        p4 = Cfg(deep_merge(p4.to_dict(), {k: v for k, v in p4.smoke.to_dict().items() if k != "phase3"}))
    out = ROOT / p4.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "run_log.txt")
    if a.step == "two_stage":
        step_two_stage(p4, phase3_config(p4, a.smoke), a.workers, log)
    elif a.step == "m2":
        step_m2(p4, phase3_config(p4, a.smoke), a.workers, log)


if __name__ == "__main__":
    main()

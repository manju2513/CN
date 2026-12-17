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
  --step m3          milestone 3 (see step_m3).
  --step m4          milestone 4 (scripts/m4_eval.py): avoidability re-evaluation of the main comparison, shield
                     threshold sweep, ablations, cost-matrix variants, A3 -> LTM transfer, generalisation, bootstrap
                     over evaluation environments, diagnostics. Outputs: results/phase4/m4/.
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


# ------------------------------------------------------------------ milestone 3
def m3_agents(p4, mech: str) -> list[dict]:
    """Agents evaluated in M3: the two-stage reference and the finished joint runs of the M3 methods (E2E: the
    selected lambda), each with the predictor it was trained with. -> [{method, seed, agent, predictor}]."""
    from train_joint import e2e_name, m3_lambda
    keep = {"dw": "dw", "e2e": e2e_name(m3_lambda(p4)), "alt": "alt"}
    names = [keep[m] for m in p4.m3.eval_methods] + [str(p4.shield.train_from_scratch.method_name)]
    out = [{"method": "two_stage_mlp", "seed": j, "agent": two_stage_dirs(p4, mech, j)[1] / "final.pt",
            "predictor": ROOT / p4.predictor.controller_model} for j in range(int(p4.two_stage.n_seeds))]
    for r in joint_runs(p4, mech):
        if r["method"] in names:
            out.append({"method": r["method"], "seed": r["seed"], "agent": r["dir"] / "final.pt",
                        "predictor": r["dir"] / "predictor.pt", "dir": r["dir"]})
    return [a for a in out if a["agent"].exists()]


def shield_jobs(p4, p3, mech: str, agents: list[dict], n_ep: int, data, rate: float | None = None) -> tuple:
    """Shielded evaluation episodes (joint rollout, eps 0), thresholds from each agent's own predictor on the
    validation rows. -> (jobs, thresholds table)."""
    import json
    import torch
    from controller.evaluate import eval_seeds, scenarios
    from joint.trainer import runtime_dict
    from train_joint import shield_spec, val_probs
    cal = str(p4.predictor.controller_calibration)
    jobs, ths = [], []
    for a in agents:
        d = torch.load(a["agent"], map_location="cpu", weights_only=False)
        pd_ = torch.load(a["predictor"], map_location="cpu", weights_only=False)
        sh = shield_spec(p4, mech, val_probs(pd_, data, cal), data.val.y, rate)
        ths.append({"method": a["method"], "seed": a["seed"], **sh["thresholds"]})
        pay = runtime_dict(pd_, {k: v.numpy() for k, v in pd_["state_dict"].items()})
        name = f"{a['method']}+shield_seed{a['seed']}" if rate is None else \
            f"{a['method']}+shield{rate:g}_seed{a['seed']}"
        spec = {"name": name, "kind": "joint_weights", "agent_cfg": d["agent"]["cfg"],
                "weights": {k: v.numpy() for k, v in d["agent"]["net"].items()}, "normalizer": d["normalizer"],
                "eps": 0.0, "seed": 0, "predictor": pay, "shield": sh}
        key = "|".join([name, _sha1(a["agent"]), _sha1(a["predictor"]), json.dumps(sh, sort_keys=True), mech])
        for sc in scenarios(p3):
            for s in eval_seeds(p3, sc)[:n_ep]:
                jobs.append({"mech": mech, "scenario": sc, "spec": spec, "seed": s,
                             "key": f"{key}|{sc['name']}|{s}"})
    return jobs, pd.DataFrame(ths)


def seed_level(e: pd.DataFrame, method: str, ref: str) -> dict:
    """Training seed as the unit: per-seed mean cost (over all evaluation episodes), paired over seeds."""
    g = e[e.method.isin([method, ref])].groupby(["method", "train_seed"]).total_cost_per_ue_min.mean().unstack(0)
    d = (g[method] - g[ref]).dropna()
    t = stats.ttest_1samp(d, 0.0) if len(d) > 1 else None
    return {"method": method, "n_seeds": len(d), "seed_diffs": " ".join(f"{x:+.2f}" for x in d),
            "mean_diff": d.mean(), "t_p": np.nan if t is None else t.pvalue,
            "wilcoxon_p": stats.wilcoxon(d).pvalue if len(d) > 1 and (d != 0).any() else np.nan}


def training_curves(p4, mech: str) -> pd.DataFrame:
    """Per-round training cost of the reference (stage A + B curves) and of the shield-trained runs."""
    rows = []
    for j in range(int(p4.two_stage.n_seeds)):
        f = two_stage_dirs(p4, mech, j)[1] / "curve.csv"
        if f.exists():
            c = pd.read_csv(f)
            rows += [{"method": "two_stage_mlp", "seed": j, **r} for r in c.to_dict("records")]
    for r in joint_runs(p4, mech):
        if r["method"] == str(p4.shield.train_from_scratch.method_name):
            c = pd.read_csv(r["dir"] / "curve.csv")
            rows += [{"method": r["method"], "seed": r["seed"], **x} for x in c.to_dict("records")]
    return pd.DataFrame(rows)


def step_m3(p4, p3, workers, log) -> None:
    import torch
    from controller.evaluate import aggregate_over_scenarios, run_jobs
    from joint.data import load_label_data
    from joint.predictor import FeatureScaler
    from joint.rollout import run_joint_jobs_cached
    n_ep = int(p4.two_stage.eval_episodes_per_scenario)
    out = ROOT / p4.output_dir / "m3"
    out.mkdir(parents=True, exist_ok=True)
    level = 0.95
    mets = ["total_cost_per_ue_min", "rlf_per_ue_min", "too_late_per_ue_min", "too_early_per_ue_min",
            "wrong_cell_per_ue_min", "ping_pong_per_ue_min", "hof_per_ue_min", "ho_per_ue_s",
            "mean_throughput_Mbps", "total_interruption_ms_per_ue_s", "signalling_per_ue_s", "reserved_cells_avg"]
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    scaler = FeatureScaler.from_dict(base["scaler"])
    md = ["# Phase 4 M3: DW, E2E, ALT and the shield vs the two-stage reference", "",
          f"Version: {p4.version.simulator}; predictor data {p4.version.predictor_data}.", "",
          "Same stage-A checkpoint (round 15), same last rounds and budget, same evaluation episodes "
          f"({n_ep} per scenario, Phase 3 evaluation seeds) for every method. `+shield` = the same agent run with "
          f"the shield at evaluation (thresholds from its own predictor, false-block rate "
          f"{float(p4.shield.false_block_rate):g} on the validation rows). Paired differences: method minus "
          "reference (two_stage_mlp, unshielded), averaged over the method's training seeds per episode.", ""]
    pms, allth = [], []
    for mech in p4.two_stage.mechs:
        agents = m3_agents(p4, mech)
        joint_agents = [a for a in agents if a["method"] != "two_stage_mlp"]
        runs = [{"method": a["method"], "seed": a["seed"], "dir": a["dir"]} for a in joint_agents]
        log(f"evaluate m3 {mech}: {len(joint_agents)} joint agents unshielded, {len(agents)} shielded")
        new = pd.DataFrame(run_jobs(m2_jobs(p3, mech, runs, n_ep), workers, p3, progress=f"evaluate m3 {mech}"))
        data = load_label_data(p4, scaler, mech if str(p4.joint.label_rows) == "mechanism" else None)
        jobs, th = shield_jobs(p4, p3, mech, agents, n_ep, data)
        th.insert(0, "mech", mech)
        allth.append(th)
        shd = pd.DataFrame(run_joint_jobs_cached(jobs, workers, p3, ROOT / p4.output_dir / "job_cache_joint",
                                                 progress=f"evaluate m3 {mech} shielded"))
        new = pd.concat([new, shd], ignore_index=True)
        new["version"] = p4.version.simulator
        new.to_csv(out / f"{mech}_episodes.csv", index=False)
        m1 = pd.read_csv(ROOT / p4.output_dir / "m1" / "two_stage_eval" / f"{mech}_episodes.csv")
        e = pd.concat([m1, new], ignore_index=True)
        e["method"] = e.controller.str.replace(r"_seed\d+$", "", regex=True)
        e["train_seed"] = pd.to_numeric(e.controller.str.extract(r"_seed(\d+)$")[0], errors="coerce")
        ov = aggregate_over_scenarios(e, ["method"], level, mets + ["shield_intervention_rate"])
        cols = ["method", "n"] + [c for m in mets + ["shield_intervention_rate"] for c in (m, m + "_ci") if c in ov]
        md += [f"## {mech.upper()}: per UE-minute (mean over scenarios ± 95 % CI)", "",
               ov[cols].round(3).to_string(index=False), ""]
        jm = sorted(m for m in e[e.controller.isin(new.controller.unique())].method.unique() if m != "two_stage_mlp")
        pr = pd.DataFrame([paired_same_seeds(e, m, "two_stage_mlp", level) for m in jm])
        md += ["Paired against the reference (episode level):", "",
               pr[["method", "train_seeds", "n_episodes", "method_minus_reference", "ci", "effect_size_dz",
                   "wilcoxon_p"]].round(4).to_string(index=False), ""]
        sl = pd.DataFrame([seed_level(e, m, "two_stage_mlp") for m in jm])
        md += ["Seed level (training seed = unit; per-seed mean over all evaluation episodes; method minus "
               "reference):", "", sl.round(4).to_string(index=False), ""]
        so = []
        for m in sorted(x for x in jm if not x.endswith("+shield")) + ["two_stage_mlp"]:
            if f"{m}+shield" in set(e.method):
                r = paired_same_seeds(e.assign(method=e.method.replace({f"{m}+shield": "S"})), "S", m, level)
                so.append({"method": m, "shield_minus_none": r["method_minus_reference"], "ci": r["ci"],
                           "effect_size_dz": r["effect_size_dz"], "wilcoxon_p": r["wilcoxon_p"],
                           "intervention_rate": float(e[e.method == f"{m}+shield"].shield_intervention_rate.mean())})
        md += ["Shield effect (same agent with minus without the shield):", "",
               pd.DataFrame(so).round(4).to_string(index=False), ""]
        sp = []
        for m in jm:
            for v, g in e.groupby("speed_kmh"):
                r = paired_same_seeds(g, m, "two_stage_mlp", level)
                sp.append({"method": m, "speed_kmh": v, "diff": r["method_minus_reference"], "ci": r["ci"],
                           "wilcoxon_p": r["wilcoxon_p"]})
        md += ["By speed (method minus reference):", "", pd.DataFrame(sp).round(4).to_string(index=False), ""]
        tc = training_curves(p4, mech)
        if (tc.method != "two_stage_mlp").any():
            tc.to_csv(out / f"{mech}_training_curves.csv", index=False)
            eps_r = int(p3.dqn.eps_decay_rounds)
            tc["phase"] = np.where(tc["round"] < eps_r, f"rounds 1-{eps_r} (exploring)", f"rounds {eps_r + 1}+")
            cols_t = [c for c in ("train_cost", "train_rlf_per_ue_min", "train_shield_intervention_rate")
                      if c in tc]
            g = tc.groupby(["method", "phase"])[cols_t].mean().round(3)
            md += ["Training (cost of the training episodes, mean over rounds and seeds; same training episodes; "
                   "the reference curves have no RLF column):", "", g.to_string(), ""]
        pm = predictor_metrics(p4, mech, [r for r in runs if (r["dir"] / "predictor.pt").exists()])
        pms.append(pm)
        pcols = ["macro_f1", "macro_pr_auc"] + [c for c in pm.columns if c.startswith("pr_auc_")] + \
                ["ece", "ece_temp", "ece_as_used", "nll_as_used"] + [c for c in pm.columns if c.startswith("mean_p_")]
        md += [f"Predictor on the {mech.upper()} test rows (mean over seeds; ece = raw output, ece_temp after "
               "refitting temperature, *_as_used = the calibrated probabilities the controller saw):", "",
               pm.groupby("method")[pcols].mean().round(4).to_string(), ""]
        th_g = th.groupby("method")[["theta_late", "theta_early", "val_fire_late_pos", "val_fire_early_pos"]].mean()
        md += ["Shield thresholds (mean over seeds; val_fire_*_pos = share of the targeted validation rows on which "
               "the rule fires):", "", th_g.round(4).to_string(), ""]
        (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    pd.concat(pms).to_csv(out / "predictor_metrics.csv", index=False)
    pd.concat(allth).to_csv(out / "shield_thresholds.csv", index=False)
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    log("evaluate m3 done")


# ------------------------------------------------------------------ milestone 4
def step_m4(p4, p3, workers, log, only: list[str] | None = None) -> None:
    import torch
    import m4_eval as M
    from controller.evaluate import eval_seeds, scenarios
    from joint.data import load_label_data
    from joint.predictor import FeatureScaler
    from train_joint import default_too_late_cost, gen_scenarios
    out = ROOT / p4.output_dir / "m4"
    (out / "diagnostics").mkdir(parents=True, exist_ok=True)
    ev, boot = p4.m4.eval, p4.m4.eval.bootstrap
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
    scaler = FeatureScaler.from_dict(base["scaler"])
    cache = {}

    def data_by_mech(mech):
        if mech not in cache:
            cache[mech] = load_label_data(p4, scaler, mech if str(p4.joint.label_rows) == "mechanism" else None)
        return cache[mech]

    def get(study, fn):
        f = out / f"{study}_episodes.csv"
        if (only is None or study in only) and not f.exists():
            d = fn()
            if len(d):
                d.to_csv(f, index=False)
        return M.tidy(pd.read_csv(f)) if f.exists() else pd.DataFrame()

    main = get("main", lambda: M.study_main(p4, p3, workers, log, data_by_mech))
    sweep = get("shield_sweep", lambda: M.study_shield_sweep(p4, p3, workers, log, data_by_mech))
    abl = get("ablations", lambda: M.study_ablations(p4, p3, workers, log))
    cost = get("cost", lambda: M.study_cost(p4, p3, workers, log))
    tr = get("transfer", lambda: M.study_transfer(p4, p3, workers, log))
    gen = get("generalization", lambda: M.study_generalization(p4, p3, workers, log))
    dg = out / "diagnostics"
    if only is None or "diagnostics" in only:
        M.predictor_diagnostics(p4, data_by_mech, dg)
        if not (dg / "decision_pairs.csv").exists():
            M.decision_examples(p4, p3, workers, dg, log)
        M.training_stability(p4, dg)
    write_m4_summary(p4, p3, out, main, sweep, abl, cost, tr, gen, log)
    log("evaluate m4 done")


def write_m4_summary(p4, p3, out, main, sweep, abl, cost, tr, gen, log) -> None:
    import m4_eval as M
    from controller.evaluate import eval_seeds, scenarios
    from train_joint import default_too_late_cost, gen_scenarios
    boot = p4.m4.eval.bootstrap
    C = "total_cost_per_ue_min"
    av_cols = [f"rlf_av_{c}_per_ue_min" for c in M.AV]
    kpis = [C, "rlf_per_ue_min"] + av_cols + ["too_late_per_ue_min", "too_early_per_ue_min", "wrong_cell_per_ue_min",
             "ping_pong_per_ue_min", "hof_per_ue_min", "ho_per_ue_s", "mean_throughput_Mbps",
             "total_interruption_ms_per_ue_s", "signalling_per_ue_s", "reserved_cells_avg", "policy_ms_per_decision",
             "shield_intervention_rate"]
    md = ["# Phase 4 M4: full evaluation, ablations, generalisation, diagnostics", "",
          f"Version: {p4.version.simulator}; predictor data {p4.version.predictor_data}.", "",
          "Differences are method minus reference on the same evaluation environments (scenario x evaluation seed), "
          "both averaged over the same training seeds. ci_t = t interval over environments; boot_lo/hi = "
          f"bootstrap over evaluation environments ({int(boot.n)} resamples, {boot.level:.0%}); dz = mean / sd of "
          "the environment differences; wilcoxon_p = signed-rank over environments; seed_t_p = t-test with the "
          "training seed as the unit.", ""]
    tables = {}
    seeds_sub = [int(s) for s in p4.m4.seeds]

    def cmp_rows(e, pairs, metric=C, seeds=None):
        return pd.DataFrame([M.compare(e, a, b, boot, metric, seeds) for a, b in pairs if a in set(e.method) and b in set(e.method)])

    cols_cmp = ["method", "vs", "train_seeds", "n_env", "mean_method", "mean_ref", "diff", "ci_t", "boot_lo", "boot_hi",
                "dz", "wilcoxon_p", "seed_diffs", "seed_t_p"]

    def show(df):
        return M.fmt(df[[c for c in cols_cmp if c in df]], 4) if len(df) else "(no runs)"

    # ---- main comparison and avoidability
    if len(main):
        m3 = []
        for mech in p4.two_stage.mechs:
            f = ROOT / p4.output_dir / "m3" / f"{mech}_episodes.csv"
            if f.exists():
                m3.append(M.tidy(pd.read_csv(f)))
        m3 = pd.concat(m3, ignore_index=True) if m3 else pd.DataFrame()
        md += ["## 1. Main comparison with avoidability classes (all mechanisms, 5 training seeds)", ""]
        allc, allav = [], []
        for mech in p4.two_stage.mechs:
            e = main[main.mech == mech]
            if not len(e):
                continue
            if len(m3):           # consistency: joint-path re-evaluation vs the M3 rows of the same agents
                a = e.set_index(["controller", "scenario", "seed"])[C]
                b = m3[m3.mech == mech].drop_duplicates(["controller", "scenario", "seed"]).set_index(["controller", "scenario", "seed"])[C]
                j = a.to_frame("m4").join(b.to_frame("m3"), how="inner")
                md += [f"{mech.upper()} consistency with M3 (same agents and episodes): {len(j)} episodes, max |diff| "
                       f"{(j.m4 - j.m3).abs().max():.2e}", ""]
            t = M.scen_mean(e, [k for k in kpis if k in e])
            t.insert(0, "mech", mech)
            allav.append(t)
            md += [f"### {mech.upper()}", "", M.fmt(t[["method", "n_episodes", C, C + "_ci", "rlf_per_ue_min"] +
                                                      [c for c in av_cols if c in t]], 3), ""]
            ms = sorted(m for m in e.method.unique() if m != "two_stage_mlp" and "+shield" not in m)
            pairs = [(m, "two_stage_mlp") for m in ms] + [(f"{m}+shield", m) for m in ("two_stage_mlp", "dw")]
            c1 = cmp_rows(e, pairs)
            c2 = cmp_rows(e, pairs, "rlf_av_avoidable_per_ue_min")
            for c_ in (c1, c2):
                c_.insert(0, "mech", mech)
            allc += [c1, c2]
            md += ["Total cost:", "", show(c1), "", "AVOIDABLE RLFs per UE-minute:", "", show(c2), ""]
        tables["main_table"] = pd.concat(allav, ignore_index=True)
        tables["main_comparisons"] = pd.concat(allc, ignore_index=True)

    # ---- shield sweep
    if len(sweep) and len(main):
        md += ["## 2. Shield threshold sweep (reference and DW; training seeds " + ",".join(map(str, p4.m4.eval.shield_sweep.seeds))
               + f", {int(p4.m4.eval.shield_sweep.episodes_per_scenario)} episodes per scenario)", ""]
        n_sw = int(p4.m4.eval.shield_sweep.episodes_per_scenario)
        keep = {(sc["name"], s) for sc in scenarios(p3) for s in eval_seeds(p3, sc)[:n_sw]}
        sub = main[np.array([(a, b) in keep for a, b in zip(main.scenario, main.seed)]) &
                   main.train_seed.isin([int(s) for s in p4.m4.eval.shield_sweep.seeds])]
        e = pd.concat([sub, sweep], ignore_index=True)
        rows = []
        for mech in p4.two_stage.mechs:
            em = e[e.mech == mech]
            for m in p4.m4.eval.shield_sweep.methods:
                lab = m
                variants = [lab] + sorted(v for v in em.method.unique() if v.startswith(lab + "+shield"))
                for v in variants:
                    r = M.compare(em, v, lab, boot) if v != lab else {"diff": 0.0}
                    x = em[em.method == v]
                    rate = 0.0 if v == lab else (float(p4.shield.false_block_rate) if v in (lab + "+shield", lab + "+shield_late_only")
                                                  else float(v.split("+shield")[1]))
                    rows.append({"mech": mech, "method": lab, "variant": v, "false_block_rate": rate,
                                 "cost": float(x[C].mean()), "rlf": float(x.rlf_per_ue_min.mean()),
                                 "avoidable_rlf": float(x.get("rlf_av_avoidable_per_ue_min", pd.Series(dtype=float)).mean()),
                                 "intervention_rate": float(x.shield_intervention_rate.mean()) if "shield_intervention_rate" in x else 0.0,
                                 "early_fired": float(x.shield_early_fired_rate.mean()) if "shield_early_fired_rate" in x else 0.0,
                                 "cost_vs_unshielded": r.get("diff"), "boot_lo": r.get("boot_lo"),
                                 "boot_hi": r.get("boot_hi"), "wilcoxon_p": r.get("wilcoxon_p")})
        sw = pd.DataFrame(rows)
        tables["shield_sweep"] = sw
        md += [M.fmt(sw, 3), ""]

    # ---- ablations
    md += ["## 3. Ablations (LTM, training seeds " + ",".join(map(str, seeds_sub)) + ")", ""]
    if len(abl) and len(main):
        e = pd.concat([main[(main.mech == str(p4.m4.ablation_mech))], abl], ignore_index=True)
        from train_joint import e2e_name, m3_lambda
        e2e = e2e_name(m3_lambda(p4))
        pairs = [(n, "two_stage_mlp") for n in p4.m4.ablations.keys()] + \
                [(n, e2e) for n, v in p4.m4.ablations.items() if v.base == "e2e"]
        ab = cmp_rows(e, pairs, seeds=seeds_sub)
        tables["ablations"] = ab
        md += ["E2E variants (lambda " + f"{m3_lambda(p4):g}" + ") and the reference with the non-distilled predictor:",
               "", show(ab), ""]
    m2f = ROOT / p4.output_dir / "m2" / f"{p4.m4.ablation_mech}_episodes.csv"
    m1f = ROOT / p4.output_dir / "m1" / "two_stage_eval" / f"{p4.m4.ablation_mech}_episodes.csv"
    if m2f.exists() and m1f.exists():
        e = M.tidy(pd.concat([pd.read_csv(m1f), pd.read_csv(m2f)], ignore_index=True))
        lam = cmp_rows(e, [(f"e2e_lam{float(l):g}", "two_stage_mlp") for l in p4.e2e.lambdas],
                       seeds=[int(s) for s in p4.e2e.sweep_seeds])
        tables["lambda_sweep"] = lam
        md += ["Lambda sweep (M2 runs, seeds " + ",".join(map(str, p4.e2e.sweep_seeds)) + "; lambda chosen on validation "
               "cost, M2):", "", show(lam), ""]
    pr = ROOT / p4.output_dir / "m1" / "predictor" / "summary.csv"
    if pr.exists():
        ps = pd.read_csv(pr)
        md += ["Distillation on / off (M1 predictor, test split, 5 seeds):", "",
               M.fmt(ps[[c for c in ("model", "macro_f1", "macro_f1_ci", "macro_pr_auc", "ece_temp", "nll_temp")
                         if c in ps]], 4), ""]

    # ---- cost-matrix variants
    if len(cost):
        dflt = default_too_late_cost(p3, p4)
        md += [f"## 4. TOO_LATE cost variants (LTM; default {dflt:g}; each run trained and scored under its cost)", ""]
        rows = []
        main_l = main[main.mech == str(p4.m4.cost.mech)] if len(main) else pd.DataFrame()
        for c in [dflt] + [float(x) for x in p4.m4.cost.too_late_costs]:
            e = cost[cost.eval_too_late_cost == c]
            if c == dflt and len(main_l):
                e = pd.concat([e, main_l], ignore_index=True)
                pairs = [(f"dwcm_tl{c:g}", "two_stage_mlp"), ("dw", "two_stage_mlp")]
            else:
                pairs = [(f"dwcm_tl{c:g}", f"ref_tl{c:g}"), (f"ref_tl{c:g}", f"two_stage_mlp_trained_tl{dflt:g}"),
                         (f"dwcm_tl{c:g}", f"dw_trained_tl{dflt:g}"), (f"dw_trained_tl{dflt:g}", f"two_stage_mlp_trained_tl{dflt:g}")]
            r = cmp_rows(e, pairs, seeds=seeds_sub)
            r.insert(0, "too_late_cost", c)
            rows.append(r)
        ct = pd.concat(rows, ignore_index=True)
        tables["cost_ablation"] = ct
        md += [show(ct) if not len(ct) else M.fmt(ct[["too_late_cost"] + [c for c in cols_cmp if c in ct]], 4), ""]

    # ---- transfer
    if len(tr):
        md += [f"## 5. Transfer {p4.m4.transfer['from'].upper()} -> {p4.m4.transfer.to.upper()} (zero-shot: seeds "
               + ",".join(map(str, p4.m4.transfer.zero_shot_seeds)) + "; fine-tuned "
               + f"{int(p4.m4.transfer.finetune_rounds)} rounds: seeds " + ",".join(map(str, seeds_sub)) + ")", ""]
        e = pd.concat([tr, main[main.mech == str(p4.m4.transfer.to)]], ignore_index=True) if len(main) else tr
        pairs = [("zs_dw", "zs_ref"), ("dw_ft", "ref_ft"), ("zs_ref", "two_stage_mlp"), ("zs_dw", "dw"),
                 ("ref_ft", "two_stage_mlp"), ("dw_ft", "dw")]
        t = cmp_rows(e, pairs)
        tables["transfer"] = t
        md += [M.fmt(M.scen_mean(e[e.method.isin(["zs_ref", "zs_dw", "ref_ft", "dw_ft", "two_stage_mlp", "dw"])],
                                 [C, "rlf_per_ue_min"])), "", show(t), ""]

    # ---- generalisation
    if len(gen):
        g = p4.m4.generalization
        md += [f"## 6. Generalisation ({str(g.mech).upper()}, training seeds " + ",".join(map(str, seeds_sub)) + ")", ""]
        rows = []
        full = main[main.mech == str(g.mech)] if len(main) else pd.DataFrame()
        for split in g.splits.keys():
            seen = set(gen_scenarios(p4, p3, split))
            e = pd.concat([gen[gen.method.str.startswith(split + "_")], full], ignore_index=True)
            for part, cond in (("unseen", ~e.scenario.isin(seen)), ("seen", e.scenario.isin(seen))):
                sub = e[cond]
                r = cmp_rows(sub, [(f"{split}_dw", f"{split}_ref"), (f"{split}_ref", "two_stage_mlp"), (f"{split}_dw", "dw")],
                             seeds=seeds_sub)
                r.insert(0, "scenarios", part)
                r.insert(0, "split", split)
                rows.append(r)
        gt = pd.concat(rows, ignore_index=True)
        tables["generalization"] = gt
        md += ["Unseen = scenarios outside the split's training set. Rows 2-3: the split-trained agent minus the agent "
               "trained on every scenario (same method).", "",
               M.fmt(gt[["split", "scenarios"] + [c for c in cols_cmp if c in gt]], 4), ""]

    # ---- compute
    rows = []
    base = ROOT / p4.output_dir
    for f in (base / str(p4.joint.methods_dir)).glob("*/*/seed*/curve.csv"):
        c = pd.read_csv(f)
        c = c[c["round"] >= int(p4.two_stage.split_round)]
        rows.append({"method": f.parts[-4], "mech": f.parts[-3], "wall_s_per_round": c.wall_s.mean()})
    for f in (base / "two_stage" / "ref").glob("*/seed*/curve.csv"):
        c = pd.read_csv(f)
        c = c[c["round"] >= int(p4.two_stage.split_round)]
        rows.append({"method": "two_stage_mlp", "mech": f.parts[-3], "wall_s_per_round": c.wall_s.mean()})
    comp = pd.DataFrame(rows).groupby(["mech", "method"]).wall_s_per_round.mean().reset_index()
    if len(main):
        inf = main.groupby(["mech", "method"]).policy_ms_per_decision.mean().reset_index()
        comp = comp.merge(inf.replace({"method": {}}), on=["mech", "method"], how="outer")
    tables["compute"] = comp
    md += ["## 7. Compute", "", "wall_s_per_round = training rounds 16-20, mean over seeds (runs of one batch share the "
           "CPU: compare within a mechanism and batch); policy_ms_per_decision = evaluation, joint rollout "
           "(network + predictor + shield).", "", M.fmt(comp, 2), ""]

    # ---- diagnostics
    dg = out / "diagnostics"
    if (dg / "class_probability_shift.csv").exists():
        s = pd.read_csv(dg / "class_probability_shift.csv")
        cls = [c[len("mean_p_"):] for c in s.columns if c.startswith("mean_p_")]
        g = s.groupby(["mech", "method"])[[f"mean_p_{c}" for c in cls] + [f"mean_abs_dp_{c}" for c in cls]].mean()
        md += ["## 8. Diagnostics", "", "Class probabilities on the test rows (calibrated output; mean_abs_dp = mean "
               "|p - p_M1| per row):", "", g.round(4).to_string(), ""]
        cm = pd.read_csv(dg / "confusion_matrices.csv")
        cm = cm.groupby(["mech", "method", "true", "pred"]).n.sum().reset_index()
        rec = cm.assign(rate=cm.n / cm.groupby(["mech", "method", "true"]).n.transform("sum"))
        diag = rec[rec.true == rec.pred].pivot_table(index=["mech", "method"], columns="true", values="rate")
        md += ["Recall per true class (argmax of the calibrated output; full matrices in diagnostics/confusion_matrices.csv):",
               "", diag.round(3).to_string(), ""]
    if (dg / "decision_pairs.csv").exists():
        d = pd.read_csv(dg / "decision_pairs.csv")
        d["dw_failed"] = d.dw_outcomes.fillna("").apply(lambda x: any(o and o != "SUCCESS" for o in str(x).split(",")))
        md += [f"Decisions where DW and the reference choose differently (DW agent's episodes, "
               f"{p4.m4.eval.diagnostics.decision_mech.upper()} at {p4.m4.eval.diagnostics.decision_speeds} km/h; the "
               "reference's choice evaluated on the same situation with its own probabilities; only DW's outcome is "
               f"observed): {len(d)} decisions, differ on {100 * d.differ.mean():.1f} %. DW outcome with a failure: "
               f"{100 * d[d.differ].dw_failed.mean():.1f} % where they differ vs {100 * d[~d.differ].dw_failed.mean():.1f} % "
               "where they agree.", ""]
        dd = d[d.differ].assign(has=d.dw_outcomes.notna() & (d.dw_outcomes.fillna("") != ""))
        ex = pd.concat([dd[dd.has], dd[~dd.has]]).head(int(p4.m4.eval.diagnostics.n_examples))
        md += [M.fmt(ex[["scenario", "ue", "t_s", "dw_action", "ref_action", "p_dw_TOO_LATE", "p_m1_TOO_LATE",
                         "p_dw_PING_PONG", "p_m1_PING_PONG", "dw_outcomes"]], 3), ""]
    if (dg / "training_curves_all.csv").exists():
        t = pd.read_csv(dg / "training_curves_all.csv")
        t["family"] = t.run.str.replace(r"/seed\d+$", "", regex=True)
        agg = {"loss": ["mean", "max"], "train_cost": "mean"}
        for c in ("pred_grad_norm", "alt_pred_loss", "ce_loss"):
            if c in t:
                agg[c] = ["mean", "max"]
        st = t[t["round"] >= int(p4.two_stage.split_round)].groupby("family").agg(agg)
        nonfinite = int((~np.isfinite(t.loss.dropna())).sum())
        md += [f"Training stability (rounds 16-20; non-finite losses: {nonfinite}):", "", st.round(3).to_string(), ""]
    for k, v in tables.items():
        v.to_csv(out / f"{k}.csv", index=False)
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["two_stage", "m2", "m3", "m4"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--studies", nargs="*", default=None, help="m4: evaluate only these studies (others: read if present)")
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
    elif a.step == "m3":
        step_m3(p4, phase3_config(p4, a.smoke), a.workers, log)
    elif a.step == "m4":
        step_m4(p4, phase3_config(p4, a.smoke), a.workers, log, a.studies)


if __name__ == "__main__":
    main()

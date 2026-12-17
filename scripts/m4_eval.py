"""Phase 4 milestone 4 evaluation (scripts/evaluate_joint.py --step m4; config m4.eval).

Every agent runs through the joint rollout (joint_weights spec: its Q-network, normaliser and own predictor; with or
without the shield) on the Phase 3 evaluation seeds, with the episode cache results/phase4/job_cache_joint (keys
tagged "m4|"). Rows carry the RLFs per UE-minute by avoidability class (controller.rollout, sim-v2b).

Outputs in results/phase4/m4/: <study>_episodes.csv, <study>_*.csv tables, summary.md, diagnostics/.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
AV = ["avoidable", "late_onset", "marginal", "unavoidable", "unknown"]


# ------------------------------------------------------------------ jobs
def _sha1(path: pathlib.Path) -> str:
    import hashlib
    return hashlib.sha1(pathlib.Path(path).read_bytes()).hexdigest()


def agent_jobs(p4, p3, mech: str, agents: list[dict], n_ep: int, tag: str, shield: dict | None = None,
               data=None, p3_job=None) -> tuple[list[dict], pd.DataFrame]:
    """agents: [{label, seed, agent, predictor, normalizer (optional override: transfer)}].
    shield: None | {"rate": r, "early_off": bool} (thresholds from each agent's predictor on data.val).
    p3_job: a per-job config (cost variants). -> (jobs, thresholds)."""
    import torch
    from controller.evaluate import eval_seeds, scenarios
    from joint.trainer import runtime_dict
    from train_joint import shield_spec, val_probs
    cal = str(p4.predictor.controller_calibration)
    jobs, ths = [], []
    for a in agents:
        d = torch.load(a["agent"], map_location="cpu", weights_only=False)
        pdict = torch.load(a["predictor"], map_location="cpu", weights_only=False)
        spec = {"name": f"{a['label']}_seed{a['seed']}", "kind": "joint_weights", "agent_cfg": d["agent"]["cfg"],
                "weights": {k: v.numpy() for k, v in d["agent"]["net"].items()},
                "normalizer": a.get("normalizer") or d["normalizer"], "eps": 0.0, "seed": 0,
                "predictor": runtime_dict(pdict, {k: v.numpy() for k, v in pdict["state_dict"].items()})}
        key = [tag, spec["name"], _sha1(a["agent"]), _sha1(a["predictor"]), mech]
        if a.get("normalizer"):
            key.append(json.dumps(a["normalizer"], sort_keys=True, default=float)[:2000])
        if shield is not None:
            sh = shield_spec(p4, mech, val_probs(pdict, data, cal), data.val.y, float(shield["rate"]))
            if shield.get("early_off"):
                sh["thresholds"]["theta_early"] = float("inf")
            ths.append({"label": a["label"], "seed": a["seed"], **sh["thresholds"]})
            spec["shield"] = sh
            key.append(json.dumps(sh, sort_keys=True, default=str))
        k = "m4|" + "|".join(key)
        for sc in scenarios(p3):
            for s in eval_seeds(p3, sc)[:n_ep]:
                j = {"mech": mech, "scenario": sc, "spec": spec, "seed": s, "key": f"{k}|{sc['name']}|{s}"}
                if p3_job is not None:
                    j["p3"] = p3_job.to_dict()
                jobs.append(j)
    return jobs, pd.DataFrame(ths)


def run(p4, p3, jobs, workers, progress) -> pd.DataFrame:
    from joint.rollout import run_joint_jobs_cached
    if not jobs:
        return pd.DataFrame()
    df = pd.DataFrame(run_joint_jobs_cached(jobs, workers, p3, ROOT / p4.output_dir / "job_cache_joint", progress))
    df["version"] = p4.version.simulator
    return df


def tidy(e: pd.DataFrame) -> pd.DataFrame:
    e = e.copy()
    e["method"] = e.controller.str.replace(r"_seed\d+$", "", regex=True)
    e["train_seed"] = pd.to_numeric(e.controller.str.extract(r"_seed(\d+)$")[0], errors="coerce")
    return e


# ------------------------------------------------------------------ statistics
def env_means(e: pd.DataFrame, method: str, seeds, metric: str) -> pd.Series:
    """Per evaluation environment (scenario, seed): mean over the given training seeds."""
    s = e[(e.method == method) & e.train_seed.isin(seeds)]
    return s.groupby(["scenario", "seed"])[metric].mean()


def compare(e: pd.DataFrame, method: str, ref: str, boot, metric: str = "total_cost_per_ue_min",
            seeds=None) -> dict:
    """Method minus reference on the same environments, both averaged over the same training seeds:
    t CI, bootstrap-over-environments CI, Wilcoxon signed-rank, dz; and the seed-level test."""
    if seeds is None:
        seeds = sorted(set(e[e.method == method].train_seed.dropna()) & set(e[e.method == ref].train_seed.dropna()))
    a, b = env_means(e, method, seeds, metric), env_means(e, ref, seeds, metric)
    d = (a - b).dropna()
    n = len(d)
    out = {"method": method, "vs": ref, "metric": metric, "train_seeds": ",".join(str(int(x)) for x in seeds),
           "n_env": n, "mean_method": float(a.mean()), "mean_ref": float(b.mean()), "diff": float(d.mean()) if n else np.nan}
    if n < 2:
        return out
    sd = d.std(ddof=1)
    out["ci_t"] = float(stats.t.ppf(0.5 + boot.level / 2, n - 1) * sd / np.sqrt(n))
    rng = np.random.default_rng(int(boot.seed))
    bs = d.to_numpy()[rng.integers(0, n, size=(int(boot.n), n))].mean(1)
    lo, hi = np.quantile(bs, [(1 - boot.level) / 2, (1 + boot.level) / 2])
    out.update(boot_lo=float(lo), boot_hi=float(hi), dz=float(d.mean() / sd) if sd > 0 else np.nan,
               wilcoxon_p=float(stats.wilcoxon(d).pvalue) if (d != 0).any() and n > 5 else np.nan)
    g = e[e.method.isin([method, ref]) & e.train_seed.isin(seeds)].groupby(["method", "train_seed"])[metric].mean().unstack(0)
    if method in g and ref in g:
        sdiff = (g[method] - g[ref]).dropna()
        out["seed_diffs"] = " ".join(f"{x:+.2f}" for x in sdiff)
        out["seed_t_p"] = float(stats.ttest_1samp(sdiff, 0.0).pvalue) if len(sdiff) > 1 else np.nan
    return out


def scen_mean(e: pd.DataFrame, metrics: list[str], by="method") -> pd.DataFrame:
    """Mean over scenarios (each scenario's mean over episodes and seeds) ± 95 % t CI over scenarios."""
    g = e.groupby([by, "scenario"])[metrics].mean()
    rows = []
    for m, x in g.groupby(level=0):
        r = {by: m, "n_episodes": int((e[by] == m).sum())}
        for c in metrics:
            v = x[c].dropna()
            r[c] = v.mean()
            r[c + "_ci"] = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def fmt(df: pd.DataFrame, digits: int = 3) -> str:
    return df.round(digits).to_string(index=False)


# ------------------------------------------------------------------ agent lists
def main_agents(p4, mech: str, methods: list[str]) -> list[dict]:
    from train_joint import e2e_name, joint_dir, m3_lambda, two_stage_dirs
    names = {"dw": "dw", "e2e": e2e_name(m3_lambda(p4)), "alt": "alt"}
    out = []
    for m in methods:
        for j in range(int(p4.two_stage.n_seeds)):
            if m == "two_stage_mlp":
                a, pr = two_stage_dirs(p4, mech, j)[1] / "final.pt", ROOT / p4.predictor.controller_model
            else:
                dd = joint_dir(p4, names[m], mech, j)
                a, pr = dd / "final.pt", dd / "predictor.pt"
            if a.exists() and pr.exists():
                out.append({"label": names.get(m, m), "seed": j, "agent": a, "predictor": pr})
    return out


def run_agents(p4, study, name, mech, seeds) -> list[dict]:
    from train_joint import m4_dir
    out = []
    for j in seeds:
        dd = m4_dir(p4, study, name, mech, j)
        pr = dd / "predictor.pt"
        if (dd / "final.pt").exists() and pr.exists():
            out.append({"label": name.replace("/", "_"), "seed": j, "agent": dd / "final.pt", "predictor": pr})
    return out


# ------------------------------------------------------------------ studies
def study_main(p4, p3, workers, log, data_by_mech) -> pd.DataFrame:
    """All mechanisms: reference / DW / E2E / ALT unshielded, reference / DW shielded (rate = default), with
    avoidability counts."""
    ev = p4.m4.eval
    n_ep = int(ev.episodes_per_scenario)
    rows = []
    for mech in p4.two_stage.mechs:
        ag = main_agents(p4, mech, list(ev.avoidability.methods))
        jobs, _ = agent_jobs(p4, p3, mech, ag, n_ep, "main")
        sh_ag = [{**a, "label": a["label"] + "+shield"} for a in ag if a["label"] in list(ev.avoidability.shielded)]
        sj, _ = agent_jobs(p4, p3, mech, sh_ag, n_ep, "main", {"rate": float(p4.shield.false_block_rate)},
                           data_by_mech(mech))
        log(f"m4 main {mech}: {len(jobs)} unshielded + {len(sj)} shielded episodes")
        rows.append(run(p4, p3, jobs + sj, workers, f"m4 main {mech}"))
    return pd.concat(rows, ignore_index=True)


def study_shield_sweep(p4, p3, workers, log, data_by_mech) -> pd.DataFrame:
    sw = p4.m4.eval.shield_sweep
    n_ep = int(sw.episodes_per_scenario)
    seeds = [int(s) for s in sw.seeds]
    rows = []
    for mech in p4.two_stage.mechs:
        ag = [a for a in main_agents(p4, mech, list(sw.methods)) if a["seed"] in seeds]
        jobs = []
        for r in p4.shield.sweep_false_block_rates:
            if float(r) == float(p4.shield.false_block_rate):
                continue                    # rate-default rows: study_main (same episodes, subset)
            jobs += agent_jobs(p4, p3, mech, [{**a, "label": f"{a['label']}+shield{float(r):g}"} for a in ag], n_ep,
                               "sweep", {"rate": float(r)}, data_by_mech(mech))[0]
        if bool(sw.early_off):
            jobs += agent_jobs(p4, p3, mech, [{**a, "label": f"{a['label']}+shield_late_only"} for a in ag], n_ep,
                               "sweep", {"rate": float(p4.shield.false_block_rate), "early_off": True},
                               data_by_mech(mech))[0]
        log(f"m4 shield sweep {mech}: {len(jobs)} episodes")
        rows.append(run(p4, p3, jobs, workers, f"m4 shield sweep {mech}"))
    return pd.concat(rows, ignore_index=True)


def study_ablations(p4, p3, workers, log) -> pd.DataFrame:
    m4 = p4.m4
    mech, seeds = str(m4.ablation_mech), [int(s) for s in m4.seeds]
    jobs = []
    for name in m4.ablations.keys():
        jobs += agent_jobs(p4, p3, mech, run_agents(p4, "ablations", name, mech, seeds),
                           int(m4.eval.episodes_per_scenario), "ablation")[0]
    log(f"m4 ablations: {len(jobs)} episodes")
    return run(p4, p3, jobs, workers, "m4 ablations")


def study_cost(p4, p3, workers, log) -> pd.DataFrame:
    from train_joint import cost_variant, default_too_late_cost
    from controller.evaluate import scenarios  # noqa: F401
    m4 = p4.m4
    mech, seeds = str(m4.cost.mech), [int(s) for s in m4.seeds]
    dflt = default_too_late_cost(p3, p4)
    rows = []
    for cost in [dflt] + [float(x) for x in m4.cost.too_late_costs]:
        p3c = cost_variant(p4, p3, cost)
        names = [f"dwcm_tl{cost:g}"] + ([] if cost == dflt else [f"ref_tl{cost:g}"])
        ag = [a for nm in names for a in run_agents(p4, "cost", nm, mech, seeds)]
        if cost != dflt:            # the default-trained reference / DW scored under this cost too
            ag += [{**a, "label": f"{a['label']}_trained_tl{dflt:g}"}
                   for a in main_agents(p4, mech, ["two_stage_mlp", "dw"]) if a["seed"] in seeds]
        jobs = agent_jobs(p4, p3, mech, ag, int(m4.eval.episodes_per_scenario), f"cost{cost:g}",
                          p3_job=None if cost == dflt else p3c)[0]
        log(f"m4 cost tl{cost:g}: {len(jobs)} episodes")
        d = run(p4, p3, jobs, workers, f"m4 cost tl{cost:g}")
        d["eval_too_late_cost"] = cost
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def study_transfer(p4, p3, workers, log) -> pd.DataFrame:
    import torch
    from controller.train import transfer_normalizer
    from train_joint import joint_dir, two_stage_dirs
    t = p4.m4.transfer
    src, dst = str(t["from"]), str(t.to)
    ag = []
    for j in [int(s) for s in t.zero_shot_seeds]:
        for meth in t.methods:
            dd = two_stage_dirs(p4, src, j)[1] if meth == "ref" else joint_dir(p4, "dw", src, j)
            pr = ROOT / p4.predictor.controller_model if meth == "ref" else dd / "predictor.pt"
            if not (dd / "final.pt").exists():
                continue
            d = torch.load(dd / "final.pt", map_location="cpu", weights_only=False)
            ag.append({"label": f"zs_{meth}", "seed": j, "agent": dd / "final.pt", "predictor": pr,
                       "normalizer": transfer_normalizer(d["acfg"], d["normalizer"], p3, dst, workers)})
    for meth in t.methods:
        ag += run_agents(p4, "transfer", f"{meth}_ft", dst, [int(s) for s in p4.m4.seeds])
    jobs = agent_jobs(p4, p3, dst, ag, int(p4.m4.eval.episodes_per_scenario), "transfer")[0]
    log(f"m4 transfer {src}->{dst}: {len(jobs)} episodes")
    return run(p4, p3, jobs, workers, "m4 transfer")


def study_generalization(p4, p3, workers, log) -> pd.DataFrame:
    g = p4.m4.generalization
    mech, seeds = str(g.mech), [int(s) for s in p4.m4.seeds]
    ag = [a for split in g.splits.keys() for meth in g.methods
          for a in run_agents(p4, "generalization", f"{split}/{meth}", mech, seeds)]
    jobs = agent_jobs(p4, p3, mech, ag, int(p4.m4.eval.episodes_per_scenario), "generalization")[0]
    log(f"m4 generalization: {len(jobs)} episodes")
    return run(p4, p3, jobs, workers, "m4 generalization")


# ------------------------------------------------------------------ diagnostics
def predictor_diagnostics(p4, data_by_mech, out: pathlib.Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per mechanism and method: mean calibrated probability per class and mean |change| vs the M1 predictor on the
    test rows; confusion matrices (argmax of the calibrated output) before / after joint training."""
    import torch
    from joint.dw import calibrated_probs
    from joint.predictor import MLPPredictor
    cal = str(p4.predictor.controller_calibration)
    shift, conf = [], []
    base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)

    def probs(d, X):
        m = MLPPredictor(len(d["columns"]), list(d["hidden"]), len(d["classes"]), float(d["dropout"]))
        m.load_state_dict(d["state_dict"])
        return calibrated_probs(m, X, d["calibration"][cal]).numpy()

    for mech in p4.two_stage.mechs:
        data = data_by_mech(mech)
        X, y, cls = data.test.X, data.test.y, data.classes
        P0 = probs(base, X)
        items = [("m1_predictor", -1, base)] + [(a["label"], a["seed"], torch.load(a["predictor"], map_location="cpu",
                                                                                   weights_only=False))
                                               for a in main_agents(p4, mech, ["dw", "e2e", "alt"])]
        for lab, seed, d in items:
            P = P0 if seed < 0 else probs(d, X)
            r = {"mech": mech, "method": lab, "seed": seed}
            for k, c in enumerate(cls):
                r[f"mean_p_{c}"] = float(P[:, k].mean())
                r[f"mean_abs_dp_{c}"] = float(np.abs(P[:, k] - P0[:, k]).mean())
                r[f"mean_dp_{c}_on_true_{c}"] = float((P[y == k, k] - P0[y == k, k]).mean()) if (y == k).any() else np.nan
            shift.append(r)
            pred = P.argmax(1)
            for a_, ca in enumerate(cls):
                for b_, cb in enumerate(cls):
                    conf.append({"mech": mech, "method": lab, "seed": seed, "true": ca, "pred": cb,
                                 "n": int(((y == a_) & (pred == b_)).sum())})
    s, c = pd.DataFrame(shift), pd.DataFrame(conf)
    s.to_csv(out / "class_probability_shift.csv", index=False)
    c.to_csv(out / "confusion_matrices.csv", index=False)
    return s, c


def decision_examples(p4, p3, workers, out: pathlib.Path, log) -> pd.DataFrame:
    """DW agent episodes (its own predictor); at every decision the reference agent's greedy action on the same
    situation (same non-predictor state, its own M1 probabilities). Rows: decisions, both actions, DW's outcome."""
    import torch
    from controller.actions import ActionSpace
    from controller.agents import QNet
    from controller.evaluate import eval_seeds, scenarios
    from joint.rollout import predictor_from_spec, run_joint_jobs
    from joint.trainer import runtime_dict
    from train_joint import joint_dir, two_stage_dirs
    dg = p4.m4.eval.diagnostics
    mech = str(dg.decision_mech)
    rows = []
    for j in [int(s) for s in dg.decision_seeds]:
        dw_dir = joint_dir(p4, "dw", mech, j)
        ag = {"label": "dw", "seed": j, "agent": dw_dir / "final.pt", "predictor": dw_dir / "predictor.pt"}
        jobs = [x for x in agent_jobs(p4, p3, mech, [ag], 1, "decisions")[0]
                if x["scenario"]["speed_kmh"] in [float(v) for v in dg.decision_speeds]]
        for x in jobs:
            x["keep_transitions"] = True
        res = run_joint_jobs(jobs, workers, p3)
        ref = torch.load(two_stage_dirs(p4, mech, j)[1] / "final.pt", map_location="cpu", weights_only=False)
        dw = torch.load(dw_dir / "final.pt", map_location="cpu", weights_only=False)
        nets = {}
        for k, d in (("ref", ref), ("dw", dw)):
            c = d["agent"]["cfg"]
            n = QNet(c["state_dim"], c["n_actions"], c["hidden"], c["dueling"])
            n.load_state_dict(d["agent"]["net"])
            n.eval()
            nets[k] = n
        base = torch.load(ROOT / p4.predictor.controller_model, map_location="cpu", weights_only=False)
        m1 = predictor_from_spec(runtime_dict(base, {k: v.numpy() for k, v in base["state_dict"].items()}), p3)
        m1.set_frozen(True)
        P = len(base["classes"])
        mu = np.asarray(dw["normalizer"]["mean"][:P], np.float32)
        sd = np.asarray(dw["normalizer"]["std"][:P], np.float32)
        same_norm = np.allclose(np.asarray(ref["normalizer"]["mean"]), np.asarray(dw["normalizer"]["mean"]))
        acts = ActionSpace(p3, mech)
        names = [d.name for d in acts.dims]
        for job, r in zip(jobs, res):
            for t in r["transitions"]:
                s = np.asarray(t.state, np.float32)
                x = torch.as_tensor(np.asarray(t.raw, np.float32))[None]
                with torch.no_grad():
                    p_ref = m1(x).exp().numpy()[0]
                s_ref = s.copy()
                s_ref[:P] = (p_ref - mu) / sd
                with torch.no_grad():
                    q_dw = nets["dw"](torch.as_tensor(s)[None]).numpy()[0]
                    q_ref = nets["ref"](torch.as_tensor(s_ref)[None]).numpy()[0]
                p_dw = s[:P] * sd + mu
                a_ref = int(q_ref.argmax())
                rows.append({"train_seed": j, "scenario": job["scenario"]["name"], "eval_seed": job["seed"],
                             "ue": t.agent, "t_s": t.t_s, "a_dw": int(t.action), "a_ref": a_ref,
                             "differ": int(t.action) != a_ref,
                             "dw_action": dict(zip(names, acts.table[int(t.action)])),
                             "ref_action": dict(zip(names, acts.table[a_ref])),
                             **{f"p_dw_{c}": float(p_dw[k]) for k, c in enumerate(base["classes"])},
                             **{f"p_m1_{c}": float(p_ref[k]) for k, c in enumerate(base["classes"])},
                             "dw_outcomes": ",".join(t.outcomes), "dw_reward": float(t.reward),
                             "same_normalizer": bool(same_norm)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "decision_pairs.csv", index=False)
    log(f"m4 decision diagnostics: {len(df)} decisions, differ on {100 * df.differ.mean():.1f} %")
    return df


def training_stability(p4, out: pathlib.Path) -> pd.DataFrame:
    """Per-round loss / predictor gradient norm / validation cost of every joint run (M2, M3, M4 studies)."""
    rows = []
    base = ROOT / p4.output_dir
    for f in list((base / str(p4.joint.methods_dir)).glob("*/*/seed*/curve.csv")) + \
            list((base / "m4" / "runs").glob("**/seed*/curve.csv")):
        rel = f.relative_to(base).parts
        c = pd.read_csv(f)
        c["run"] = "/".join(rel[:-1])
        rows.append(c)
    for mech in p4.two_stage.mechs:
        for j in range(int(p4.two_stage.n_seeds)):
            f = base / "two_stage" / "ref" / mech / f"seed{j}" / "curve.csv"
            if f.exists():
                c = pd.read_csv(f)
                c["run"] = f"two_stage/ref/{mech}/seed{j}"
                rows.append(c)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "training_curves_all.csv", index=False)
    return df

"""Phase 3 milestone 4: full evaluation of the M3 agents, gamma / predictor study, generalisation, A3 -> LTM transfer.

Steps (each skips finished work, so re-running the same command resumes):
  full_eval   M3 learned controllers (DQNs, fixed base paper) on the remaining evaluation seeds, so they have the same
              evaluation.episodes_per_scenario seeds as the baselines -> m4/full_eval/<mech>_episodes.csv, summary.md
  train       study runs (config m4), all side by side in one worker pool -> m4/runs/<name>/seed<j>/
                gamma<g>         dqn_pred with reward.gamma = g, for every g in reward.gamma_grid except reward.gamma
                pred_<p>         dqn_pred with state.predictor = p (m4.predictor_variants)
                gen_unseen_speed / gen_density   dqn_pred trained on the training part of the split only
                transfer_ft      LTM, started from the A3 dqn_pred weights (and normaliser)
  studies     evaluate the study runs (+ zero-shot A3 -> LTM) -> m4/studies/*_episodes.csv, summary.md

  python scripts/run_phase3_m4.py --workers 11
  python scripts/run_phase3_m4.py --steps studies
  python scripts/run_phase3_m4.py --smoke            # tiny budgets, separate output dir
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import controller  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import run_phase3 as rp  # noqa: E402
from controller.config import load_phase3_config  # noqa: E402
from controller.evaluate import aggregate_over_scenarios, eval_seeds, evaluate, scenarios  # noqa: E402
from hosim.config import deep_merge  # noqa: E402

STEPS = ["full_eval", "train", "studies"]
SMOKE = deep_merge(rp.SMOKE, {"evaluation": {"episodes_per_scenario": 2}, "m3": {"agents": {"dqn_pred": {"rounds": 2}}}, "m4": {"study_seeds": 1, "study_agent_episodes": 1, "transfer": {"finetune_rounds": 1}}})
GROUP = r"_seed\d+$"


def group(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["controller_group"] = df.controller.str.replace(GROUP, "", regex=True)
    return df


def paired(df: pd.DataFrame, ref: str, level: float) -> pd.DataFrame:
    """Per (scenario, seed): mean over training seeds per group; differences ref - other on common episodes."""
    p = group(df).pivot_table(index=["scenario", "seed"], columns="controller_group", values="total_cost_per_ue_min")
    rows = []
    for c in p.columns:
        if c == ref:
            continue
        x = (p[ref] - p[c]).dropna()
        if len(x) < 2:
            continue
        h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        rows.append({"vs": c, "n_episodes": len(x), f"{ref}_minus_other": x.mean(), "ci": h,
                     "other_mean": p.loc[x.index, c].mean(), f"{ref}_mean": p.loc[x.index, ref].mean()})
    return pd.DataFrame(rows).sort_values(f"{ref}_minus_other")


def agent_specs(out: pathlib.Path, names: list[str], seeds: range | None = None) -> list[dict]:
    specs = []
    for n in names:
        for f in sorted((out / n).glob("seed*/final.pt")):
            j = int(f.parent.name[4:])
            if seeds is None or j in seeds:
                specs.append({"name": f"{n}_seed{j}", "kind": "agent", "path": str(f)})
    return specs


def scen_where(p3, speeds=None, isds=None) -> list[dict]:
    return [s for s in scenarios(p3) if (speeds is None or s["speed_kmh"] in [float(v) for v in speeds])
            and (isds is None or s["isd_m"] in [float(v) for v in isds])]


def study_runs(p3, root: pathlib.Path) -> list[dict]:
    base = {**p3.m3.agents.dqn_pred.to_dict(), "name": "dqn_pred"}
    m4, runs = p3.m4, []
    seeds = range(int(m4.study_seeds))

    def add(name, mech, **over):
        for j in seeds:
            acfg = {**copy.deepcopy(base), **over, "name": name}
            runs.append({"acfg": acfg, "mech": mech, "out_dir": root / "m4" / "runs" / name / f"seed{j}", "seed": j})
    for g in p3.reward.gamma_grid:
        if float(g) != float(p3.reward.gamma):
            add(f"gamma{g}", m4.gamma_mech, gamma=float(g))
    for pv in m4.predictor_variants:
        add(f"pred_{pv}", m4.gamma_mech, predictor=str(pv))
    g = m4.generalization
    add("gen_unseen_speed", g.mech, train_scenarios=[s["name"] for s in scen_where(p3, speeds=g.unseen_speed.train_kmh)])
    add("gen_density", g.mech, train_scenarios=[s["name"] for s in scen_where(p3, isds=g.density.train_isd_m)])
    t = m4.transfer
    for j in seeds:
        src = root / "m3" / t["from"] / "dqn_pred" / f"seed{j}" / "final.pt"
        if src.exists():
            acfg = {**copy.deepcopy(base), "name": "transfer_ft", "rounds": int(t.finetune_rounds),
                    "eps_round_offset": int(t.eps_round_offset), "init_from": str(src.relative_to(ROOT))}
            runs.append({"acfg": acfg, "mech": t.to, "out_dir": root / "m4" / "runs" / "transfer_ft" / f"seed{j}",
                         "seed": j})
    return runs


def summary_md(df: pd.DataFrame, lvl: float, title: str, ref: str | None) -> list[str]:
    g = group(df)
    ov = aggregate_over_scenarios(g, ["controller_group"], lvl, ["total_cost_per_ue_min", "rlf_per_ue_min",
                                                                 "ping_pong_per_ue_min", "ho_per_ue_s"])
    sp = aggregate_over_scenarios(g, ["controller_group", "speed_kmh"], lvl, ["total_cost_per_ue_min"])
    piv = sp.pivot(index="controller_group", columns="speed_kmh", values="total_cost_per_ue_min").round(2)
    txt = [f"## {title}", "", "Mean of per-scenario means ± CI (combined per-scenario standard errors).", "",
           ov.round(3).to_string(index=False), "", "Total cost per speed:", "", piv.to_string(), ""]
    if ref and ref in set(g.controller_group):
        txt += [f"Paired on common episodes ({ref} minus other; negative = {ref} better):", "",
                paired(df, ref, lvl).round(3).to_string(index=False), ""]
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=STEPS)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    p3 = load_phase3_config(overrides=SMOKE if a.smoke else None)
    lvl = float(p3.evaluation.ci_level)
    root = ROOT / p3.output_dir
    out = root / "m4"
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"run_phase3_m4 steps {a.steps} smoke {a.smoke}")
    n_done = int(p3.evaluation.agent_episodes_per_scenario)
    if "full_eval" in a.steps:
        t0, d = time.time(), out / "full_eval"
        d.mkdir(exist_ok=True)
        txt = ["# Phase 3 M4: full evaluation (every controller on the same evaluation seeds)", ""]
        for mech in p3.m3.mechanisms:
            f = d / f"{mech}_episodes.csv"
            m3f = root / "m3" / mech / "eval_episodes.csv"
            if not m3f.exists():
                continue
            if not f.exists():
                names = [n for n in ("dqn_pred", "dqn_nopred", "base_paper_fix") if n in rp.mech_agents(p3, mech)]
                specs = agent_specs(root / "m3" / mech, names)
                log(f"full_eval {mech}: {[s['name'] for s in specs]}")
                new = evaluate(specs, p3, mech, seeds_fn=lambda p, sc: eval_seeds(p, sc)[n_done:], workers=a.workers)
                pd.concat([pd.read_csv(m3f), new], ignore_index=True).to_csv(f, index=False)
            df = pd.read_csv(f)
            full = group(df).groupby("controller_group").seed.nunique()
            df = df[group(df).controller_group.isin(full[full == full.max()].index)]   # bandits: 2 seeds only
            txt += summary_md(df, lvl, f"{mech.upper()} (bandits left out: evaluated on {n_done} seeds only)",
                              "dqn_pred")
        (d / "summary.md").write_text("\n".join(txt), encoding="utf-8")
        log(f"full_eval done in {(time.time() - t0) / 60:.1f} min")
    if "train" in a.steps:
        t0 = time.time()
        from controller.train import train_many
        runs = study_runs(p3, root)
        log(f"train {len(runs)} study runs: {sorted({r['acfg']['name'] for r in runs})}")
        train_many(runs, p3, a.workers, log)
        rp.learning_curves(p3, out / "runs").to_csv(out / "runs" / "learning_curves.csv", index=False)
        log(f"train done in {(time.time() - t0) / 60:.1f} min")
    if "studies" in a.steps:
        t0, d = time.time(), out / "studies"
        d.mkdir(exist_ok=True)
        runs_dir, m4 = out / "runs", p3.m4
        ne = int(m4.study_agent_episodes)
        study_seeds = range(int(m4.study_seeds))
        txt = ["# Phase 3 M4: studies", ""]
        full = d.parent / "full_eval"

        def ref_rows(mech, names, scen_names=None, seeds=None, n_ep=None):
            f = full / f"{mech}_episodes.csv"
            if not f.exists():
                return pd.DataFrame()
            df = group(pd.read_csv(f))
            df = df[df.controller_group.isin(names)]
            if seeds is not None:
                df = df[df.controller.str.extract(r"_seed(\d+)$")[0].astype(float).isin(seeds)
                        | ~df.controller.str.contains(r"_seed\d+$")]
            if scen_names is not None:
                df = df[df.scenario.isin(scen_names)]
            if n_ep is not None:
                keep = {s["name"]: eval_seeds(p3, s)[:n_ep] for s in scenarios(p3)}
                df = df[[sd in keep[sc] for sc, sd in zip(df.scenario, df.seed)]]
            return df.drop(columns="controller_group")

        # gamma and predictor study (A3, all scenarios, the M3 agents' evaluation seeds)
        mech = m4.gamma_mech
        f = d / "gamma_predictor_episodes.csv"
        if not f.exists():
            names = [f"gamma{g}" for g in p3.reward.gamma_grid if float(g) != float(p3.reward.gamma)]
            names += [f"pred_{pv}" for pv in m4.predictor_variants]
            new = evaluate(agent_specs(runs_dir, names), p3, mech, seeds_fn=lambda p, sc: eval_seeds(p, sc)[:ne],
                           workers=a.workers)
            ref = ref_rows(mech, ["dqn_pred", "default", "bayes_opt"], seeds=study_seeds, n_ep=ne)
            pd.concat([ref, new], ignore_index=True).to_csv(f, index=False)
        txt += summary_md(pd.read_csv(f), lvl, f"Gamma and predictor study ({mech.upper()}; dqn_pred = gamma "
                          f"{p3.reward.gamma}, XGBoost predictor; training seeds 0-{int(m4.study_seeds) - 1})", "dqn_pred")
        # generalisation (held-out scenarios, all evaluation seeds)
        g = m4.generalization
        for split, scen in (("gen_unseen_speed", scen_where(p3, speeds=g.unseen_speed.test_kmh)),
                            ("gen_density", scen_where(p3, isds=g.density.test_isd_m))):
            f = d / f"{split}_episodes.csv"
            if not scen:
                continue
            if not f.exists():
                new = evaluate(agent_specs(runs_dir, [split]), p3, g.mech, scen=scen, workers=a.workers)
                ref = ref_rows(g.mech, ["dqn_pred", "dqn_nopred", "default", "mro", "predictor_rule", "bayes_opt",
                                        "oracle_static"], scen_names=[s["name"] for s in scen])
                pd.concat([ref, new], ignore_index=True).to_csv(f, index=False)
            txt += summary_md(pd.read_csv(f), lvl, f"Generalisation {split} ({g.mech.upper()}, held-out scenarios "
                              f"{[s['name'] for s in scen]}; dqn_pred trained on all scenarios)", split)
        # A3 -> LTM transfer: zero-shot (every A3 seed) and fine-tuned
        t = m4.transfer
        f = d / "transfer_episodes.csv"
        if not f.exists():
            zs = [{**s, "name": s["name"].replace("dqn_pred", f"zeroshot_{t['from']}")}
                  for s in agent_specs(root / "m3" / t["from"], ["dqn_pred"])]
            new = evaluate(zs + agent_specs(runs_dir, ["transfer_ft"]), p3, t.to,
                           seeds_fn=lambda p, sc: eval_seeds(p, sc)[:n_done], workers=a.workers)
            ref = ref_rows(t.to, ["dqn_pred", "default", "mro", "bayes_opt"], n_ep=n_done)
            pd.concat([ref, new], ignore_index=True).to_csv(f, index=False)
        txt += summary_md(pd.read_csv(f), lvl, f"Transfer {t['from'].upper()} -> {t.to.upper()} (zero-shot; and "
                          f"fine-tuned {int(t.finetune_rounds)} rounds; dqn_pred = trained on {t.to.upper()} for "
                          f"{int(p3.m3.agents.dqn_pred.rounds)} rounds)", "dqn_pred")
        (d / "summary.md").write_text("\n".join(txt), encoding="utf-8")
        log(f"studies done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

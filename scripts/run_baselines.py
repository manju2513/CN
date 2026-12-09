"""Phase 3 milestone 2: tune and evaluate every baseline on one mechanism (A3 by default).

Stages (each writes its outputs under <output_dir>/m2/<mech>/ and is skipped when they exist, so an
interrupted run resumes; base-paper training also resumes from its per-round checkpoints):
  grid        oracle static: every setting of baselines.static_grid on the tuning seeds of every scenario
  bo          Bayesian optimisation of static parameters per scenario (tuning seeds)
  mro         rule-based MRO: step sizes chosen on the tuning seeds (one setting for all scenarios)
  prule       predictor + hand rule: step sizes chosen on the tuning seeds
  huang       Huang et al.-style CHO margin control (CHO only): threshold and step chosen on the tuning seeds
  base_paper  corrected Sun et al. DQN, n_training_seeds training seeds
  evaluate    every baseline on the evaluation seeds -> eval_episodes.csv, comparison.md

Usage:
  python scripts/run_baselines.py --mech a3                    # all stages
  python scripts/run_baselines.py --mech a3 --stages grid bo   # some stages
  python scripts/run_baselines.py --mech a3 --smoke            # tiny budgets, 10 s episodes, separate output dir
  python scripts/run_baselines.py --mech a3 --dry-run          # print episode counts per stage
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import controller  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from controller.config import load_phase3_config  # noqa: E402
from controller.evaluate import (METRICS, aggregate, aggregate_over_scenarios, evaluate, fmt_table, run_jobs, scenarios,  # noqa: E402
                                 tuning_seeds)

STAGES = ["grid", "bo", "mro", "prule", "huang", "base_paper", "evaluate"]
SMOKE = {"control": {"episode": {"duration_s": 10.0}}, "evaluation": {"episodes_per_scenario": 1},
         "tuning_episodes_per_scenario": 1, "seeds": {"n_training_seeds": 1}, "output_dir": "results/phase3_smoke",
         "scenarios": {"speeds_kmh": [30, 120], "isd_m": [150]},
         "baselines": {"static_grid": {"a3": {"a3_offset_dB": [1, 4], "time_to_trigger_ms": [80, 320]}},
                       "bayes_opt": {"n_init": 2, "n_iter": 1},
                       "mro": {"tune": {"period_s": [1.0], "offset_step_dB": [1.0], "ttt_steps": [0, 1]}},
                       "predictor_rule": {"tune": {"offset_step_dB": [1.0], "ttt_steps": [1]}}},
         "training": {"rounds": 2, "episodes_per_round": 4, "validation_episodes": 2, "validate_every": 1},
         "dqn": {"learning_starts": 50}, "state": {"normalizer": {"fit_episodes": 2}}}


def base_paper_acfg(p3, use_predictor: bool = True) -> dict:
    return {"state": "base_paper", "actions": "base_paper", "use_predictor": use_predictor,
            "predictor": str(p3.state.predictor), "double": False, "dueling": False,
            "hidden": list(p3.baselines.base_paper.hidden), "gamma": float(p3.reward.gamma)}


def _settings(tune) -> list[dict]:
    names = list(tune.keys())
    return [dict(zip(names, v)) for v in itertools.product(*[list(tune[n]) for n in names])]


def tune_rule(p3, mech, kind, mode, tune, workers, log) -> tuple[pd.DataFrame, dict]:
    sets = _settings(tune)
    jobs = [{"mech": mech, "scenario": sc, "seed": s,
             "spec": {"name": f"{kind}{i}", "kind": kind, "mode": mode, "settings": st}}
            for i, st in enumerate(sets) for sc in scenarios(p3) for s in tuning_seeds(p3, sc)]
    log(f"{kind}: {len(sets)} settings, {len(jobs)} episodes")
    df = pd.DataFrame(run_jobs(jobs, workers, p3))
    df["setting"] = df.controller.str[len(kind):].astype(int)
    m = df.groupby("setting")[["total_cost_per_ue_min"]].mean().reset_index()
    for k in sets[0]:
        m[k] = [sets[i][k] for i in m.setting]
    return m, sets[int(m.loc[m.total_cost_per_ue_min.idxmin(), "setting"])]


def episode_counts(p3, mech) -> dict:
    ns, nt, ne = len(scenarios(p3)), int(p3.tuning_episodes_per_scenario), int(p3.evaluation.episodes_per_scenario)
    g = p3.baselines.static_grid[mech]
    tr = p3.training
    n_seeds = int(p3.seeds.n_training_seeds)
    per_seed = int(tr.rounds) * int(tr.episodes_per_round) + \
        (int(tr.rounds) // int(tr.validate_every)) * int(tr.validation_episodes)
    n_eval_specs = 5 + (n_seeds if mech == "a3" else 0) + (1 if mech == "cho" else 0)
    return {"grid": int(np.prod([len(g[k]) for k in g.keys()])) * ns * nt,
            "bo": (int(p3.baselines.bayes_opt.n_init) + int(p3.baselines.bayes_opt.n_iter)) * ns * nt,
            "mro": len(_settings(p3.baselines.mro.tune)) * ns * nt,
            "prule": len(_settings(p3.baselines.predictor_rule.tune)) * ns * nt,
            "huang": len(_settings(p3.baselines.huang.tune)) * ns * nt if mech == "cho" else 0,
            "base_paper": (n_seeds * per_seed + max(int(p3.state.normalizer.fit_episodes), ns)) if mech == "a3" else 0,
            "evaluate": n_eval_specs * ns * ne}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mech", default="a3")
    ap.add_argument("--stages", nargs="*", default=STAGES)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    p3 = load_phase3_config(overrides=SMOKE if a.smoke else None)
    mech = a.mech

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    counts = episode_counts(p3, mech)
    if a.dry_run:
        for k, v in counts.items():
            print(f"{k:12s} {v:6d} episodes")
        print(f"{'total':12s} {sum(counts.values()):6d} episodes")
        return
    out = ROOT / p3.output_dir / "m2" / mech
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run_log.txt", "a", encoding="utf-8")
    log(f"stages {a.stages}, mech {mech}, smoke {a.smoke}, episodes {counts}")
    run_stages(p3, mech, a.stages, a.workers, log, out)


def baseline_specs(out: pathlib.Path) -> list[dict]:
    """Evaluation specs of every baseline whose tuning / training outputs exist in `out`."""
    specs = [{"name": "default", "kind": "fixed"}]
    for name, f in [("oracle_static", "static_grid_chosen.json"), ("bayes_opt", "bayes_opt_chosen.json")]:
        if (out / f).exists():
            specs.append({"name": name, "kind": "static", "params": json.loads((out / f).read_text())})
    if (out / "mro_chosen.json").exists():
        specs.append({"name": "mro", "kind": "mro", "mode": "per_cell_periodic",
                      "settings": json.loads((out / "mro_chosen.json").read_text())})
    if (out / "prule_chosen.json").exists():
        specs.append({"name": "predictor_rule", "kind": "predictor_rule",
                      "settings": json.loads((out / "prule_chosen.json").read_text())})
    if (out / "huang_chosen.json").exists():
        specs.append({"name": "huang", "kind": "huang",
                      "settings": json.loads((out / "huang_chosen.json").read_text())})
    for d in sorted((out / "base_paper").glob("seed*/final.pt")) if (out / "base_paper").exists() else []:
        specs.append({"name": f"base_paper_{d.parent.name}", "kind": "agent", "path": str(d)})
    return specs


def run_stages(p3, mech: str, stages: list[str], workers, log, out: pathlib.Path) -> None:
    """Run the given stages for one mechanism; outputs in `out` (stages with outputs are skipped)."""
    out.mkdir(parents=True, exist_ok=True)
    for st in stages:
        t0 = time.time()
        if st == "grid" and not (out / "static_grid_chosen.json").exists():
            from baselines.static import grid_search
            m, chosen = grid_search(p3, mech, workers)
            m.to_csv(out / "static_grid.csv", index=False)
            (out / "static_grid_chosen.json").write_text(json.dumps(chosen, indent=1))
        elif st == "bo" and not (out / "bayes_opt_chosen.json").exists():
            from baselines.static import bayes_opt
            h, chosen = bayes_opt(p3, mech, workers)
            h.to_csv(out / "bayes_opt_history.csv", index=False)
            (out / "bayes_opt_chosen.json").write_text(json.dumps(chosen, indent=1))
        elif st == "mro" and not (out / "mro_chosen.json").exists():
            m, best = tune_rule(p3, mech, "mro", "per_cell_periodic", p3.baselines.mro.tune, workers, log)
            m.to_csv(out / "mro_tuning.csv", index=False)
            (out / "mro_chosen.json").write_text(json.dumps(best, indent=1))
        elif st == "prule" and not (out / "prule_chosen.json").exists():
            m, best = tune_rule(p3, mech, "predictor_rule", "per_ue_event", p3.baselines.predictor_rule.tune,
                                workers, log)
            m.to_csv(out / "prule_tuning.csv", index=False)
            (out / "prule_chosen.json").write_text(json.dumps(best, indent=1))
        elif st == "huang" and mech == "cho" and not (out / "huang_chosen.json").exists():
            m, best = tune_rule(p3, mech, "huang", "per_ue_event", p3.baselines.huang.tune, workers, log)
            m.to_csv(out / "huang_tuning.csv", index=False)
            (out / "huang_chosen.json").write_text(json.dumps(best, indent=1))
        elif st == "base_paper":
            if mech != "a3":
                continue
            from controller.train import train_many
            train_many([{"acfg": base_paper_acfg(p3), "mech": mech, "out_dir": out / "base_paper" / f"seed{j}", "seed": j}
                        for j in range(int(p3.seeds.n_training_seeds))], p3, workers, log)
        elif st == "evaluate" and not (out / "eval_episodes.csv").exists():
            specs = baseline_specs(out)
            log(f"evaluate: {[s['name'] for s in specs]}")
            df = evaluate(specs, p3, mech, workers=workers)
            df.to_csv(out / "eval_episodes.csv", index=False)
        else:
            continue
        log(f"{st} done in {(time.time() - t0) / 60:.1f} min")
    if (out / "eval_episodes.csv").exists():
        write_comparison(p3, out, mech)




def write_comparison(p3, out: pathlib.Path, mech: str) -> None:
    df = pd.read_csv(out / "eval_episodes.csv")
    lvl = float(p3.evaluation.ci_level)
    df["controller_group"] = df.controller.str.replace(r"_seed\d+$", "", regex=True)
    # base paper: mean over training seeds per episode first, so its CI is over seeds x episodes
    main = ["total_cost_per_ue_min", "too_late_per_ue_min", "too_early_per_ue_min", "ping_pong_per_ue_min",
            "wrong_cell_per_ue_min", "rlf_per_ue_min", "hof_per_ue_min", "ho_per_ue_s", "mean_tos_s",
            "mean_throughput_Mbps", "total_interruption_ms_per_ue_s", "signalling_per_ue_s", "policy_ms_per_decision"]
    per_sc = aggregate(df, ["controller_group", "scenario"], lvl, METRICS)
    overall = aggregate_over_scenarios(df, ["controller_group"], lvl, METRICS)
    per_speed = aggregate_over_scenarios(df, ["controller_group", "speed_kmh"], lvl, METRICS)
    per_sc.to_csv(out / "summary_per_scenario.csv", index=False)
    overall.to_csv(out / "summary_overall.csv", index=False)
    per_speed.to_csv(out / "summary_per_speed.csv", index=False)
    txt = [f"# Phase 3 milestone 2: baselines on {mech.upper()}", "",
           f"Evaluation seeds only ({int(p3.evaluation.episodes_per_scenario)} per scenario, "
           f"{len(scenarios(p3))} scenarios). Overall / per speed: mean of per-scenario means ± "
           f"{int(lvl * 100)} % t-interval from the combined per-scenario standard errors (base paper: its training "
           "seeds pooled with episodes). Costs per UE-minute; total cost = Phase 2 outcome "
           "costs of all attempts and RLFs without attempt.", "", "## Overall", "",
           fmt_table(overall, ["controller_group"], main[:7]), "", fmt_table(overall, ["controller_group"], main[7:]),
           "", "## Total cost per speed", ""]
    piv = per_speed.pivot(index="controller_group", columns="speed_kmh", values="total_cost_per_ue_min")
    txt += [piv.round(2).to_markdown() if hasattr(piv, "to_markdown") and _has_tabulate() else piv.round(2).to_string(), "",
            "## Total cost per scenario", ""]
    piv = per_sc.pivot(index="controller_group", columns="scenario", values="total_cost_per_ue_min")
    txt += [piv.round(2).to_string(), ""]
    (out / "comparison.md").write_text("\n".join(txt), encoding="utf-8")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()

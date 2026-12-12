"""Phase 3 milestone 3: baselines on LTM / CHO, learned controllers on every mechanism, evaluation.

Per mechanism, in order (A3 -> LTM -> CHO):
  baselines  tune / train every baseline (scripts/run_baselines.py stages) into <output_dir>/m2/<mech>/
             (A3 was done in milestone 2)
  train      every agent of config m3.agents x seeds.n_training_seeds, side by side in one worker pool,
             into <output_dir>/m3/<mech>/<agent>/seed<j>/ (per-round checkpoints; resumes)
  evaluate   baselines (evaluation.episodes_per_scenario) and every trained seed
             (evaluation.agent_episodes_per_scenario) on the evaluation seeds -> m3/<mech>/eval_episodes.csv,
             comparison.md, learning_curves.csv
Every step skips finished work, so re-running the same command resumes.

  python scripts/run_phase3.py                          # all mechanisms, all steps
  python scripts/run_phase3.py --mechs a3 --steps train
  python scripts/run_phase3.py --smoke                  # tiny budgets, separate output dir
  python scripts/run_phase3.py --dry-run                # episode counts
"""

from __future__ import annotations

import argparse
import json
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

import run_baselines as rb  # noqa: E402
from controller.config import load_phase3_config  # noqa: E402
from controller.evaluate import evaluate, scenarios  # noqa: E402
from hosim.config import deep_merge  # noqa: E402

STEPS = ["baselines", "train", "evaluate"]
SMOKE = deep_merge(rb.SMOKE, {"evaluation": {"agent_episodes_per_scenario": 1},
                              "baselines": {"static_grid": {"ltm": {"ltm_offset_dB": [1, 4], "ltm_time_to_trigger_ms": [80, 320]},
                                                            "cho": {"exec_offset_dB": [1, 4], "prep_offset_dB": [0],
                                                                    "max_candidates": [2, 4]}},
                                            "huang": {"tune": {"threshold": [0.5], "step_dB": [1.0]}}}})


def mech_agents(p3, mech: str) -> list[str]:
    """Agents of config m3.agents trained on `mech` (an agent may be limited with `mechs`)."""
    return [n for n, a in p3.m3.agents.to_dict().items() if mech in a.get("mechs", [mech])]


def agent_runs(p3, mech: str, out: pathlib.Path) -> list[dict]:
    return [{"acfg": {**dict(p3.m3.agents[name].to_dict()), "name": name}, "mech": mech,
             "out_dir": out / name / f"seed{j}", "seed": j}
            for name in mech_agents(p3, mech) for j in range(int(p3.seeds.n_training_seeds))]


def learning_curves(p3, out: pathlib.Path) -> pd.DataFrame:
    rows = []
    for f in sorted(out.glob("*/seed*/curve.csv")):
        c = pd.read_csv(f)
        c["agent"], c["seed"] = f.parent.parent.name, f.parent.name
        rows.append(c)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows)
    lvl = float(p3.evaluation.ci_level)
    g = df.groupby(["agent", "round"])
    res = g[["train_cost", "val_cost", "loss"]].mean()
    for m in ("train_cost", "val_cost"):
        sd, n = g[m].std(ddof=1), g[m].count()
        res[m + "_ci"] = stats.t.ppf(0.5 + lvl / 2, (n - 1).clip(lower=1)) * sd / np.sqrt(n)
    res["n_seeds"] = g.size()
    return res.reset_index()


def counts(p3, mech: str) -> dict:
    c = rb.episode_counts(p3, mech)
    tr = p3.training
    rounds = [int(a.get("rounds", tr.rounds)) for n, a in p3.m3.agents.to_dict().items()
              if n in mech_agents(p3, mech)]      # per-agent budget
    per_seed = sum(r * int(tr.episodes_per_round) + (r // int(tr.validate_every)) * int(tr.validation_episodes)
                   for r in rounds)
    n_runs = len(rounds) * int(p3.seeds.n_training_seeds)
    ns = len(scenarios(p3))
    return {"baselines": 0 if mech == "a3" else sum(v for k, v in c.items() if k != "evaluate"),
            "train": per_seed * int(p3.seeds.n_training_seeds) +2 * max(int(p3.state.normalizer.fit_episodes), ns),
            "evaluate": (0 if mech == "a3" else c["evaluate"]) + n_runs * ns * int(p3.evaluation.agent_episodes_per_scenario)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechs", nargs="*", default=None)
    ap.add_argument("--steps", nargs="*", default=STEPS)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    p3 = load_phase3_config(overrides=SMOKE if a.smoke else None)
    mechs = a.mechs or list(p3.m3.mechanisms)
    if a.dry_run:
        tot = 0
        for m in mechs:
            c = counts(p3, m)
            tot += sum(c.values())
            print(m, c)
        print("total", tot, "episodes")
        return
    root = ROOT / p3.output_dir
    (root / "m3").mkdir(parents=True, exist_ok=True)
    logf = open(root / "m3" / "run_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"run_phase3 mechs {mechs} steps {a.steps} smoke {a.smoke}")
    for mech in mechs:
        bout, out = root / "m2" / mech, root / "m3" / mech
        out.mkdir(parents=True, exist_ok=True)
        for step in a.steps:
            t0 = time.time()
            if step == "baselines":
                if mech == "a3" and (bout / "eval_episodes.csv").exists():
                    continue
                rb.run_stages(p3, mech, [s for s in rb.STAGES if s != "evaluate"], a.workers, log, bout)
            elif step == "train":
                from controller.train import train_many
                train_many(agent_runs(p3, mech, out), p3, a.workers, log)
                learning_curves(p3, out).to_csv(out / "learning_curves.csv", index=False)
            elif step == "evaluate":
                if (out / "eval_episodes.csv").exists():
                    rb.write_comparison(p3, out, mech)
                    continue
                # baselines: reuse their evaluation if it exists (same seeds), else evaluate them here too
                prev = pd.read_csv(bout / "eval_episodes.csv") if (bout / "eval_episodes.csv").exists() else None
                specs = [] if prev is not None else rb.baseline_specs(bout)
                for r in agent_runs(p3, mech, out):
                    f = r["out_dir"] / "final.pt"
                    if f.exists():
                        specs.append({"name": f"{r['acfg']['name']}_seed{r['seed']}", "kind": "agent", "path": str(f),
                                      "episodes": int(p3.evaluation.agent_episodes_per_scenario)})
                log(f"evaluate {mech}: {[s['name'] for s in specs]}")
                df = evaluate(specs, p3, mech, workers=a.workers)
                if prev is not None:
                    df = pd.concat([prev, df], ignore_index=True)
                df.to_csv(out / "eval_episodes.csv", index=False)
                rb.write_comparison(p3, out, mech)
            log(f"{mech} {step} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

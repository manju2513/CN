"""Phase 4 evaluation entry point (config/phase4.yaml).

  --step two_stage   milestone 1: the two-stage reference (two_stage/ref/<mech>/seed<j>/final.pt) on the Phase 3
                     evaluation seeds (all `two_stage.eval_episodes_per_scenario` per scenario), next to the Phase 3
                     M4 full-evaluation rows on the same seeds (XGBoost two-stage dqn_pred, baselines).
                     Outputs: results/phase4/m1/two_stage_eval/<mech>_episodes.csv, summary.md.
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
from train_joint import log_to, phase3_config, two_stage_dirs  # noqa: E402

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["two_stage"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    p4 = load_phase4_config(a.config)
    if a.smoke:
        from hosim.config import Cfg, deep_merge
        p4 = Cfg(deep_merge(p4.to_dict(), {"output_dir": p4.smoke.output_dir, "two_stage": p4.smoke.two_stage.to_dict()}))
    out = ROOT / p4.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "run_log.txt")
    if a.step == "two_stage":
        step_two_stage(p4, phase3_config(p4, a.smoke), a.workers, log)


if __name__ == "__main__":
    main()

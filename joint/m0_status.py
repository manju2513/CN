"""Milestone 0: per-scenario go/no-go of the Phase 3 two-stage DQN (dqn_pred) against the strongest baselines,
on the M4 full evaluation (same 5 evaluation episodes per scenario; agent = mean over 5 training seeds).
Writes results/phase4/m0/go_no_go.csv."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from controller.simpath import ROOT

STRONG = ["oracle_static", "bayes_opt", "mro"]


def main(level: float = 0.95) -> pd.DataFrame:
    rows = []
    for m in ("ltm", "cho", "a3"):
        e = pd.read_csv(ROOT / "results/phase3/m4/full_eval" / f"{m}_episodes.csv")
        e["g"] = e.controller.str.replace(r"_seed\d+$", "", regex=True)
        ep = e.groupby(["g", "scenario", "seed"]).total_cost_per_ue_min.mean().unstack("g")
        for sc, d in ep.groupby(level="scenario"):
            q = d["dqn_pred"]
            best = min(STRONG, key=lambda b: d[b].mean())
            row = {"mech": m, "scenario": sc, "n_episodes": len(d), "two_stage": q.mean(), "strongest": best,
                   "strongest_cost": d[best].mean()}
            for b in STRONG + ["default"]:
                diff = q - d[b]
                half = stats.t.ppf(0.5 + level / 2, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                row[f"minus_{b}"], row[f"minus_{b}_ci"] = diff.mean(), half
            diff = q - d[best]
            row["verdict"] = ("better" if row[f"minus_{best}"] + row[f"minus_{best}_ci"] < 0 else
                              "worse" if row[f"minus_{best}"] - row[f"minus_{best}_ci"] > 0 else "tie")
            rows.append(row)
    out = pd.DataFrame(rows)
    f = ROOT / "results/phase4/m0/go_no_go.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    out.round(3).to_csv(f, index=False)
    return out


if __name__ == "__main__":
    r = main()
    print(r[["mech", "scenario", "two_stage", "strongest", "strongest_cost", "verdict"]].round(2).to_string(index=False))
    print(r.groupby("mech").verdict.value_counts().unstack(fill_value=0))

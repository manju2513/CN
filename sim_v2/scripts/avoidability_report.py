"""[sim-v2b] Summarise the relabel-only replay (scripts/relabel_avoidability.py).

  cd sim_v2 && PYTHONPATH=. python scripts/avoidability_report.py
Writes results_v2/avoidability/summary.md and summary_*.csv.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

from hosim.labeling import AVOIDABILITY_CLASSES

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "results_v2" / "avoidability"
PHASE2 = ["p2_isd150_default", "p2_isd150_rand", "p2_isd100_default", "p2_isd100_rand", "p2_isd200_default",
          "p2_isd200_rand"]
CLS = [c for c in AVOIDABILITY_CLASSES]


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = [["" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r] for r in d.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in rows])


def share_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    n = df.groupby(by).size().rename("n")
    sh = df.groupby(by).rlf_avoidability.value_counts(normalize=True).unstack(fill_value=0.0)
    sh = sh.reindex(columns=[c for c in CLS if c in sh.columns])
    return pd.concat([n, (100 * sh).round(1)], axis=1).reset_index()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    att = pd.concat([pd.read_csv(D / f"{n}_attempts.csv").assign(dataset=n) for n in PHASE2], ignore_index=True)
    rlf = pd.concat([pd.read_csv(D / f"{n}_rlfs.csv").assign(dataset=n) for n in PHASE2], ignore_index=True)
    att["params"] = np.where(att.dataset.str.endswith("_rand"), "randomized", "default")
    rlf["params"] = np.where(rlf.dataset.str.endswith("_rand"), "randomized", "default")
    tl = att[att.label == "TOO_LATE"].copy()

    by_mech = share_table(tl, ["mechanism"])
    by_isd = share_table(tl, ["isd_m", "mechanism"])
    by_par = share_table(tl, ["params", "mechanism"])
    old_new = pd.crosstab(tl.rlf_coverage_class.fillna(""), tl.rlf_avoidability, margins=True)
    all_rlf = share_table(rlf.rename(columns={"avoidability": "rlf_avoidability"}), ["mechanism_ep"])

    # AVOIDABLE TOO_LATE: was the target usable long enough before T310 start for this episode's TTT?
    av = tl[tl.rlf_avoidability == "AVOIDABLE"].copy()
    av["needed_s"] = av.ttt_ms / 1000 + av.prep_s
    av["in_time_for_params"] = av.rlf_avail_s >= av.needed_s - 1e-9
    timing = (av.groupby("mechanism")
              .agg(n=("attempt_id", "size"), in_time_pct=("in_time_for_params", "mean"),
                   avail_median_s=("rlf_avail_s", "median"), needed_median_s=("needed_s", "median"))
              .assign(in_time_pct=lambda x: (100 * x.in_time_pct).round(1)).round(3).reset_index())
    bins = [0, 0.1, 0.2, 0.4, 0.8, 1.6, np.inf]
    lab = ["<0.1", "0.1-0.2", "0.2-0.4", "0.4-0.8", "0.8-1.6", ">=1.6 (history cap 2.05)"]
    av["avail_bin_s"] = pd.cut(av.rlf_avail_s, bins, right=False, labels=lab)
    hist = av.pivot_table(index="avail_bin_s", columns="mechanism", values="attempt_id", aggfunc="size",
                          fill_value=0, observed=False)
    lateness = (tl.groupby("rlf_avoidability").trigger_lateness_s.median().round(3)
                .rename("median trigger time - T310 start (s)").reset_index())

    for name, t in [("by_mechanism", by_mech), ("by_isd", by_isd), ("by_params", by_par), ("timing", timing),
                    ("all_rlfs", all_rlf)]:
        t.to_csv(D / f"summary_{name}.csv", index=False)
    check = pd.read_csv(D / "check.csv")

    md = ["# TOO_LATE avoidability (sim-v2b rule) — Phase 2 Task A datasets", "",
          "Relabel-only replay of every episode in " + ", ".join(PHASE2) + " (same seeds, parameters and ISD as "
          "the stored data, decision windows off). Rule: `hosim.labeling.avoidability`; parameters in "
          "`config/default.yaml` `labeling.avoidability`. The replay reproduced every stored attempt label and "
          "old-rule coverage class exactly:", "", md_table(check), "",
          "## TOO_LATE attempts by class (% of TOO_LATE)", "", md_table(by_mech), "",
          "By ISD:", "", md_table(by_isd), "",
          "By parameter setting:", "", md_table(by_par), "",
          "## Old rule (rows) against new rule (columns), TOO_LATE attempts", "", md_table(old_new, index=True), "",
          "## AVOIDABLE TOO_LATE: was the target usable for TTT + preparation before T310 start?", "",
          "`in_time_pct` = share where the target had been usable (RLM-averaged SINR >= Qin) for at least the "
          "episode's TTT + preparation before T310 start, i.e. the configured parameters had the time to hand "
          "over; the rest needed a shorter TTT (or earlier trigger). The SINR criterion is not the RSRP "
          "condition the mechanism evaluates, so this bounds what tuning could do rather than predicting it. "
          "TTT is the execution TTT (A3 `time_to_trigger_ms`, CHO `exec_time_to_trigger_ms`, LTM "
          "`ltm_time_to_trigger_ms`). CHO caveat: a prepared CHO candidate executes without a new command, so for "
          "CHO the deadline (T310 start - preparation) applies to the preparation, and LATE_ONSET is stricter "
          "than CHO needs once the candidate is prepared.",
          "", md_table(timing), "", "Time the target was usable before T310 start (counts):", "",
          md_table(hist, index=True), "", "Trigger time relative to T310 start, median by class:", "",
          md_table(lateness), "",
          "## All RLFs (any label) by class, %", "", md_table(all_rlf), ""]
    (D / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

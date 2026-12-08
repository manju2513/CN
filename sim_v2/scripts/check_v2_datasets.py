"""Check the regenerated v2 datasets against v1 (read-only on both sides).

For every dataset folder: episodes.csv must match v1 row by row on episode_id, mechanism, seed, isd_m (v1
`dataset`/`dataset_randomized` have no isd_m column: compared with the v1 default ISD 150 m), duration_s and
params; index.csv must contain attempt_coverage, attempt_origin, rlf_coverage. Task B folders must also have
periodic_index.csv. Writes results_v2/gen_logs/check_v2_datasets.md.

  cd sim_v2 && python scripts/check_v2_datasets.py
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd

V2 = pathlib.Path(__file__).resolve().parent.parent / "results_v2"
V1 = V2.parent.parent / "results"
NAMES = ["dataset", "dataset_randomized", "p2_isd150_default", "p2_isd150_rand", "p2_isd100_default",
         "p2_isd100_rand", "p2_isd200_default", "p2_isd200_rand", "p2_taskb_default", "p2_taskb_rand"]
NEW_COLS = ["attempt_coverage", "attempt_origin", "rlf_coverage"]
V1_DEFAULT_ISD = 150.0


def params(s: pd.Series) -> list:
    return [json.loads(v) if isinstance(v, str) else {} for v in s]


def main() -> None:
    lines = ["# v2 datasets vs v1", "", "| dataset | episodes v1/v2 | episode_id | mechanism | seed | isd_m | duration | params | "
             "new index columns | periodic | samples v1 → v2 | OK |", "|---|" + "---|" * 11]
    all_ok = True
    for n in NAMES:
        if not (V1 / n).exists():
            continue
        e1, e2 = pd.read_csv(V1 / n / "episodes.csv"), pd.read_csv(V2 / n / "episodes.csv")
        e1, e2 = e1.sort_values("episode_id").reset_index(drop=True), e2.sort_values("episode_id").reset_index(drop=True)
        same_len = len(e1) == len(e2)
        chk = {}
        for c in ("episode_id", "mechanism", "seed", "duration_s"):
            chk[c] = same_len and (e1[c].to_numpy() == e2[c].to_numpy()).all()
        isd1 = e1.isd_m if "isd_m" in e1 else pd.Series([V1_DEFAULT_ISD] * len(e1))
        chk["isd_m"] = same_len and (isd1.to_numpy() == e2.isd_m.to_numpy()).all()
        chk["params"] = same_len and params(e1.params) == params(e2.params)
        cols = pd.read_csv(V2 / n / "index.csv", nrows=1).columns
        chk["new_cols"] = all(c in cols for c in NEW_COLS)
        per = "taskb" not in n or (V2 / n / "periodic_index.csv").exists()
        chk["periodic"] = per
        n1 = sum(1 for _ in open(V1 / n / "index.csv")) - 1
        n2 = sum(1 for _ in open(V2 / n / "index.csv")) - 1
        ok = all(chk.values())
        all_ok &= ok
        yn = lambda b: "yes" if b else "**NO**"
        lines.append(f"| {n} | {len(e1)}/{len(e2)} | " + " | ".join(yn(chk[c]) for c in
                     ("episode_id", "mechanism", "seed", "isd_m", "duration_s", "params", "new_cols")) +
                     f" | {yn(per) if 'taskb' in n else '-'} | {n1} → {n2} | {yn(ok)} |")
    lines += ["", f"All checks passed: {all_ok}"]
    (V2 / "gen_logs" / "check_v2_datasets.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

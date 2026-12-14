# Phase 4 M1 (part 2): two-stage reference with the MLP predictor (2026-12-14)

Version: sim_v2 corrected (handover.command_delivery = bler_curve = sim_v2/config/corrected.yaml); predictor data
phase2_v2. Full tables: `two_stage_eval/summary.md`; per-episode rows: `two_stage_eval/<mech>_episodes.csv`.
Code: `scripts/train_joint.py --step two_stage`, `scripts/evaluate_joint.py --step two_stage`.

## What was run
- **Controller:** the Phase 3 `dqn_pred` agent and training settings, unchanged. The only difference is the
  predictor: the frozen, distilled seed-0 MLP from part 1, in place of the XGBoost.
- **Runs:** LTM, CHO and A3 × 5 training seeds, the same training seeds as Phase 3.
- **Two stages, same as one 20-round run:**
  - Stage A: rounds 1–15, saved in `two_stage/r15/<mech>/seed<j>/`. Every joint method (M2/M3) starts its own
    last 5 rounds from this checkpoint, so all methods get the same budget.
  - Stage B: a copy resumed to round 20, saved in `two_stage/ref/<mech>/seed<j>/`. This is the reference.
- **Evaluation:** the Phase 3 evaluation seeds (8 scenarios × 5 episodes). Baseline and Phase 3 rows are read
  from the Phase 3 M4 full evaluation for the same seeds; they were not re-run or changed.
- **Compute:** about 19 min per round with all 15 runs in parallel, so about 6.5 h for 20 rounds. The laptop
  slept from 21:39 to 05:15 and the run resumed from its checkpoints.

## Result: total cost per UE-minute (lower is better)
| | LTM | CHO | A3 |
|---|---|---|---|
| default | 27.44 | 20.33 | 25.73 |
| best tuned static (oracle_static / bayes_opt) | 22.38 | 12.71 | 22.78 |
| Phase 3 two-stage, XGBoost (`dqn_pred`) | 22.87 | 14.60 | 23.37 |
| **Two-stage reference, MLP** | **23.13** | **14.70** | **23.35** |

**Reference minus Phase 3 `dqn_pred`** (paired over 40 evaluation episodes; seeds averaged per episode):

| Mechanism | Difference | 95 % CI | dz | Wilcoxon p |
|---|---|---|---|---|
| LTM | +0.26 | ± 0.18 | 0.47 | 0.009 |
| CHO | +0.10 | ± 0.15 | 0.21 | 0.65 |
| A3 | −0.02 | ± 0.16 | −0.05 | 0.14 |

## Reading
- **CHO and A3:** the MLP reference matches the Phase 3 controller (no significant difference).
- **LTM:** it is slightly worse, by 0.26 (about 1 %), and the difference is significant.
  - Its RLF rate is the same (3.97 vs 3.98). The extra cost comes from ping-pongs (0.81 vs 0.72).
  - A predictor that scores as well offline does not guarantee the same controller. This is a small
    instance of that, and it is what decision-focused training is meant to address.
- **Against the baselines,** the reference behaves like Phase 3:
  - It beats default and MRO everywhere.
  - It is behind the best tuned static setting by 0.75 on LTM, 1.99 on CHO and 0.57 on A3 (all p < 0.001).
- **The comparison for M2–M4 is joint vs this reference** (same predictor architecture, same start, same
  budget). The Phase 3 XGBoost controller stays in the tables for context.

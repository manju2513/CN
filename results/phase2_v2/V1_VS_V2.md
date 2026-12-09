# Phase 2: v1 (original simulator) vs v2 (corrected command delivery, `bler_curve`)

v1 = results/phase2 (unchanged). v2 = results/phase2_v2: same seeds, episodes, ISDs, parameter randomisation, splits, features, models, hyper-parameter search and seeds; only the simulator changed (sim_v2/SIM_V2_CHANGES.md). Mean ± 95 % CI over 5 seeds (training repetitions, fixed test environments).

## Summary (written after reviewing the tables below)

**What changed in the data.** Same 10 datasets, same seeds and episodes; only the handover-command delivery changed (fixed → BLER curve). In v2 far fewer handover commands are lost:
- TOO_LATE drops from 42–59 % to 26–39 % of attempts (about −30 % per UE-minute in every mechanism and ISD);
- SUCCESS becomes the largest class (52–60 %), so the majority class is now SUCCESS, not TOO_LATE;
- PING_PONG and WRONG_CELL rise (UEs that now survive the handover can fail later in these ways);
- TOO_EARLY falls slightly;
- LTM releases more prepared candidates (PREP_RELEASED 20,374 → 28,892).

Phase 2 samples rise from 139,567 to 148,098.

**What changed in the results.**
- Every model scores slightly higher in v2: +0.007 to +0.015 macro-F1, +0.01 to +0.02 macro PR-AUC. CIs are similar.
- The model ranking is unchanged.
- Absolute cost is **not** comparable between v1 and v2, because cost depends on the class mix. Only compare costs within one version.
- Task B PR-AUC is lower in v2, but its positive rate is also lower (for example pre-T310, H = 2 s: prevalence 0.109 → 0.081). PR-AUC relative to prevalence is about the same (4.3× in v1, 4.5× in v2).

**Conclusions.** 11 of the 12 automatic checks give the same verdict in v1 and v2.
- The only change is "density transfer is fine (|Δ| ≤ 0.02)". It now fails only for the GRU (Δ −0.020, right at the threshold). XGBoost still transfers within 0.011.
- The "ECE ≤ 0.02 for every model" check fails in **both** versions, because of the focal-loss GRU (0.035 and 0.034). All other models are ≤ 0.017.

**v2-only findings.**
- Attempts opened automatically after an LTM switch (`ltm_kept_candidates`) are 9 % of the test rows. They are harder to predict (history XGB macro-F1 0.206 vs 0.309 on trigger-opened LTM attempts). Removing them changes overall macro-F1 by at most +0.004, so they do not drive the main results.
- Every TOO_LATE in v2 is classed AVOIDABLE by the original rule (100 % in every mechanism). That rule takes the best of all cells, serving included, against Qout, which a dense grid always meets, so it carries no information. **Fix 5 (2026-12-09)** replaced it for analysis with a stricter rule (other cells only, Qin, deadline = T310 start − preparation; `sim_v2/results_v2/avoidability/summary.md`). The result stands: 96–97 % of TOO_LATE are still AVOIDABLE, 3 % LATE_ONSET (the target appeared only after the source was out of sync), no MARGINAL or UNAVOIDABLE. What the stricter rule adds is timing: the target had been usable for the episode's TTT + preparation before T310 start in 59 % (A3), 40 % (CHO) and 68 % (LTM) of AVOIDABLE TOO_LATE; the rest needed a faster trigger. This is reported as observed, not tuned.

**Display-label note.** The row "Majority class (TOO_LATE)" below is the name the report script used when these tables were made. In v2 the majority-class baseline actually predicts SUCCESS (its F1 is 0.716 on SUCCESS). Fixed in the Phase 2 revision (2026-12-09): `comparison_table.md` now names the class the baseline predicts and adds the lowest-cost constant (always TOO_LATE, cost 0.687 in v2), which is the fair cost reference.


## a) Task-A class balance (attempts used by Phase 2)

Samples: v1 139,567, v2 148,098. Cells: count (% of the row) v1 → v2.

| Mechanism | ISD | n v1 → v2 | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|---|---|
| a3 | 100 | 5,680 → 5,887 | 2,045 (36.0 %) → 3,193 (54.2 %) | 56 (1.0 %) → 97 (1.6 %) | 3,320 (58.5 %) → 2,265 (38.5 %) | 43 (0.8 %) → 20 (0.3 %) | 216 (3.8 %) → 312 (5.3 %) |
| a3 | 150 | 31,116 → 32,262 | 12,096 (38.9 %) → 17,216 (53.4 %) | 856 (2.8 %) → 1,186 (3.7 %) | 15,838 (50.9 %) → 11,190 (34.7 %) | 490 (1.6 %) → 339 (1.1 %) | 1,836 (5.9 %) → 2,331 (7.2 %) |
| a3 | 200 | 5,398 → 5,607 | 2,341 (43.4 %) → 3,167 (56.5 %) | 235 (4.4 %) → 318 (5.7 %) | 2,239 (41.5 %) → 1,483 (26.4 %) | 143 (2.6 %) → 113 (2.0 %) | 440 (8.2 %) → 526 (9.4 %) |
| cho | 100 | 5,480 → 5,774 | 2,440 (44.5 %) → 3,438 (59.5 %) | 52 (0.9 %) → 88 (1.5 %) | 2,804 (51.2 %) → 1,897 (32.9 %) | 21 (0.4 %) → 17 (0.3 %) | 163 (3.0 %) → 334 (5.8 %) |
| cho | 150 | 35,626 → 37,512 | 15,783 (44.3 %) → 21,114 (56.3 %) | 819 (2.3 %) → 1,261 (3.4 %) | 17,137 (48.1 %) → 12,111 (32.3 %) | 474 (1.3 %) → 377 (1.0 %) | 1,413 (4.0 %) → 2,649 (7.1 %) |
| cho | 200 | 5,402 → 5,749 | 2,581 (47.8 %) → 3,434 (59.7 %) | 141 (2.6 %) → 227 (3.9 %) | 2,277 (42.2 %) → 1,532 (26.6 %) | 112 (2.1 %) → 77 (1.3 %) | 291 (5.4 %) → 479 (8.3 %) |
| ltm | 100 | 6,179 → 6,612 | 2,187 (35.4 %) → 3,557 (53.8 %) | 348 (5.6 %) → 443 (6.7 %) | 3,541 (57.3 %) → 2,378 (36.0 %) | 0 (0.0 %) → 0 (0.0 %) | 103 (1.7 %) → 234 (3.5 %) |
| ltm | 150 | 39,298 → 42,804 | 15,449 (39.3 %) → 23,237 (54.3 %) | 3,092 (7.9 %) → 4,137 (9.7 %) | 19,574 (49.8 %) → 13,331 (31.1 %) | 21 (0.1 %) → 10 (0.0 %) | 1,162 (3.0 %) → 2,089 (4.9 %) |
| ltm | 200 | 5,388 → 5,891 | 1,979 (36.7 %) → 3,091 (52.5 %) | 378 (7.0 %) → 515 (8.7 %) | 2,837 (52.7 %) → 1,951 (33.1 %) | 9 (0.2 %) → 8 (0.1 %) | 185 (3.4 %) → 326 (5.5 %) |

Per UE-minute (Phase 2 sampling window) v1 → v2:

| Mechanism | ISD | UE-min | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL | all |
|---|---|---|---|---|---|---|---|---|
| a3 | 100 | 458 | 4.46 → 6.97 | 0.12 → 0.21 | 7.24 → 4.94 | 0.09 → 0.04 | 0.47 → 0.68 | 12.39 → 12.84 |
| a3 | 150 | 3117 | 3.88 → 5.52 | 0.27 → 0.38 | 5.08 → 3.59 | 0.16 → 0.11 | 0.59 → 0.75 | 9.98 → 10.35 |
| a3 | 200 | 458 | 5.11 → 6.91 | 0.51 → 0.69 | 4.89 → 3.24 | 0.31 → 0.25 | 0.96 → 1.15 | 11.78 → 12.23 |
| cho | 100 | 458 | 5.32 → 7.50 | 0.11 → 0.19 | 6.12 → 4.14 | 0.05 → 0.04 | 0.36 → 0.73 | 11.96 → 12.60 |
| cho | 150 | 3117 | 5.06 → 6.77 | 0.26 → 0.40 | 5.50 → 3.89 | 0.15 → 0.12 | 0.45 → 0.85 | 11.43 → 12.04 |
| cho | 200 | 458 | 5.63 → 7.49 | 0.31 → 0.50 | 4.97 → 3.34 | 0.24 → 0.17 | 0.63 → 1.05 | 11.79 → 12.54 |
| ltm | 100 | 458 | 4.77 → 7.76 | 0.76 → 0.97 | 7.73 → 5.19 | 0.00 → 0.00 | 0.22 → 0.51 | 13.48 → 14.43 |
| ltm | 150 | 3117 | 4.96 → 7.46 | 0.99 → 1.33 | 6.28 → 4.28 | 0.01 → 0.00 | 0.37 → 0.67 | 12.61 → 13.73 |
| ltm | 200 | 458 | 4.32 → 6.74 | 0.82 → 1.12 | 6.19 → 4.26 | 0.02 → 0.02 | 0.40 → 0.71 | 11.76 → 12.85 |

Attempts Phase 2 excludes (same time filter), v1 → v2:

| Mechanism | FAILURE_REEST_TARGET | PREP_RELEASED | PREV_HO_FAILURE | RLF_SOURCE_REEST_SOURCE | UNRESOLVED |
|---|---|---|---|---|---|
| a3 | 1 → 1 | 0 → 0 | 306 → 263 | 0 → 0 | 0 → 0 |
| cho | 2 → 0 | 6,136 → 6,160 | 207 → 175 | 19 → 15 | 73 → 74 |
| ltm | 68 → 115 | 20,374 → 28,892 | 0 → 0 | 17 → 12 | 51 → 52 |

## b) Main results (test split)

Macro-F1, balanced accuracy, F1, recall: uncalibrated argmax. Cost: cost-optimal decision on calibrated probabilities (bias + temperature on validation). ECE after calibration.

| Model | macro_f1 v1 | macro_f1 v2 | macro_pr_auc v1 | macro_pr_auc v2 | cost_bayes v1 | cost_bayes v2 |
|---|---|---|---|---|---|---|
| Majority class (TOO_LATE) | 0.130 ± 0.000 | 0.143 ± 0.000 | 0.200 ± 0.000 | 0.200 ± 0.000 | 0.517 ± 0.000 | 1.960 ± 0.000 |
| Snapshot XGBoost (Sun et al. replica) | 0.355 ± 0.002 | 0.365 ± 0.002 | 0.390 ± 0.002 | 0.401 ± 0.003 | 0.458 ± 0.001 | 0.555 ± 0.002 |
| History-feature XGBoost, M2 (no speed/heading) | 0.378 ± 0.002 | 0.387 ± 0.001 | 0.400 ± 0.003 | 0.415 ± 0.005 | 0.456 ± 0.002 | 0.554 ± 0.003 |
| History-feature XGBoost (final) | 0.384 ± 0.003 | 0.391 ± 0.003 | 0.405 ± 0.004 | 0.417 ± 0.004 | 0.452 ± 0.002 | 0.548 ± 0.002 |
| History-feature XGBoost, no re-balancing | 0.332 ± 0.004 | 0.344 ± 0.009 | 0.421 ± 0.002 | 0.433 ± 0.003 | 0.449 ± 0.002 | 0.547 ± 0.003 |
| History-feature XGBoost, SMOTE | 0.382 ± 0.003 | 0.390 ± 0.003 | 0.394 ± 0.002 | 0.402 ± 0.002 | 0.458 ± 0.002 | 0.561 ± 0.002 |
| GRU | 0.346 ± 0.007 | 0.357 ± 0.005 | 0.390 ± 0.013 | 0.411 ± 0.008 | 0.467 ± 0.013 | 0.549 ± 0.005 |
| LSTM | 0.343 ± 0.009 | 0.357 ± 0.005 | 0.388 ± 0.010 | 0.408 ± 0.007 | 0.462 ± 0.005 | 0.549 ± 0.005 |
| TCN | 0.344 ± 0.005 | 0.358 ± 0.005 | 0.383 ± 0.018 | 0.407 ± 0.006 | 0.469 ± 0.014 | 0.548 ± 0.004 |
| Transformer | 0.343 ± 0.012 | 0.357 ± 0.005 | 0.389 ± 0.006 | 0.410 ± 0.008 | 0.461 ± 0.002 | 0.551 ± 0.007 |
| GRU, focal loss | 0.351 ± 0.015 | 0.364 ± 0.010 | 0.420 ± 0.007 | 0.430 ± 0.004 | 0.456 ± 0.003 | 0.548 ± 0.002 |

| Model | ece_cal v1 | ece_cal v2 | balanced_acc v1 | balanced_acc v2 | macro_f1_3class v1 | macro_f1_3class v2 |
|---|---|---|---|---|---|---|
| Majority class (TOO_LATE) | 0.517 ± 0.000 | 0.442 ± 0.000 | 0.200 ± 0.000 | 0.200 ± 0.000 | 0.232 ± 0.000 | 0.239 ± 0.000 |
| Snapshot XGBoost (Sun et al. replica) | 0.010 ± 0.002 | 0.009 ± 0.003 | 0.489 ± 0.006 | 0.510 ± 0.003 | 0.497 ± 0.003 | 0.475 ± 0.006 |
| History-feature XGBoost, M2 (no speed/heading) | 0.014 ± 0.004 | 0.013 ± 0.006 | 0.469 ± 0.002 | 0.498 ± 0.006 | 0.511 ± 0.004 | 0.494 ± 0.004 |
| History-feature XGBoost (final) | 0.012 ± 0.004 | 0.014 ± 0.004 | 0.477 ± 0.008 | 0.503 ± 0.006 | 0.517 ± 0.006 | 0.499 ± 0.003 |
| History-feature XGBoost, no re-balancing | 0.008 ± 0.002 | 0.010 ± 0.002 | 0.327 ± 0.002 | 0.336 ± 0.006 | 0.489 ± 0.003 | 0.484 ± 0.002 |
| History-feature XGBoost, SMOTE | 0.013 ± 0.003 | 0.017 ± 0.005 | 0.458 ± 0.012 | 0.481 ± 0.012 | 0.502 ± 0.008 | 0.503 ± 0.010 |
| GRU | 0.009 ± 0.001 | 0.009 ± 0.003 | 0.504 ± 0.011 | 0.530 ± 0.008 | 0.492 ± 0.008 | 0.482 ± 0.010 |
| LSTM | 0.007 ± 0.001 | 0.010 ± 0.002 | 0.504 ± 0.019 | 0.528 ± 0.011 | 0.491 ± 0.008 | 0.480 ± 0.012 |
| TCN | 0.007 ± 0.003 | 0.009 ± 0.004 | 0.491 ± 0.033 | 0.526 ± 0.005 | 0.482 ± 0.007 | 0.486 ± 0.009 |
| Transformer | 0.010 ± 0.005 | 0.009 ± 0.003 | 0.496 ± 0.013 | 0.524 ± 0.009 | 0.484 ± 0.021 | 0.487 ± 0.005 |
| GRU, focal loss | 0.035 ± 0.006 | 0.034 ± 0.006 | 0.340 ± 0.009 | 0.354 ± 0.010 | 0.486 ± 0.017 | 0.481 ± 0.002 |

Per-class F1 (no CI shown; CIs in the CSVs):

| Model | f1_SUCCESS v1 | f1_SUCCESS v2 | f1_PING_PONG v1 | f1_PING_PONG v2 | f1_TOO_LATE v1 | f1_TOO_LATE v2 | f1_TOO_EARLY v1 | f1_TOO_EARLY v2 | f1_WRONG_CELL v1 | f1_WRONG_CELL v2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority class (TOO_LATE) | 0.000 | 0.716 | 0.000 | 0.000 | 0.651 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Snapshot XGBoost (Sun et al. replica) | 0.557 | 0.573 | 0.230 | 0.249 | 0.676 | 0.632 | 0.108 | 0.121 | 0.203 | 0.252 |
| History-feature XGBoost, M2 (no speed/heading) | 0.601 | 0.620 | 0.248 | 0.265 | 0.705 | 0.646 | 0.115 | 0.151 | 0.220 | 0.251 |
| History-feature XGBoost (final) | 0.607 | 0.623 | 0.248 | 0.268 | 0.709 | 0.649 | 0.131 | 0.160 | 0.224 | 0.257 |
| History-feature XGBoost, no re-balancing | 0.680 | 0.767 | 0.011 | 0.006 | 0.758 | 0.657 | 0.121 | 0.143 | 0.091 | 0.150 |
| History-feature XGBoost, SMOTE | 0.615 | 0.682 | 0.243 | 0.253 | 0.721 | 0.643 | 0.122 | 0.137 | 0.211 | 0.233 |
| GRU | 0.532 | 0.557 | 0.241 | 0.257 | 0.667 | 0.631 | 0.099 | 0.106 | 0.190 | 0.234 |
| LSTM | 0.523 | 0.553 | 0.240 | 0.257 | 0.663 | 0.628 | 0.102 | 0.106 | 0.187 | 0.239 |
| TCN | 0.518 | 0.558 | 0.240 | 0.258 | 0.676 | 0.635 | 0.094 | 0.106 | 0.192 | 0.235 |
| Transformer | 0.506 | 0.558 | 0.242 | 0.258 | 0.678 | 0.624 | 0.101 | 0.108 | 0.189 | 0.237 |
| GRU, focal loss | 0.686 | 0.767 | 0.027 | 0.004 | 0.755 | 0.653 | 0.159 | 0.230 | 0.128 | 0.166 |

Per-class recall:

| Model | recall_SUCCESS v1 | recall_SUCCESS v2 | recall_PING_PONG v1 | recall_PING_PONG v2 | recall_TOO_LATE v1 | recall_TOO_LATE v2 | recall_TOO_EARLY v1 | recall_TOO_EARLY v2 | recall_WRONG_CELL v1 | recall_WRONG_CELL v2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority class (TOO_LATE) | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Snapshot XGBoost (Sun et al. replica) | 0.452 | 0.443 | 0.482 | 0.493 | 0.613 | 0.649 | 0.514 | 0.559 | 0.383 | 0.404 |
| History-feature XGBoost, M2 (no speed/heading) | 0.525 | 0.506 | 0.431 | 0.458 | 0.661 | 0.673 | 0.363 | 0.466 | 0.363 | 0.385 |
| History-feature XGBoost (final) | 0.533 | 0.508 | 0.415 | 0.460 | 0.666 | 0.676 | 0.388 | 0.468 | 0.384 | 0.400 |
| History-feature XGBoost, no re-balancing | 0.690 | 0.844 | 0.005 | 0.003 | 0.821 | 0.660 | 0.068 | 0.084 | 0.052 | 0.089 |
| History-feature XGBoost, SMOTE | 0.551 | 0.621 | 0.337 | 0.299 | 0.706 | 0.653 | 0.418 | 0.532 | 0.278 | 0.298 |
| GRU | 0.420 | 0.422 | 0.555 | 0.570 | 0.585 | 0.610 | 0.589 | 0.670 | 0.370 | 0.380 |
| LSTM | 0.407 | 0.418 | 0.571 | 0.570 | 0.578 | 0.612 | 0.573 | 0.643 | 0.392 | 0.396 |
| TCN | 0.402 | 0.424 | 0.570 | 0.579 | 0.603 | 0.625 | 0.500 | 0.643 | 0.382 | 0.359 |
| Transformer | 0.385 | 0.425 | 0.569 | 0.589 | 0.609 | 0.599 | 0.537 | 0.617 | 0.380 | 0.390 |
| GRU, focal loss | 0.711 | 0.849 | 0.015 | 0.002 | 0.799 | 0.646 | 0.099 | 0.171 | 0.077 | 0.102 |

M4 ablations, history-feature XGBoost:

| Model | macro_f1 v1 | macro_f1 v2 | macro_pr_auc v1 | macro_pr_auc v2 | cost_bayes v1 | cost_bayes v2 |
|---|---|---|---|---|---|---|
| full | 0.384 ± 0.003 | 0.391 ± 0.003 | 0.405 ± 0.004 | 0.417 ± 0.004 | 0.452 ± 0.002 | 0.548 ± 0.002 |
| k1 | 0.379 ± 0.003 | 0.384 ± 0.004 | 0.402 ± 0.003 | 0.411 ± 0.005 | 0.453 ± 0.002 | 0.547 ± 0.002 |
| k2 | 0.381 ± 0.004 | 0.388 ± 0.003 | 0.404 ± 0.003 | 0.416 ± 0.003 | 0.453 ± 0.004 | 0.546 ± 0.001 |
| l1_only | 0.383 ± 0.001 | 0.388 ± 0.003 | 0.407 ± 0.002 | 0.415 ± 0.002 | 0.452 ± 0.003 | 0.547 ± 0.004 |
| l3_only | 0.381 ± 0.001 | 0.389 ± 0.001 | 0.402 ± 0.003 | 0.413 ± 0.004 | 0.454 ± 0.003 | 0.552 ± 0.001 |
| no_mech_params | 0.370 ± 0.003 | 0.374 ± 0.004 | 0.392 ± 0.003 | 0.399 ± 0.005 | 0.464 ± 0.003 | 0.569 ± 0.001 |
| no_speed_heading | 0.378 ± 0.002 | 0.387 ± 0.001 | 0.400 ± 0.003 | 0.415 ± 0.005 | 0.456 ± 0.002 | 0.554 ± 0.003 |
| window_0.2 | 0.387 ± 0.002 | 0.394 ± 0.002 | 0.407 ± 0.002 | 0.424 ± 0.003 | 0.450 ± 0.002 | 0.544 ± 0.003 |
| window_0.5 | 0.385 ± 0.002 | 0.391 ± 0.003 | 0.405 ± 0.003 | 0.417 ± 0.004 | 0.451 ± 0.002 | 0.544 ± 0.003 |
| window_1.0 | 0.383 ± 0.002 | 0.393 ± 0.003 | 0.402 ± 0.002 | 0.417 ± 0.003 | 0.454 ± 0.002 | 0.545 ± 0.003 |

M4 ablations, GRU window length:

| Model | macro_f1 v1 | macro_f1 v2 | macro_pr_auc v1 | macro_pr_auc v2 | cost_bayes v1 | cost_bayes v2 |
|---|---|---|---|---|---|---|
| window_0.2 | 0.345 ± 0.008 | 0.359 ± 0.006 | 0.389 ± 0.012 | 0.412 ± 0.007 | 0.469 ± 0.013 | 0.548 ± 0.003 |
| window_0.5 | 0.347 ± 0.009 | 0.359 ± 0.006 | 0.393 ± 0.013 | 0.411 ± 0.006 | 0.462 ± 0.010 | 0.549 ± 0.004 |
| window_1.0 | 0.346 ± 0.008 | 0.358 ± 0.006 | 0.393 ± 0.010 | 0.411 ± 0.007 | 0.462 ± 0.007 | 0.548 ± 0.004 |
| full | 0.346 ± 0.007 | 0.357 ± 0.005 | 0.390 ± 0.013 | 0.411 ± 0.008 | 0.467 ± 0.013 | 0.549 ± 0.005 |

Generalisation (macro-F1 on the held-out condition's main-test rows):

| Split | Model | in-dist v1 | held out v1 | in-dist v2 | held out v2 |
|---|---|---|---|---|---|
| unseen_speed | snapshot_xgb | 0.312 ± 0.003 | 0.329 ± 0.004 | 0.325 ± 0.002 | 0.330 ± 0.004 |
| unseen_speed | history_xgb | 0.343 ± 0.003 | 0.343 ± 0.003 | 0.348 ± 0.003 | 0.356 ± 0.009 |
| unseen_speed | gru | 0.276 ± 0.012 | 0.206 ± 0.014 | 0.294 ± 0.009 | 0.218 ± 0.038 |
| density | snapshot_xgb | 0.366 ± 0.005 | 0.361 ± 0.009 | 0.396 ± 0.009 | 0.385 ± 0.006 |
| density | history_xgb | 0.385 ± 0.007 | 0.393 ± 0.011 | 0.416 ± 0.006 | 0.409 ± 0.006 |
| density | gru | 0.336 ± 0.009 | 0.328 ± 0.009 | 0.367 ± 0.013 | 0.346 ± 0.011 |
| mechanism | snapshot_xgb | 0.327 ± 0.004 | 0.217 ± 0.007 | 0.331 ± 0.003 | 0.232 ± 0.011 |
| mechanism | history_xgb | 0.350 ± 0.004 | 0.245 ± 0.003 | 0.353 ± 0.003 | 0.258 ± 0.002 |
| mechanism | gru | 0.319 ± 0.011 | 0.163 ± 0.027 | 0.325 ± 0.003 | 0.146 ± 0.075 |

Task B (LTM early warning), PR-AUC (prevalence in brackets):

| Subset | H (s) | Model | v1 | v2 |
|---|---|---|---|---|
| all | 0.5 | gru | 0.962 ± 0.002 (0.058) | 0.925 ± 0.002 (0.042) |
| all | 0.5 | history_xgb | 0.938 ± 0.000 (0.058) | 0.903 ± 0.001 (0.042) |
| all | 0.5 | snapshot_xgb | 0.852 ± 0.000 (0.058) | 0.835 ± 0.001 (0.042) |
| all | 1 | gru | 0.930 ± 0.001 (0.117) | 0.882 ± 0.001 (0.085) |
| all | 1 | history_xgb | 0.923 ± 0.001 (0.117) | 0.877 ± 0.001 (0.085) |
| all | 1 | snapshot_xgb | 0.916 ± 0.001 (0.117) | 0.872 ± 0.001 (0.085) |
| all | 2 | gru | 0.822 ± 0.002 (0.220) | 0.744 ± 0.002 (0.161) |
| all | 2 | history_xgb | 0.823 ± 0.001 (0.220) | 0.747 ± 0.001 (0.161) |
| all | 2 | snapshot_xgb | 0.815 ± 0.001 (0.220) | 0.737 ± 0.001 (0.161) |
| pre_t310 | 0.5 | gru | 0.032 ± 0.004 (0.001) | 0.033 ± 0.002 (0.001) |
| pre_t310 | 0.5 | history_xgb | 0.030 ± 0.005 (0.001) | 0.028 ± 0.002 (0.001) |
| pre_t310 | 0.5 | snapshot_xgb | 0.018 ± 0.001 (0.001) | 0.029 ± 0.002 (0.001) |
| pre_t310 | 1 | gru | 0.032 ± 0.001 (0.002) | 0.051 ± 0.003 (0.005) |
| pre_t310 | 1 | history_xgb | 0.031 ± 0.001 (0.002) | 0.048 ± 0.001 (0.005) |
| pre_t310 | 1 | snapshot_xgb | 0.028 ± 0.000 (0.002) | 0.045 ± 0.001 (0.005) |
| pre_t310 | 2 | gru | 0.453 ± 0.005 (0.109) | 0.347 ± 0.006 (0.081) |
| pre_t310 | 2 | history_xgb | 0.465 ± 0.002 (0.109) | 0.361 ± 0.005 (0.081) |
| pre_t310 | 2 | snapshot_xgb | 0.446 ± 0.002 (0.109) | 0.337 ± 0.003 (0.081) |

Lead time from decision to failure, median (10 %–90 %) in s:

| Class | v1 | v2 |
|---|---|---|
| PING_PONG | 0.93 (0.45–1.52), n 5977 | 0.89 (0.45–1.42), n 8272 |
| TOO_EARLY | 0.29 (0.05–0.74), n 1313 | 0.21 (0.05–0.62), n 961 |
| TOO_LATE | 0.88 (0.60–1.24), n 69567 | 0.87 (0.57–1.20), n 48138 |
| WRONG_CELL | 0.47 (0.08–1.19), n 5809 | 0.39 (0.07–0.91), n 9280 |

## c) Do the v1 conclusions hold in v2?

| Conclusion | v1 | v2 |
|---|---|---|
| History XGB > snapshot XGB (macro-F1, CIs disjoint) | **holds** (0.384 vs 0.355) | **holds** (0.391 vs 0.365) |
| History XGB > snapshot XGB (macro PR-AUC) | **holds** (0.405 vs 0.390) | **holds** (0.417 vs 0.401) |
| No sequence model beats history XGB (macro-F1) | **holds** (best seq 0.346 vs 0.384) | **holds** (best seq 0.358 vs 0.391) |
| Natural class mix + calibration gives the lowest cost | **holds** (lowest: history_xgb_unweighted 0.449) | **holds** (lowest: history_xgb_unweighted 0.547) |
| Natural class mix gives the best macro PR-AUC | **holds** (best: history_xgb_unweighted 0.421) | **holds** (best: history_xgb_unweighted 0.433) |
| Calibrated ECE <= 0.02 for every model | **does not hold** (max 0.035) | **does not hold** (max 0.034) |
| Window length does not matter (0.2 s within 0.005 of 2 s, XGB) | **holds** (Δ +0.003) | **holds** (Δ +0.002) |
| GRU flat over window length (range <= 0.01) | **holds** (range 0.002) | **holds** (range 0.002) |
| Largest ablation drop: without mechanism parameters | **holds** (no_mech_params -0.014) | **holds** (no_mech_params -0.017) |
| A3 → CHO/LTM transfer fails (Δ < −0.05 for every model) | **holds** (gru -0.157, history_xgb -0.105, snapshot_xgb -0.111) | **holds** (gru -0.179, history_xgb -0.095, snapshot_xgb -0.099) |
| Density transfer fine (|Δ| <= 0.02 for every model) | **holds** (gru -0.007, history_xgb +0.008, snapshot_xgb -0.005) | **does not hold** (gru -0.020, history_xgb -0.008, snapshot_xgb -0.011) |
| Task B pre-T310, H = 2 s: history XGB > snapshot XGB (PR-AUC) | **holds** (0.465 vs 0.446) | **holds** (0.361 vs 0.337) |

## d) v2-only analyses

### Attempts opened automatically after an LTM switch (`attempt_origin == ltm_kept_candidates`)

Same trained v2 models (calibrated on the full validation split), test rows filtered. Not retrained.

| Model | Subset | n | macro-F1 | macro PR-AUC | cost |
|---|---|---|---|---|---|
| snapshot_xgb | all test attempts | 26125 | 0.365 ± 0.002 | 0.401 ± 0.003 | 0.555 ± 0.002 |
| snapshot_xgb | without ltm_kept_candidates | 23701 | 0.368 ± 0.002 | 0.401 ± 0.003 | 0.532 ± 0.002 |
| snapshot_xgb | LTM: all | 10827 | 0.283 ± 0.003 | 0.336 ± 0.002 | 0.609 ± 0.003 |
| snapshot_xgb | LTM: trigger only | 8403 | 0.281 ± 0.004 | 0.334 ± 0.001 | 0.560 ± 0.003 |
| snapshot_xgb | LTM: ltm_kept_candidates only | 2424 | 0.187 ± 0.005 | 0.275 ± 0.005 | 0.778 ± 0.013 |
| history_xgb | all test attempts | 26125 | 0.391 ± 0.003 | 0.417 ± 0.004 | 0.548 ± 0.002 |
| history_xgb | without ltm_kept_candidates | 23701 | 0.394 ± 0.002 | 0.417 ± 0.003 | 0.523 ± 0.002 |
| history_xgb | LTM: all | 10827 | 0.308 ± 0.006 | 0.346 ± 0.003 | 0.609 ± 0.003 |
| history_xgb | LTM: trigger only | 8403 | 0.309 ± 0.006 | 0.342 ± 0.002 | 0.557 ± 0.005 |
| history_xgb | LTM: ltm_kept_candidates only | 2424 | 0.206 ± 0.011 | 0.284 ± 0.006 | 0.790 ± 0.013 |
| history_xgb_unweighted | all test attempts | 26125 | 0.344 ± 0.009 | 0.433 ± 0.003 | 0.547 ± 0.003 |
| history_xgb_unweighted | without ltm_kept_candidates | 23701 | 0.348 ± 0.008 | 0.433 ± 0.002 | 0.523 ± 0.002 |
| history_xgb_unweighted | LTM: all | 10827 | 0.272 ± 0.002 | 0.353 ± 0.003 | 0.610 ± 0.006 |
| history_xgb_unweighted | LTM: trigger only | 8403 | 0.272 ± 0.001 | 0.349 ± 0.001 | 0.561 ± 0.004 |
| history_xgb_unweighted | LTM: ltm_kept_candidates only | 2424 | 0.187 ± 0.009 | 0.291 ± 0.005 | 0.782 ± 0.014 |
| gru | all test attempts | 26125 | 0.357 ± 0.005 | 0.411 ± 0.008 | 0.549 ± 0.005 |
| gru | without ltm_kept_candidates | 23701 | 0.361 ± 0.006 | 0.412 ± 0.008 | 0.526 ± 0.005 |
| gru | LTM: all | 10827 | 0.272 ± 0.016 | 0.337 ± 0.006 | 0.607 ± 0.004 |
| gru | LTM: trigger only | 8403 | 0.277 ± 0.016 | 0.339 ± 0.009 | 0.558 ± 0.005 |
| gru | LTM: ltm_kept_candidates only | 2424 | 0.163 ± 0.020 | 0.274 ± 0.006 | 0.775 ± 0.005 |

LTM class balance by origin (all Task-A samples, v2): count (% of the row)

| Origin | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL | n |
|---|---|---|---|---|---|---|
| ltm_kept_candidates | 7,071 (62.8 %) | 1,818 (16.1 %) | 1,635 (14.5 %) | 11 (0.1 %) | 725 (6.4 %) | 11,260 |
| trigger | 22,814 (51.8 %) | 3,277 (7.4 %) | 16,025 (36.4 %) | 7 (0.0 %) | 1,924 (4.4 %) | 44,047 |

### TOO_LATE attempts by coverage class (v2)

AVOIDABLE: the best cell's 200 ms-averaged SINR stayed >= Qout over [T310 start − 200 ms, RLF]; UNAVOIDABLE: it never reached Qout; MARGINAL: in between (sim_v2/hosim/labeling.py).

| Mechanism | TOO_LATE n | AVOIDABLE | MARGINAL | UNAVOIDABLE | other / unknown | TOO_LATE per UE-min | AVOIDABLE per UE-min |
|---|---|---|---|---|---|---|---|
| a3 | 14,938 | 14,938 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) | 0 | 3.70 | 3.70 |
| cho | 15,540 | 15,540 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) | 0 | 3.85 | 3.85 |
| ltm | 17,660 | 17,660 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) | 0 | 4.38 | 4.38 |

Stricter rule (fix 5, sim-v2b): `sim_v2/results_v2/avoidability/summary.md`. Counts there are slightly lower (47,321 TOO_LATE) because they exclude the `dataset` / `dataset_randomized` folders.

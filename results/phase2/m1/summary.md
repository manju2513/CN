# Phase 2 — milestone 1: dataset inspection

## Format

- Sources: default, randomized; 24 episodes, 12 distinct simulator seeds, ISD [np.float64(150.0)] m, 60 s each, 50 UEs.
- Windows: 200 steps x 5 cells (serving + top-4 by L3) x 3 features (L1 RSRP, L3 RSRP, SINR); 10 ms sampling = 2.0 s; L3 updates every 40 ms (stair-steps), L1 is a 40 ms moving average sampled every 10 ms.
- Non-finite values in selected windows: 0.
- Context: speed_kmh, heading_rad, mechanism, 19 mechanism-parameter columns (NaN for other mechanisms' parameters).

Rows kept by each filter (all decision events -> Task-A samples):

| filter | rows_left |
|---|---|
| all decision-event rows | 53673 |
| decision event == ATTEMPT | 17788 |
| full 2 s window (drop warm-up) | 17173 |
| not in last 3.0 s of episode | 16309 |
| label in the 5 task classes | 13357 |

## Labels of all ATTEMPT rows (before filtering)

| phase1_label | count | used_as |
|---|---|---|
| TOO_LATE | 6480 | TOO_LATE |
| SUCCESS | 6284 | SUCCESS |
| PREP_RELEASED | 3137 | excluded |
| PING_PONG | 723 | PING_PONG |
| WRONG_CELL | 675 | WRONG_CELL |
| UNRESOLVED | 315 | excluded |
| TOO_EARLY | 115 | TOO_EARLY |
| PREV_HO_FAILURE | 47 | excluded |
| FAILURE_REEST_TARGET | 8 | excluded |
| RLF_SOURCE_REEST_SOURCE | 4 | excluded |

## Task-A class counts (after filtering)

| mechanism | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| a3 | 1542 | 114 | 1905 | 55 | 255 |
| cho | 2272 | 140 | 1679 | 53 | 219 |
| ltm | 2077 | 404 | 2486 | 1 | 155 |
| all | 5891 | 658 | 6070 | 109 | 629 |

By mechanism and speed class:

| mechanism | speed_class | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|---|
| a3 | <10 | 121 | 0 | 9 | 0 | 0 |
| a3 | 10-45 | 394 | 22 | 453 | 5 | 26 |
| a3 | 45-90 | 557 | 54 | 688 | 7 | 92 |
| a3 | >=90 | 470 | 38 | 755 | 43 | 137 |
| cho | <10 | 116 | 1 | 15 | 0 | 0 |
| cho | 10-45 | 693 | 39 | 330 | 2 | 25 |
| cho | 45-90 | 662 | 48 | 547 | 12 | 54 |
| cho | >=90 | 801 | 52 | 787 | 39 | 140 |
| ltm | <10 | 216 | 40 | 22 | 0 | 3 |
| ltm | 10-45 | 713 | 96 | 530 | 0 | 22 |
| ltm | 45-90 | 519 | 110 | 630 | 1 | 32 |
| ltm | >=90 | 629 | 158 | 1304 | 0 | 98 |

Merged 3-class variant: {'FAILURE': 6808, 'SUCCESS': 5891, 'PING_PONG': 658}

By source dataset:

| source | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| default | 3134 | 255 | 3247 | 87 | 355 |
| randomized | 2757 | 403 | 2823 | 22 | 274 |

## Main split (group = seed, stratified by ['mechanism', 'isd_m'])

| split | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL | groups |
|---|---|---|---|---|---|---|
| test | 1431 | 115 | 1475 | 25 | 187 | 3 |
| train | 3053 | 358 | 3329 | 61 | 317 | 6 |
| val | 1407 | 185 | 1266 | 23 | 125 | 3 |

Generalisation splits (rows):

| split | train | val | test | unused |
|---|---|---|---|---|
| unseen_speed | 3813 | 1869 | 1009 | 6666 |
| density | 7118 | 3006 | 0 | 3233 |
| mechanism | 1947 | 685 | 9486 | 1239 |

## Duplicate check

| split rule | rows | exact_duplicate_rows_total | exact_duplicate_rows_across_splits | same_moment_rows_across_splits | groups_in_more_than_one_split |
|---|---|---|---|---|---|
| main | 13357 | 492 | 0 | 0 | 0 |
| if grouped by episode instead of seed | 13357 | 492 | 158 | 168 | 6 |
| if grouped by trajectory (seed+UE) | 13357 | 492 | 0 | 0 | 12 |

## Single-column leakage probe (depth-4 tree, macro-F1 on test)

| column | macro_f1_test | majority_macro_f1 | is_feature |
|---|---|---|---|
| speed_kmh | 0.183 | 0.125 | True |
| speed_now_mps | 0.182 | 0.125 | False |
| target | 0.134 | 0.125 | False |
| p_exec_offset_dB | 0.129 | 0.125 | True |
| p_prep_offset_dB | 0.124 | 0.125 | True |
| p_exec_time_to_trigger_ms | 0.122 | 0.125 | True |
| p_ltm_time_to_trigger_ms | 0.101 | 0.125 | True |
| mobility_model | 0.1 | 0.125 | False |
| serving | 0.066 | 0.125 | False |
| p_candidate_add_offset_dB | 0.065 | 0.125 | True |
| p_ltm_offset_dB | 0.065 | 0.125 | True |
| heading_rad | 0.06 | 0.125 | True |
| ue | 0.046 | 0.125 | False |
| t_s | 0.04 | 0.125 | False |
| p_hysteresis_dB | 0.016 | 0.125 | True |
| p_a3_offset_dB | 0.016 | 0.125 | True |
| p_time_to_trigger_ms | 0.016 | 0.125 | True |
| mechanism | 0.015 | 0.125 | True |
| window_valid_steps | 0.014 | 0.125 | False |
| env_group | 0.003 | 0.125 | False |

## Samples per 60 s episode (50 UEs)

| mechanism | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| a3 | 192.8 | 14.2 | 238.1 | 6.9 | 31.9 |
| cho | 284.0 | 17.5 | 209.9 | 6.6 | 27.4 |
| ltm | 259.6 | 50.5 | 310.8 | 0.1 | 19.4 |

Episodes needed (all mechanisms mixed) for 500 training samples per class at a 70 % train share:

| class | per_episode_avg_over_mechanisms | episodes_for_500_in_train |
|---|---|---|
| SUCCESS | 245.5 | 3 |
| PING_PONG | 27.4 | 27 |
| TOO_LATE | 252.9 | 3 |
| TOO_EARLY | 4.5 | 158 |
| WRONG_CELL | 26.2 | 28 |

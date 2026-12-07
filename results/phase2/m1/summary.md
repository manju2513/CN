# Phase 2 — milestone 1: dataset inspection

## Format

- Sources: default, randomized, isd150_default, isd150_rand, isd100_default, isd100_rand, isd200_default, isd200_rand; 264 episodes, 252 distinct simulator seeds, ISD [np.float64(100.0), np.float64(150.0), np.float64(200.0)] m, 60 s each, 50 UEs.
- Windows: 200 steps x 5 cells (serving + top-4 by L3) x 3 features (L1 RSRP, L3 RSRP, SINR); 10 ms sampling = 2.0 s; L3 updates every 40 ms (stair-steps), L1 is a 40 ms moving average sampled every 10 ms.
- Non-finite values in selected windows: 0.
- Context: speed_kmh, heading_rad, mechanism, 19 mechanism-parameter columns (NaN for other mechanisms' parameters).

Rows kept by each filter (all decision events -> Task-A samples):

| filter | rows_left |
|---|---|
| all decision-event rows | 543213 |
| decision event == ATTEMPT | 181574 |
| full 2 s window (drop warm-up) | 175880 |
| not in last 3.0 s of episode | 166821 |
| label in the 5 task classes | 139567 |

## Labels of all ATTEMPT rows (before filtering)

| phase1_label | count | used_as |
|---|---|---|
| TOO_LATE | 74445 | TOO_LATE |
| SUCCESS | 60409 | SUCCESS |
| PREP_RELEASED | 28517 | excluded |
| PING_PONG | 6417 | PING_PONG |
| WRONG_CELL | 6284 | WRONG_CELL |
| UNRESOLVED | 3435 | excluded |
| TOO_EARLY | 1407 | TOO_EARLY |
| PREV_HO_FAILURE | 545 | excluded |
| FAILURE_REEST_TARGET | 77 | excluded |
| RLF_SOURCE_REEST_SOURCE | 38 | excluded |

## Task-A class counts (after filtering)

| mechanism | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| a3 | 16482 | 1147 | 21397 | 676 | 2492 |
| cho | 20804 | 1012 | 22218 | 607 | 1867 |
| ltm | 19615 | 3818 | 25952 | 30 | 1450 |
| all | 56901 | 5977 | 69567 | 1313 | 5809 |

By mechanism and speed class:

| mechanism | speed_class | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|---|
| a3 | <10 | 1502 | 2 | 109 | 0 | 3 |
| a3 | 10-45 | 4277 | 190 | 4486 | 34 | 202 |
| a3 | 45-90 | 5230 | 465 | 7029 | 129 | 791 |
| a3 | >=90 | 5473 | 490 | 9773 | 513 | 1496 |
| cho | <10 | 1499 | 2 | 247 | 2 | 1 |
| cho | 10-45 | 5631 | 280 | 4410 | 16 | 178 |
| cho | 45-90 | 6371 | 409 | 7174 | 165 | 521 |
| cho | >=90 | 7303 | 321 | 10387 | 424 | 1167 |
| ltm | <10 | 2366 | 408 | 122 | 2 | 24 |
| ltm | 10-45 | 5781 | 881 | 4733 | 4 | 156 |
| ltm | 45-90 | 5549 | 1115 | 7873 | 3 | 382 |
| ltm | >=90 | 5919 | 1414 | 13224 | 21 | 888 |

Merged 3-class variant: {'FAILURE': 76689, 'SUCCESS': 56901, 'PING_PONG': 5977}

By source dataset:

| source | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| default | 3134 | 255 | 3247 | 87 | 355 |
| isd100_default | 3815 | 198 | 4657 | 49 | 286 |
| isd100_rand | 2857 | 258 | 5008 | 15 | 196 |
| isd150_default | 22944 | 1963 | 23042 | 665 | 2452 |
| isd150_rand | 14493 | 2146 | 23437 | 211 | 1330 |
| isd200_default | 3980 | 405 | 3696 | 176 | 565 |
| isd200_rand | 2921 | 349 | 3657 | 88 | 351 |
| randomized | 2757 | 403 | 2823 | 22 | 274 |

## Main split (group = seed, stratified by ['mechanism', 'isd_m'])

| split | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL | groups |
|---|---|---|---|---|---|---|
| test | 9588 | 980 | 11410 | 219 | 976 | 42 |
| train | 38746 | 3885 | 47051 | 865 | 3916 | 168 |
| val | 8567 | 1112 | 11106 | 229 | 917 | 42 |

Generalisation splits (rows):

| split | train | val | test | unused |
|---|---|---|---|---|
| unseen_speed | 54845 | 12854 | 10119 | 61749 |
| density | 74822 | 14768 | 33527 | 16450 |
| mechanism | 28532 | 6577 | 97373 | 7085 |

## Duplicate check

| split rule | rows | exact_duplicate_rows_total | exact_duplicate_rows_across_splits | same_moment_rows_across_splits | groups_in_more_than_one_split |
|---|---|---|---|---|---|
| main | 139567 | 492 | 0 | 0 | 0 |
| if grouped by episode instead of seed | 139567 | 492 | 164 | 166 | 6 |
| if grouped by trajectory (seed+UE) | 139567 | 492 | 0 | 0 | 250 |

## Single-column leakage probe (depth-4 tree, macro-F1 on test)

| column | macro_f1_test | shuffled_mean | shuffled_max | excess_over_shuffled_max | is_feature |
|---|---|---|---|---|---|
| ue | 0.191 | 0.089 | 0.123 | 0.068 | False |
| env_group | 0.136 | 0.093 | 0.128 | 0.008 | False |
| p_hysteresis_dB | 0.084 | 0.058 | 0.08 | 0.005 | True |
| window_valid_steps | 0.132 | 0.132 | 0.132 | 0.0 | False |
| p_a3_offset_dB | 0.073 | 0.05 | 0.079 | -0.006 | True |
| speed_now_mps | 0.114 | 0.091 | 0.12 | -0.006 | False |
| p_exec_offset_dB | 0.069 | 0.04 | 0.076 | -0.008 | True |
| speed_kmh | 0.113 | 0.083 | 0.123 | -0.01 | True |
| p_candidate_add_offset_dB | 0.041 | 0.038 | 0.073 | -0.031 | True |
| serving | 0.072 | 0.064 | 0.104 | -0.032 | False |
| heading_rad | 0.065 | 0.058 | 0.118 | -0.054 | True |
| target | 0.061 | 0.075 | 0.119 | -0.058 | False |
| mobility_model | 0.1 | 0.109 | 0.159 | -0.058 | False |
| mechanism | 0.032 | 0.068 | 0.096 | -0.064 | True |
| p_prep_offset_dB | 0.057 | 0.066 | 0.125 | -0.067 | True |
| p_exec_time_to_trigger_ms | 0.066 | 0.059 | 0.135 | -0.069 | True |
| p_ltm_time_to_trigger_ms | 0.051 | 0.049 | 0.121 | -0.07 | True |
| p_time_to_trigger_ms | 0.052 | 0.065 | 0.136 | -0.084 | True |
| p_ltm_offset_dB | 0.05 | 0.056 | 0.135 | -0.084 | True |
| t_s | 0.026 | 0.062 | 0.131 | -0.105 | False |

## Samples per 60 s episode (50 UEs)

| mechanism | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| a3 | 187.3 | 13.0 | 243.1 | 7.7 | 28.3 |
| cho | 236.4 | 11.5 | 252.5 | 6.9 | 21.2 |
| ltm | 222.9 | 43.4 | 294.9 | 0.3 | 16.5 |

Episodes needed (all mechanisms mixed) for 500 training samples per class at a 70 % train share:

| class | per_episode_avg_over_mechanisms | episodes_for_500_in_train |
|---|---|---|
| SUCCESS | 215.5 | 4 |
| PING_PONG | 22.6 | 32 |
| TOO_LATE | 263.5 | 3 |
| TOO_EARLY | 5.0 | 144 |
| WRONG_CELL | 22.0 | 33 |

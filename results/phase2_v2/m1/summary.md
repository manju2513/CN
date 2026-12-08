# Phase 2 — milestone 1: dataset inspection

## Format

- Sources: default, randomized, isd150_default, isd150_rand, isd100_default, isd100_rand, isd200_default, isd200_rand; 264 episodes, 252 distinct simulator seeds, ISD [np.float64(100.0), np.float64(150.0), np.float64(200.0)] m, 60 s each, 50 UEs.
- Windows: 200 steps x 5 cells (serving + top-4 by L3) x 3 features (L1 RSRP, L3 RSRP, SINR); 10 ms sampling = 2.0 s; L3 updates every 40 ms (stair-steps), L1 is a 40 ms moving average sampled every 10 ms.
- Non-finite values in selected windows: 0.
- Context: speed_kmh, heading_rad, mechanism, 19 mechanism-parameter columns (NaN for other mechanisms' parameters).

Rows kept by each filter (all decision events -> Task-A samples):

| filter | rows_left |
|---|---|
| all decision-event rows | 569443 |
| decision event == ATTEMPT | 199982 |
| full 2 s window (drop warm-up) | 193843 |
| not in last 3.0 s of episode | 183857 |
| label in the 5 task classes | 148098 |

## Labels of all ATTEMPT rows (before filtering)

| phase1_label | count | used_as |
|---|---|---|
| SUCCESS | 86463 | SUCCESS |
| TOO_LATE | 51563 | TOO_LATE |
| PREP_RELEASED | 37711 | excluded |
| WRONG_CELL | 10030 | WRONG_CELL |
| PING_PONG | 8881 | PING_PONG |
| UNRESOLVED | 3685 | excluded |
| TOO_EARLY | 1037 | TOO_EARLY |
| PREV_HO_FAILURE | 461 | excluded |
| FAILURE_REEST_TARGET | 123 | excluded |
| RLF_SOURCE_REEST_SOURCE | 28 | excluded |

## Task-A class counts (after filtering)

| mechanism | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| a3 | 23576 | 1601 | 14938 | 472 | 3169 |
| cho | 27986 | 1576 | 15540 | 471 | 3462 |
| ltm | 29885 | 5095 | 17660 | 18 | 2649 |
| all | 81447 | 8272 | 48138 | 961 | 9280 |

By mechanism and speed class:

| mechanism | speed_class | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|---|
| a3 | <10 | 1591 | 2 | 18 | 0 | 6 |
| a3 | 10-45 | 6369 | 302 | 2665 | 15 | 258 |
| a3 | 45-90 | 7562 | 648 | 4864 | 94 | 993 |
| a3 | >=90 | 8054 | 649 | 7391 | 363 | 1912 |
| cho | <10 | 1504 | 2 | 237 | 2 | 2 |
| cho | 10-45 | 7790 | 374 | 2567 | 2 | 368 |
| cho | 45-90 | 8741 | 627 | 5021 | 89 | 1015 |
| cho | >=90 | 9951 | 573 | 7715 | 378 | 2077 |
| ltm | <10 | 2424 | 417 | 65 | 1 | 24 |
| ltm | 10-45 | 8580 | 1092 | 2508 | 4 | 352 |
| ltm | 45-90 | 8939 | 1536 | 5217 | 2 | 749 |
| ltm | >=90 | 9942 | 2050 | 9870 | 11 | 1524 |

Merged 3-class variant: {'SUCCESS': 81447, 'FAILURE': 58379, 'PING_PONG': 8272}

By source dataset:

| source | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| default | 4387 | 371 | 2118 | 60 | 580 |
| isd100_default | 5757 | 307 | 2936 | 30 | 534 |
| isd100_rand | 4431 | 321 | 3604 | 7 | 346 |
| isd150_default | 32204 | 2875 | 14938 | 494 | 3979 |
| isd150_rand | 21087 | 2835 | 17721 | 155 | 2094 |
| isd200_default | 5571 | 564 | 2369 | 134 | 821 |
| isd200_rand | 4121 | 496 | 2597 | 64 | 510 |
| randomized | 3889 | 503 | 1855 | 17 | 416 |

## Main split (group = seed, stratified by ['mechanism', 'isd_m'])

| split | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL | groups |
|---|---|---|---|---|---|---|
| test | 14574 | 1585 | 8181 | 152 | 1633 | 42 |
| train | 53405 | 5462 | 30686 | 671 | 6165 | 168 |
| val | 13468 | 1225 | 9271 | 138 | 1482 | 42 |

Generalisation splits (rows):

| split | train | val | test | unused |
|---|---|---|---|---|
| unseen_speed | 55483 | 14793 | 10767 | 67055 |
| density | 74753 | 18900 | 35520 | 18925 |
| mechanism | 27703 | 8330 | 104342 | 7723 |

## Duplicate check

| split rule | rows | exact_duplicate_rows_total | exact_duplicate_rows_across_splits | same_moment_rows_across_splits | groups_in_more_than_one_split |
|---|---|---|---|---|---|
| main | 148098 | 320 | 0 | 0 | 0 |
| if grouped by episode instead of seed | 148098 | 320 | 168 | 174 | 4 |
| if grouped by trajectory (seed+UE) | 148098 | 320 | 0 | 0 | 250 |

## Single-column leakage probe (depth-4 tree, macro-F1 on test)

| column | macro_f1_test | shuffled_mean | shuffled_max | excess_over_shuffled_max | is_feature |
|---|---|---|---|---|---|
| env_group | 0.113 | 0.051 | 0.075 | 0.038 | False |
| speed_kmh | 0.118 | 0.055 | 0.095 | 0.023 | True |
| speed_now_mps | 0.12 | 0.079 | 0.097 | 0.022 | False |
| heading_rad | 0.077 | 0.04 | 0.059 | 0.019 | True |
| p_exec_time_to_trigger_ms | 0.114 | 0.055 | 0.106 | 0.008 | True |
| serving | 0.137 | 0.09 | 0.136 | 0.001 | False |
| window_valid_steps | 0.095 | 0.095 | 0.095 | 0.0 | False |
| p_exec_offset_dB | 0.089 | 0.055 | 0.096 | -0.006 | True |
| mobility_model | 0.092 | 0.074 | 0.107 | -0.015 | False |
| p_ltm_offset_dB | 0.039 | 0.048 | 0.064 | -0.025 | True |
| p_prep_offset_dB | 0.078 | 0.054 | 0.105 | -0.026 | True |
| ue | 0.08 | 0.073 | 0.107 | -0.027 | False |
| t_s | 0.048 | 0.046 | 0.093 | -0.046 | False |
| target | 0.081 | 0.084 | 0.127 | -0.046 | False |
| mechanism | 0.039 | 0.066 | 0.107 | -0.068 | True |
| p_a3_offset_dB | 0.03 | 0.056 | 0.109 | -0.079 | True |
| p_ltm_time_to_trigger_ms | 0.064 | 0.077 | 0.15 | -0.087 | True |
| p_hysteresis_dB | 0.05 | 0.058 | 0.143 | -0.094 | True |
| p_candidate_add_offset_dB | 0.041 | 0.089 | 0.138 | -0.097 | True |
| p_time_to_trigger_ms | 0.046 | 0.093 | 0.153 | -0.106 | True |

## Samples per 60 s episode (50 UEs)

| mechanism | SUCCESS | PING_PONG | TOO_LATE | TOO_EARLY | WRONG_CELL |
|---|---|---|---|---|---|
| a3 | 267.9 | 18.2 | 169.8 | 5.4 | 36.0 |
| cho | 318.0 | 17.9 | 176.6 | 5.4 | 39.3 |
| ltm | 339.6 | 57.9 | 200.7 | 0.2 | 30.1 |

Episodes needed (all mechanisms mixed) for 500 training samples per class at a 70 % train share:

| class | per_episode_avg_over_mechanisms | episodes_for_500_in_train |
|---|---|---|
| SUCCESS | 308.5 | 3 |
| PING_PONG | 31.3 | 23 |
| TOO_LATE | 182.3 | 4 |
| TOO_EARLY | 3.6 | 197 |
| WRONG_CELL | 35.2 | 21 |

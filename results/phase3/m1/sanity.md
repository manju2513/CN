# Phase 3 milestone 1: sanity runs

3 training-seed episodes per (mechanism, policy), 60 s decisions + tail, 50 UEs, ISD 150 m, speed mix as Phase 1. Per-UE event-triggered mode, XGBoost predictor in the state. Mean ± 95 % CI over episodes (few episodes: indicative only).

## Fixed parameters vs random agent

| mech | policy | outcome_cost_per_ue_min | reward_per_decision | too_late_per_ue_min | ping_pong_per_ue_min | too_early_per_ue_min | wrong_cell_per_ue_min | rlf_per_ue_min | ho_per_ue_s | n_decisions | n_transitions | unresolved | orphan_events | unknown_labels | decisions_with_outcome | wall_s | policy_ms_per_decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a3 | fixed | 27.980 ± 5.219 | -1.664 ± 0.216 | 4.103 ± 0.784 | 0.559 ± 0.113 | 0.143 ± 0.150 | 1.255 ± 0.184 | 4.201 ± 0.794 | 0.141 ± 0.005 | 925.000 | 925.000 | 29 | 12 | 0 | 0.760 | 144.607 | 13.788 |
| a3 | random | 30.540 ± 4.846 | -1.508 ± 0.128 | 4.325 ± 0.785 | 0.345 ± 0.046 | 0.130 ± 0.102 | 0.975 ± 0.327 | 5.040 ± 0.699 | 0.110 ± 0.006 | 1102.667 | 1102.667 | 17 | 12 | 0 | 0.580 | 131.361 | 13.878 |
| cho | fixed | 23.093 ± 4.957 | -0.628 ± 0.083 | 3.004 ± 0.820 | 0.585 ± 0.134 | 0.169 ± 0.056 | 1.353 ± 0.166 | 3.108 ± 0.797 | 0.157 ± 0.008 | 2111.000 | 2111.000 | 34 | 1 | 0 | 0.336 | 185.929 | 13.267 |
| cho | random | 23.060 ± 3.471 | -0.596 ± 0.047 | 3.317 ± 0.607 | 0.338 ± 0.056 | 0.098 ± 0.058 | 1.073 ± 0.233 | 3.492 ± 0.637 | 0.133 ± 0.004 | 2205.667 | 2205.667 | 22 | 1 | 0 | 0.289 | 176.765 | 12.644 |
| ltm | fixed | 29.980 ± 5.797 | -0.632 ± 0.084 | 4.760 ± 1.061 | 1.027 ± 0.160 | 0.007 ± 0.013 | 0.754 ± 0.013 | 4.845 ± 1.073 | 0.135 ± 0.003 | 2652.333 | 2652.333 | 24 | 7 | 0 | 0.262 | 207.611 | 11.452 |
| ltm | random | 30.727 ± 3.835 | -0.644 ± 0.040 | 5.014 ± 0.759 | 1.060 ± 0.313 | 0.013 ± 0.013 | 0.605 ± 0.022 | 5.092 ± 0.766 | 0.120 ± 0.011 | 2669.667 | 2669.667 | 24 | 7 | 0 | 0.241 | 201.917 | 11.525 |

`outcome_cost_per_ue_min`: Phase 2 outcome costs charged to decisions, per UE-minute. `decisions_with_outcome`: share of decisions charged with at least one outcome (the rest led to no handover and no failure: reward = penalties only). `orphan_events`: outcome events of UEs that had not been asked for a decision yet.

## Predictor at Phase 3 decision points

Decisions charged with exactly one 5-class outcome. The predictor was trained at attempt instants (measurement report / first preparation); decision points come earlier (watch condition), so its calibration is checked here: mean predicted probability vs observed frequency, and NLL vs the base-rate NLL.

| mech | policy | n | freq_SUCCESS | freq_PING_PONG | freq_TOO_LATE | freq_TOO_EARLY | freq_WRONG_CELL | meanp_SUCCESS | meanp_PING_PONG | meanp_TOO_LATE | meanp_TOO_EARLY | meanp_WRONG_CELL | nll | nll_base_rate | auc_SUCCESS | auc_PING_PONG | auc_TOO_LATE | auc_TOO_EARLY | auc_WRONG_CELL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a3 | fixed | 2068 | 0.561 | 0.040 | 0.299 | 0.010 | 0.090 | 0.668 | 0.081 | 0.170 | 0.006 | 0.075 | 1.112 | 1.076 | 0.710 | 0.606 | 0.696 | 0.701 | 0.751 |
| a3 | random | 1799 | 0.514 | 0.029 | 0.365 | 0.011 | 0.082 | 0.630 | 0.067 | 0.230 | 0.006 | 0.067 | 1.060 | 1.066 | 0.739 | 0.673 | 0.746 | 0.786 | 0.763 |
| cho | fixed | 2077 | 0.625 | 0.043 | 0.222 | 0.012 | 0.098 | 0.586 | 0.041 | 0.294 | 0.010 | 0.070 | 0.674 | 1.044 | 0.864 | 0.748 | 0.969 | 0.824 | 0.798 |
| cho | random | 1867 | 0.601 | 0.028 | 0.274 | 0.008 | 0.089 | 0.518 | 0.027 | 0.388 | 0.008 | 0.059 | 0.724 | 1.016 | 0.850 | 0.760 | 0.928 | 0.798 | 0.796 |
| ltm | fixed | 2057 | 0.512 | 0.074 | 0.358 | 0.000 | 0.055 | 0.496 | 0.071 | 0.387 | 0.000 | 0.046 | 0.806 | 1.068 | 0.807 | 0.699 | 0.873 | 0.052 | 0.724 |
| ltm | random | 1885 | 0.473 | 0.068 | 0.411 | 0.000 | 0.049 | 0.460 | 0.068 | 0.432 | 0.001 | 0.040 | 0.756 | 1.050 | 0.822 | 0.800 | 0.884 | nan | 0.742 |

XGBoost vs GRU on identical decisions (A3, fixed policy, same seeds): correlation of probabilities and inference time per decision (whole state build incl. predictor, CPU, one process).

| seed | same_decisions | n | corr_SUCCESS | corr_PING_PONG | corr_TOO_LATE | corr_TOO_EARLY | corr_WRONG_CELL | xgb_ms | torch_ms |
|---|---|---|---|---|---|---|---|---|---|
| 100000 | True | 930 | 0.906 | 0.632 | 0.909 | 0.679 | 0.878 | 13.739 | 4.720 |
| 100001 | True | 871 | 0.902 | 0.673 | 0.920 | 0.837 | 0.843 | 13.944 | 4.796 |
| 100002 | True | 974 | 0.911 | 0.677 | 0.913 | 0.714 | 0.853 | 13.682 | 4.645 |

## Per-cell periodic mode (A3, one episode)

| policy | n_decisions | n_transitions | unresolved | orphan_events | outcome_cost_per_ue_min | reward_per_decision | wall_s |
|---|---|---|---|---|---|---|---|
| fixed | 1800 | 1800 | 9 | 0 | 30.480 | -0.934 | 130.403 |
| random | 1800 | 1800 | 6 | 0 | 32.980 | -0.998 | 63.155 |

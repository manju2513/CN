# Phase 3 milestone 2: baselines on A3

Evaluation seeds only (5 per scenario, 8 scenarios). Overall / per speed: mean of per-scenario means ± 95 % t-interval from the combined per-scenario standard errors (base paper: its training seeds pooled with episodes). Costs per UE-minute; total cost = Phase 2 outcome costs of all attempts and RLFs without attempt.

## Overall

| controller_group | total_cost_per_ue_min | too_late_per_ue_min | too_early_per_ue_min | ping_pong_per_ue_min | wrong_cell_per_ue_min | rlf_per_ue_min | hof_per_ue_min |
|---|---|---|---|---|---|---|---|
| default | 25.733 ± 0.612 | 4.053 ± 0.103 | 0.128 ± 0.019 | 0.440 ± 0.041 | 1.005 ± 0.068 | 4.199 ± 0.106 | 1.051 ± 0.067 |
| oracle_static | 22.805 ± 0.675 | 3.269 ± 0.108 | 0.098 ± 0.014 | 1.047 ± 0.090 | 0.987 ± 0.068 | 3.397 ± 0.104 | 1.014 ± 0.062 |
| bayes_opt | 22.776 ± 0.622 | 3.336 ± 0.103 | 0.083 ± 0.012 | 0.954 ± 0.077 | 0.953 ± 0.072 | 3.470 ± 0.101 | 0.962 ± 0.062 |
| mro | 24.995 ± 0.653 | 3.534 ± 0.085 | 0.166 ± 0.018 | 0.970 ± 0.063 | 1.171 ± 0.078 | 3.673 ± 0.093 | 1.259 ± 0.075 |
| predictor_rule | 24.620 ± 0.603 | 3.524 ± 0.097 | 0.127 ± 0.014 | 1.055 ± 0.085 | 1.080 ± 0.062 | 3.663 ± 0.102 | 1.134 ± 0.057 |
| base_paper | 27.151 ± 0.373 | 4.206 ± 0.072 | 0.070 ± 0.006 | 0.202 ± 0.014 | 0.564 ± 0.021 | 4.950 ± 0.078 | 0.579 ± 0.021 |

| controller_group | ho_per_ue_s | mean_tos_s | mean_throughput_Mbps | total_interruption_ms_per_ue_s | signalling_per_ue_s | policy_ms_per_decision |
|---|---|---|---|---|---|---|
| default | 0.138 ± 0.003 | 5.254 ± 0.261 | 27.485 ± 0.423 | 35.607 ± 0.734 | 0.752 ± 0.018 | 0.011 ± 0.000 |
| oracle_static | 0.185 ± 0.005 | 4.424 ± 0.119 | 28.359 ± 0.434 | 34.191 ± 0.829 | 0.853 ± 0.023 | 0.003 ± 0.000 |
| bayes_opt | 0.179 ± 0.004 | 4.636 ± 0.170 | 28.275 ± 0.434 | 33.886 ± 0.789 | 0.833 ± 0.022 | 0.003 ± 0.000 |
| mro | 0.172 ± 0.004 | 4.963 ± 0.260 | 28.011 ± 0.432 | 36.279 ± 0.825 | 0.863 ± 0.021 | 0.007 ± 0.000 |
| predictor_rule | 0.175 ± 0.004 | 4.945 ± 0.259 | 28.070 ± 0.426 | 35.644 ± 0.752 | 0.878 ± 0.023 | 4.821 ± 0.022 |
| base_paper | 0.108 ± 0.002 | 5.837 ± 0.099 | 26.874 ± 0.167 | 34.700 ± 0.327 | 0.574 ± 0.009 | 4.951 ± 0.024 |

## Total cost per speed

speed_kmh         3.0    30.0   60.0   120.0
controller_group                            
base_paper         0.66  15.47  32.17  60.30
bayes_opt          0.06  10.77  27.93  52.33
default            0.13  14.32  31.04  57.44
mro                0.13  13.56  30.40  55.89
oracle_static      0.11  10.77  27.98  52.36
predictor_rule     0.13  13.65  30.10  54.61

## Total cost per scenario

scenario          v120_isd100  v120_isd150  v30_isd100  v30_isd150  v3_isd100  v3_isd150  v60_isd100  v60_isd150
controller_group                                                                                                
base_paper              66.86        53.74       14.47       16.47       0.62       0.70       32.29       32.05
bayes_opt               54.87        49.80        8.25       13.29       0.04       0.09       26.46       29.41
default                 61.39        53.49       12.33       16.31       0.11       0.15       29.90       32.19
mro                     56.57        55.22       11.47       15.65       0.11       0.15       28.49       32.30
oracle_static           55.04        49.67        8.25       13.29       0.09       0.14       26.46       29.49
predictor_rule          55.34        53.87       12.00       15.29       0.11       0.15       28.76       31.43

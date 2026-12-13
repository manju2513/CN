# Phase 3 M4: full evaluation (every controller on the same evaluation seeds)

## A3 (bandits left out: evaluated on 2 seeds only)

Mean of per-scenario means ± CI (combined per-scenario standard errors).

controller_group   n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default  40            8                 25.733                     0.612           4.199              0.106                 0.440                    0.041        0.138           0.003
   oracle_static  40            8                 22.805                     0.675           3.397              0.104                 1.047                    0.090        0.185           0.005
       bayes_opt  40            8                 22.776                     0.622           3.470              0.101                 0.954                    0.077        0.179           0.004
             mro  40            8                 24.995                     0.653           3.673              0.093                 0.970                    0.063        0.172           0.004
  predictor_rule  40            8                 24.620                     0.603           3.663              0.102                 1.055                    0.085        0.175           0.004
      base_paper 200            8                 27.151                     0.373           4.950              0.078                 0.202                    0.014        0.108           0.002
        dqn_pred 200            8                 23.369                     0.266           3.783              0.059                 0.698                    0.042        0.159           0.003
      dqn_nopred 200            8                 24.087                     0.345           4.027              0.092                 0.620                    0.061        0.148           0.004
  base_paper_fix 200            8                 25.673                     0.333           4.586              0.071                 0.473                    0.031        0.133           0.002

Total cost per speed:

speed_kmh         3.0    30.0   60.0   120.0
controller_group                            
base_paper         0.66  15.47  32.17  60.30
base_paper_fix     0.93  12.53  30.71  58.53
bayes_opt          0.06  10.77  27.93  52.33
default            0.13  14.32  31.04  57.44
dqn_nopred         0.31  11.71  28.75  55.58
dqn_pred           0.34  11.71  28.57  52.86
mro                0.13  13.56  30.40  55.89
oracle_static      0.11  10.77  27.98  52.36
predictor_rule     0.13  13.65  30.10  54.61

Paired on common episodes (dqn_pred minus other; negative = dqn_pred better):

            vs  n_episodes  dqn_pred_minus_other    ci  other_mean  dqn_pred_mean
    base_paper          40                -3.782 1.100      27.151         23.369
       default          40                -2.364 0.614      25.733         23.369
base_paper_fix          40                -2.304 0.772      25.673         23.369
           mro          40                -1.626 0.550      24.995         23.369
predictor_rule          40                -1.252 0.509      24.620         23.369
    dqn_nopred          40                -0.718 0.462      24.087         23.369
 oracle_static          40                 0.564 0.234      22.805         23.369
     bayes_opt          40                 0.593 0.227      22.776         23.369

## LTM (bandits left out: evaluated on 2 seeds only)

Mean of per-scenario means ± CI (combined per-scenario standard errors).

controller_group   n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default  40            8                 27.442                     0.698           4.788              0.123                 0.771                    0.057        0.134           0.003
   oracle_static  40            8                 22.429                     0.552           3.877              0.106                 0.738                    0.062        0.152           0.003
       bayes_opt  40            8                 22.375                     0.562           3.891              0.104                 0.707                    0.062        0.151           0.004
             mro  40            8                 28.024                     0.636           4.714              0.112                 1.071                    0.084        0.142           0.004
  predictor_rule  40            8                 28.950                     0.594           4.661              0.107                 1.443                    0.093        0.151           0.004
        dqn_pred 200            8                 22.870                     0.257           3.975              0.047                 0.717                    0.034        0.149           0.002
      dqn_nopred 200            8                 23.020                     0.261           4.060              0.048                 0.649                    0.030        0.144           0.002

Total cost per speed:

speed_kmh         3.0    30.0   60.0   120.0
controller_group                            
bayes_opt          0.12  10.05  26.21  53.12
default            0.14  15.06  32.33  62.24
dqn_nopred         0.35  10.85  26.74  54.14
dqn_pred           0.30  10.79  26.63  53.76
mro                0.14  15.43  33.34  63.18
oracle_static      0.12  10.05  26.42  53.12
predictor_rule     0.20  17.17  34.75  63.67

Paired on common episodes (dqn_pred minus other; negative = dqn_pred better):

            vs  n_episodes  dqn_pred_minus_other    ci  other_mean  dqn_pred_mean
predictor_rule          40                -6.080 1.261      28.950          22.87
           mro          40                -5.154 1.163      28.024          22.87
       default          40                -4.572 1.052      27.442          22.87
    dqn_nopred          40                -0.150 0.111      23.020          22.87
 oracle_static          40                 0.441 0.186      22.429          22.87
     bayes_opt          40                 0.495 0.174      22.375          22.87

## CHO (bandits left out: evaluated on 2 seeds only)

Mean of per-scenario means ± CI (combined per-scenario standard errors).

controller_group   n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default  40            8                 20.330                     0.656           2.999              0.105                 0.441                    0.042        0.158           0.003
   oracle_static  40            8                 15.057                     0.506           2.497              0.096                 0.089                    0.012        0.140           0.002
       bayes_opt  40            8                 12.712                     0.521           1.897              0.092                 0.125                    0.022        0.155           0.002
             mro  40            8                 21.318                     0.680           3.023              0.112                 0.558                    0.044        0.162           0.003
  predictor_rule  40            8                 21.553                     0.669           3.044              0.113                 0.663                    0.057        0.166           0.003
           huang  40            8                 20.345                     0.651           2.999              0.105                 0.441                    0.042        0.158           0.003
        dqn_pred 200            8                 14.600                     0.227           2.283              0.039                 0.161                    0.015        0.147           0.002
      dqn_nopred 200            8                 14.510                     0.278           2.218              0.045                 0.179                    0.013        0.150           0.001

Total cost per speed:

speed_kmh         3.0    30.0   60.0   120.0
controller_group                            
bayes_opt          0.10   4.01  14.63  32.11
default            0.13   8.92  24.86  47.42
dqn_nopred         0.26   5.91  16.56  35.31
dqn_pred           0.36   5.65  16.74  35.65
huang              0.13   8.95  24.86  47.44
mro                0.13   9.14  26.16  49.85
oracle_static      0.09   5.57  18.03  36.54
predictor_rule     0.10  10.64  26.65  48.82

Paired on common episodes (dqn_pred minus other; negative = dqn_pred better):

            vs  n_episodes  dqn_pred_minus_other    ci  other_mean  dqn_pred_mean
predictor_rule          40                -6.953 1.684      21.553           14.6
           mro          40                -6.718 1.842      21.318           14.6
         huang          40                -5.745 1.532      20.345           14.6
       default          40                -5.730 1.532      20.330           14.6
 oracle_static          40                -0.457 0.322      15.057           14.6
    dqn_nopred          40                 0.090 0.126      14.510           14.6
     bayes_opt          40                 1.888 0.430      12.712           14.6

# Phase 4 M1: two-stage reference (frozen MLP predictor) on the Phase 3 evaluation seeds

Version: sim_v2 corrected (handover.command_delivery = bler_curve = sim_v2/config/corrected.yaml); predictor data phase2_v2 (config/phase2_v2.yaml; datasets in sim_v2/results_v2).

`two_stage_mlp` = this reference (Phase 3 dqn_pred agent, MLP predictor); `dqn_pred` = Phase 3 two-stage with the XGBoost predictor; both 5 training seeds, averaged per episode for paired tests.

## LTM

controller_group   n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default  40            8                 27.442                     0.698           4.788              0.123                 0.771                    0.057        0.134           0.003
   oracle_static  40            8                 22.429                     0.552           3.877              0.106                 0.738                    0.062        0.152           0.003
       bayes_opt  40            8                 22.375                     0.562           3.891              0.104                 0.707                    0.062        0.151           0.004
             mro  40            8                 28.024                     0.636           4.714              0.112                 1.071                    0.084        0.142           0.004
        dqn_pred 200            8                 22.870                     0.257           3.975              0.047                 0.717                    0.034        0.149           0.002
      dqn_nopred 200            8                 23.020                     0.261           4.060              0.048                 0.649                    0.030        0.144           0.002
   two_stage_mlp 200            8                 23.127                     0.286           3.969              0.049                 0.809                    0.066        0.151           0.002

Paired (two_stage_mlp minus other; negative = reference better; dz = mean / sd of the differences):

           vs  n_episodes  two_stage_mlp_minus_other     ci  effect_size_dz  wilcoxon_p
    bayes_opt          40                     0.7518 0.2667          0.9014      0.0000
      default          40                    -4.3155 0.9748         -1.4159      0.0000
   dqn_nopred          40                     0.1064 0.1383          0.2462      0.1701
     dqn_pred          40                     0.2567 0.1758          0.4668      0.0086
          mro          40                    -4.8970 1.0800         -1.4502      0.0000
oracle_static          40                     0.6977 0.2770          0.8055      0.0000

## CHO

controller_group   n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default  40            8                 20.330                     0.656           2.999              0.105                 0.441                    0.042        0.158           0.003
   oracle_static  40            8                 15.057                     0.506           2.497              0.096                 0.089                    0.012        0.140           0.002
       bayes_opt  40            8                 12.712                     0.521           1.897              0.092                 0.125                    0.022        0.155           0.002
             mro  40            8                 21.318                     0.680           3.023              0.112                 0.558                    0.044        0.162           0.003
           huang  40            8                 20.345                     0.651           2.999              0.105                 0.441                    0.042        0.158           0.003
        dqn_pred 200            8                 14.600                     0.227           2.283              0.039                 0.161                    0.015        0.147           0.002
      dqn_nopred 200            8                 14.510                     0.278           2.218              0.045                 0.179                    0.013        0.150           0.001
   two_stage_mlp 200            8                 14.698                     0.282           2.338              0.050                 0.118                    0.009        0.143           0.001

Paired (two_stage_mlp minus other; negative = reference better; dz = mean / sd of the differences):

           vs  n_episodes  two_stage_mlp_minus_other     ci  effect_size_dz  wilcoxon_p
    bayes_opt          40                     1.9854 0.5294          1.1994      0.0000
      default          40                    -5.6327 1.4590         -1.2347      0.0000
   dqn_nopred          40                     0.1875 0.2049          0.2927      0.2704
     dqn_pred          40                     0.0976 0.1499          0.2082      0.6477
        huang          40                    -5.6473 1.4593         -1.2377      0.0000
          mro          40                    -6.6200 1.7642         -1.2001      0.0000
oracle_static          40                    -0.3590 0.3278         -0.3503      0.1969

## A3

controller_group   n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default  40            8                 25.733                     0.612           4.199              0.106                 0.440                    0.041        0.138           0.003
   oracle_static  40            8                 22.805                     0.675           3.397              0.104                 1.047                    0.090        0.185           0.005
       bayes_opt  40            8                 22.776                     0.622           3.470              0.101                 0.954                    0.077        0.179           0.004
             mro  40            8                 24.995                     0.653           3.673              0.093                 0.970                    0.063        0.172           0.004
        dqn_pred 200            8                 23.369                     0.266           3.783              0.059                 0.698                    0.042        0.159           0.003
      dqn_nopred 200            8                 24.087                     0.345           4.027              0.092                 0.620                    0.061        0.148           0.004
  base_paper_fix 200            8                 25.673                     0.333           4.586              0.071                 0.473                    0.031        0.133           0.002
   two_stage_mlp 200            8                 23.346                     0.285           3.806              0.072                 0.677                    0.049        0.158           0.003

Paired (two_stage_mlp minus other; negative = reference better; dz = mean / sd of the differences):

            vs  n_episodes  two_stage_mlp_minus_other     ci  effect_size_dz  wilcoxon_p
base_paper_fix          40                    -2.3264 0.7135         -1.0427      0.0000
     bayes_opt          40                     0.5708 0.2558          0.7136      0.0000
       default          40                    -2.3867 0.6041         -1.2635      0.0000
    dqn_nopred          40                    -0.7409 0.4218         -0.5618      0.0000
      dqn_pred          40                    -0.0225 0.1574         -0.0458      0.1447
           mro          40                    -1.6487 0.4931         -1.0693      0.0000
 oracle_static          40                     0.5416 0.2257          0.7675      0.0000

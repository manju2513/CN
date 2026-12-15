# Phase 4 M3: DW, E2E, ALT and the shield vs the two-stage reference

Version: sim_v2 corrected (handover.command_delivery = bler_curve = sim_v2/config/corrected.yaml); predictor data phase2_v2 (config/phase2_v2.yaml; datasets in sim_v2/results_v2).

Same stage-A checkpoint (round 15), same last rounds and budget, same evaluation episodes (5 per scenario, Phase 3 evaluation seeds) for every method. `+shield` = the same agent run with the shield at evaluation (thresholds from its own predictor, false-block rate 0.1 on the validation rows). Paired differences: method minus reference (two_stage_mlp, unshielded), averaged over the method's training seeds per episode.

## LTM: per UE-minute (mean over scenarios ± 95 % CI)

                       method   n  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  too_late_per_ue_min  too_late_per_ue_min_ci  too_early_per_ue_min  too_early_per_ue_min_ci  wrong_cell_per_ue_min  wrong_cell_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  hof_per_ue_min  hof_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci  mean_throughput_Mbps  mean_throughput_Mbps_ci  total_interruption_ms_per_ue_s  total_interruption_ms_per_ue_s_ci  signalling_per_ue_s  signalling_per_ue_s_ci  reserved_cells_avg  reserved_cells_avg_ci  shield_intervention_rate  shield_intervention_rate_ci
                      default  40                 27.442                     0.698           4.788              0.123                4.712                   0.123                 0.003                    0.003                  0.560                     0.033                 0.771                    0.057           0.580              0.035        0.134           0.003                27.595                    0.407                          28.316                              0.646                5.848                   0.117               0.419                  0.009                       NaN                          NaN
                oracle_static  40                 22.429                     0.552           3.877              0.106                3.815                   0.106                 0.000                    0.000                  0.451                     0.037                 0.738                    0.062           0.467              0.039        0.152           0.003                28.273                    0.417                          23.318                              0.549                5.454                   0.128               0.389                  0.009                       NaN                          NaN
                    bayes_opt  40                 22.375                     0.562           3.891              0.104                3.829                   0.105                 0.000                    0.000                  0.435                     0.033                 0.707                    0.062           0.452              0.036        0.151           0.004                28.261                    0.418                          23.305                              0.564                5.488                   0.129               0.392                  0.009                       NaN                          NaN
                          mro  40                 28.024                     0.636           4.714              0.112                4.639                   0.113                 0.008                    0.005                  0.642                     0.051                 1.071                    0.084           0.669              0.052        0.142           0.004                27.645                    0.411                          28.481                              0.631                5.800                   0.119               0.415                  0.009                       NaN                          NaN
                     dqn_pred 200                 22.870                     0.257           3.975              0.047                3.902                   0.047                 0.001                    0.001                  0.460                     0.019                 0.717                    0.034           0.479              0.020        0.149           0.002                28.166                    0.165                          23.878                              0.243                5.577                   0.051               0.396                  0.004                       NaN                          NaN
                   dqn_nopred 200                 23.020                     0.261           4.060              0.048                3.986                   0.048                 0.000                    0.000                  0.429                     0.015                 0.649                    0.030           0.445              0.016        0.144           0.002                28.100                    0.167                          24.071                              0.248                5.638                   0.053               0.401                  0.004                       NaN                          NaN
                two_stage_mlp 200                 23.127                     0.286           3.969              0.049                3.897                   0.049                 0.001                    0.001                  0.484                     0.024                 0.809                    0.066           0.504              0.025        0.151           0.002                28.177                    0.165                          24.000                              0.251                5.545                   0.053               0.395                  0.004                       NaN                          NaN
                          alt 200                 22.896                     0.254           3.980              0.045                3.907                   0.045                 0.000                    0.000                  0.456                     0.016                 0.732                    0.037           0.472              0.016        0.150           0.002                28.170                    0.165                          23.876                              0.238                5.538                   0.050               0.394                  0.003                       NaN                          NaN
                           dw 200                 22.866                     0.249           4.035              0.045                3.962                   0.045                 0.001                    0.000                  0.432                     0.013                 0.623                    0.027           0.450              0.014        0.145           0.001                28.109                    0.166                          23.987                              0.235                5.609                   0.052               0.399                  0.004                       NaN                          NaN
                   e2e_lam0.1 200                 23.023                     0.263           4.042              0.051                3.968                   0.051                 0.000                    0.000                  0.443                     0.021                 0.665                    0.041           0.460              0.022        0.146           0.002                28.115                    0.168                          24.081                              0.250                5.603                   0.052               0.398                  0.004                       NaN                          NaN
       two_stage_shield_train 200                 23.124                     0.273           3.999              0.048                3.927                   0.048                 0.001                    0.001                  0.459                     0.019                 0.782                    0.052           0.479              0.019        0.150           0.002                28.170                    0.167                          24.009                              0.250                5.547                   0.052               0.395                  0.004                       NaN                          NaN
         two_stage_mlp+shield 200                 23.018                     0.263           3.962              0.047                3.890                   0.047                 0.001                    0.001                  0.486                     0.020                 0.767                    0.046           0.507              0.021        0.150           0.002                28.177                    0.167                          23.973                              0.242                5.552                   0.054               0.394                  0.004                     0.052                        0.006
                   alt+shield 200                 22.971                     0.256           3.971              0.044                3.899                   0.044                 0.000                    0.000                  0.484                     0.016                 0.727                    0.035           0.504              0.017        0.150           0.002                28.170                    0.167                          23.998                              0.240                5.539                   0.050               0.393                  0.004                     0.057                        0.004
                    dw+shield 200                 22.912                     0.254           4.029              0.046                3.956                   0.046                 0.000                    0.001                  0.449                     0.015                 0.631                    0.026           0.466              0.015        0.145           0.001                28.105                    0.165                          24.045                              0.241                5.607                   0.051               0.399                  0.004                     0.051                        0.004
            e2e_lam0.1+shield 200                 22.933                     0.250           4.022              0.047                3.949                   0.048                 0.001                    0.001                  0.446                     0.017                 0.662                    0.037           0.464              0.018        0.146           0.002                28.112                    0.167                          24.010                              0.240                5.598                   0.054               0.398                  0.004                     0.041                        0.003
two_stage_shield_train+shield 200                 22.980                     0.257           3.972              0.046                3.901                   0.047                 0.001                    0.001                  0.475                     0.016                 0.747                    0.035           0.493              0.016        0.150           0.002                28.159                    0.166                          23.951                              0.241                5.558                   0.051               0.395                  0.004                     0.065                        0.005

Paired against the reference (episode level):

                       method train_seeds  n_episodes  method_minus_reference     ci  effect_size_dz  wilcoxon_p
                          alt   0,1,2,3,4          40                 -0.2310 0.1552         -0.4761      0.0026
                   alt+shield   0,1,2,3,4          40                 -0.1558 0.1438         -0.3466      0.0956
                           dw   0,1,2,3,4          40                 -0.2612 0.1893         -0.4412      0.0141
                    dw+shield   0,1,2,3,4          40                 -0.2148 0.2095         -0.3280      0.0498
                   e2e_lam0.1   0,1,2,3,4          40                 -0.1043 0.1446         -0.2307      0.2853
            e2e_lam0.1+shield   0,1,2,3,4          40                 -0.1938 0.1779         -0.3483      0.0489
         two_stage_mlp+shield   0,1,2,3,4          40                 -0.1085 0.0961         -0.3610      0.0475
       two_stage_shield_train   0,1,2,3,4          40                 -0.0027 0.1126         -0.0078      0.4469
two_stage_shield_train+shield   0,1,2,3,4          40                 -0.1471 0.1371         -0.3432      0.0635

Seed level (training seed = unit; per-seed mean over all evaluation episodes; method minus reference):

                       method  n_seeds                    seed_diffs  mean_diff    t_p  wilcoxon_p
                          alt        5 -0.88 +0.12 -0.47 -0.12 +0.19    -0.2310 0.3115      0.5000
                   alt+shield        5 -0.78 +0.30 -0.70 +0.05 +0.36    -0.1558 0.5586      0.8125
                           dw        5 -0.81 +0.24 -1.09 +0.18 +0.17    -0.2612 0.4106      0.8125
                    dw+shield        5 -0.59 +0.20 -0.82 +0.05 +0.09    -0.2148 0.3518      0.8125
                   e2e_lam0.1        5 -0.12 +0.39 -1.03 -0.09 +0.32    -0.1043 0.7023      1.0000
            e2e_lam0.1+shield        5 -0.32 +0.48 -1.08 -0.07 +0.02    -0.1938 0.4899      0.6250
         two_stage_mlp+shield        5 -0.37 +0.03 -0.34 +0.09 +0.05    -0.1085 0.3414      0.8125
       two_stage_shield_train        5 -0.68 +0.21 -0.88 +0.99 +0.36    -0.0027 0.9941      1.0000
two_stage_shield_train+shield        5 -0.46 +0.15 -0.91 +0.64 -0.15    -0.1471 0.6064      0.6250

Shield effect (same agent with minus without the shield):

                method  shield_minus_none     ci  effect_size_dz  wilcoxon_p  intervention_rate
                   alt             0.0752 0.0919          0.2617      0.0440             0.0570
                    dw             0.0463 0.0879          0.1686      0.3172             0.0512
            e2e_lam0.1            -0.0895 0.1474         -0.1941      0.6381             0.0405
two_stage_shield_train            -0.1444 0.0979         -0.4716      0.0015             0.0651
         two_stage_mlp            -0.1085 0.0961         -0.3610      0.0475             0.0521

By speed (method minus reference):

                       method  speed_kmh    diff     ci  wilcoxon_p
                          alt        3.0 -0.0090 0.0278      0.6328
                          alt       30.0 -0.1374 0.2192      0.1602
                          alt       60.0 -0.0468 0.2182      0.3750
                          alt      120.0 -0.7309 0.4809      0.0137
                   alt+shield        3.0 -0.0105 0.0289      0.5410
                   alt+shield       30.0 -0.0445 0.1129      0.6953
                   alt+shield       60.0  0.0905 0.2560      0.6719
                   alt+shield      120.0 -0.6587 0.4143      0.0137
                           dw        3.0  0.0027 0.0604      0.7695
                           dw       30.0 -0.0714 0.1916      0.5566
                           dw       60.0 -0.1889 0.2974      0.1934
                           dw      120.0 -0.7871 0.6543      0.0195
                    dw+shield        3.0 -0.0055 0.0508      0.6250
                    dw+shield       30.0 -0.0589 0.1980      0.5566
                    dw+shield       60.0 -0.0172 0.3200      0.7695
                    dw+shield      120.0 -0.7778 0.7525      0.0840
                   e2e_lam0.1        3.0  0.0273 0.0245      0.0293
                   e2e_lam0.1       30.0 -0.1705 0.2198      0.1309
                   e2e_lam0.1       60.0 -0.1717 0.2356      0.1934
                   e2e_lam0.1      120.0 -0.1022 0.5777      1.0000
            e2e_lam0.1+shield        3.0  0.0289 0.0264      0.0293
            e2e_lam0.1+shield       30.0 -0.1795 0.1917      0.0840
            e2e_lam0.1+shield       60.0 -0.1237 0.3584      0.4316
            e2e_lam0.1+shield      120.0 -0.5007 0.6600      0.1602
         two_stage_mlp+shield        3.0  0.0000 0.0053      1.0000
         two_stage_mlp+shield       30.0  0.0741 0.1349      0.2754
         two_stage_mlp+shield       60.0 -0.1620 0.1610      0.0488
         two_stage_mlp+shield      120.0 -0.3461 0.3110      0.0273
       two_stage_shield_train        3.0  0.0632 0.0508      0.0156
       two_stage_shield_train       30.0  0.0457 0.1544      0.4922
       two_stage_shield_train       60.0 -0.0484 0.2555      0.6250
       two_stage_shield_train      120.0 -0.0714 0.4187      0.9219
two_stage_shield_train+shield        3.0  0.0414 0.0332      0.0195
two_stage_shield_train+shield       30.0 -0.0827 0.2182      0.4316
two_stage_shield_train+shield       60.0 -0.0925 0.2348      0.1602
two_stage_shield_train+shield      120.0 -0.4546 0.4751      0.0645

Training (cost of the training episodes, mean over rounds and seeds; same training episodes; the reference curves have no RLF column):

                                               train_cost  train_rlf_per_ue_min  train_shield_intervention_rate
method                 phase                                                                                   
two_stage_mlp          rounds 1-8 (exploring)      26.265                   NaN                             NaN
                       rounds 9+                   21.476                   NaN                             NaN
two_stage_shield_train rounds 1-8 (exploring)      23.425                 4.058                           0.096
                       rounds 9+                   23.971                 4.171                           0.061

Predictor on the LTM test rows (mean over seeds; ece = raw output, ece_temp after refitting temperature, *_as_used = the calibrated probabilities the controller saw):

                        macro_f1  macro_pr_auc  pr_auc_SUCCESS  pr_auc_PING_PONG  pr_auc_TOO_LATE  pr_auc_TOO_EARLY  pr_auc_WRONG_CELL     ece  ece_temp  ece_as_used  nll_as_used  mean_p_SUCCESS  mean_p_PING_PONG  mean_p_TOO_LATE  mean_p_TOO_EARLY  mean_p_WRONG_CELL
method                                                                                                                                                                                                                                                                    
alt                       0.2832        0.3537          0.7522            0.2281           0.6903            0.0014             0.0966  0.0669    0.0174       0.0118       0.8857          0.5364            0.0922           0.3212            0.0004             0.0498
dw                        0.2839        0.3549          0.7534            0.2277           0.6929            0.0007             0.0998  0.0840    0.0213       0.0147       0.8822          0.5393            0.0893           0.3217            0.0004             0.0493
e2e_lam0.1                0.2773        0.3610          0.7599            0.2423           0.6957            0.0012             0.1059  0.0120    0.0116       0.0167       0.8775          0.5322            0.0911           0.3233            0.0003             0.0531
m1_predictor              0.2731        0.3594          0.7577            0.2396           0.6929            0.0007             0.1062  0.0101    0.0117       0.0108       0.8795          0.5398            0.0929           0.3186            0.0004             0.0483
two_stage_shield_train    0.2731        0.3594          0.7577            0.2396           0.6929            0.0007             0.1062  0.0101    0.0117       0.0108       0.8795          0.5398            0.0929           0.3186            0.0004             0.0483

Shield thresholds (mean over seeds; val_fire_*_pos = share of the targeted validation rows on which the rule fires):

                        theta_late  theta_early  val_fire_late_pos  val_fire_early_pos
method                                                                                
alt                         0.6071       0.1564             0.4675              0.3391
dw                          0.6124       0.1510             0.4757              0.3383
e2e_lam0.1                  0.6192       0.1508             0.4790              0.3606
two_stage_mlp               0.5949       0.1504             0.4775              0.3764
two_stage_shield_train      0.5949       0.1504             0.4775              0.3764

## CHO: per UE-minute (mean over scenarios ± 95 % CI)

              method   n  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  too_late_per_ue_min  too_late_per_ue_min_ci  too_early_per_ue_min  too_early_per_ue_min_ci  wrong_cell_per_ue_min  wrong_cell_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  hof_per_ue_min  hof_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci  mean_throughput_Mbps  mean_throughput_Mbps_ci  total_interruption_ms_per_ue_s  total_interruption_ms_per_ue_s_ci  signalling_per_ue_s  signalling_per_ue_s_ci  reserved_cells_avg  reserved_cells_avg_ci  shield_intervention_rate  shield_intervention_rate_ci
             default  40                 20.330                     0.656           2.999              0.105                2.910                   0.104                 0.144                    0.016                  1.077                     0.072                 0.441                    0.042           1.175              0.078        0.158           0.003                28.226                    0.428                          29.826                              0.744                1.422                   0.034               0.273                  0.006                       NaN                          NaN
       oracle_static  40                 15.057                     0.506           2.497              0.096                2.427                   0.097                 0.028                    0.006                  0.655                     0.035                 0.089                    0.012           0.658              0.038        0.140           0.002                28.191                    0.427                          23.361                              0.522                1.617                   0.040               0.401                  0.009                       NaN                          NaN
           bayes_opt  40                 12.712                     0.521           1.897              0.092                1.829                   0.093                 0.026                    0.008                  0.795                     0.059                 0.125                    0.022           0.794              0.060        0.155           0.002                28.602                    0.429                          21.949                              0.551                1.893                   0.049               0.445                  0.011                       NaN                          NaN
                 mro  40                 21.318                     0.680           3.023              0.112                2.936                   0.108                 0.175                    0.016                  1.202                     0.070                 0.558                    0.044           1.333              0.070        0.162           0.003                28.213                    0.427                          31.061                              0.767                1.430                   0.036               0.268                  0.006                       NaN                          NaN
               huang  40                 20.345                     0.651           2.999              0.105                2.910                   0.104                 0.144                    0.016                  1.081                     0.072                 0.441                    0.042           1.180              0.077        0.158           0.003                28.225                    0.427                          29.846                              0.738                1.422                   0.034               0.273                  0.006                       NaN                          NaN
            dqn_pred 200                 14.600                     0.227           2.283              0.039                2.179                   0.039                 0.032                    0.003                  0.776                     0.023                 0.161                    0.015           0.777              0.024        0.147           0.002                28.295                    0.172                          23.360                              0.250                1.713                   0.018               0.401                  0.006                       NaN                          NaN
          dqn_nopred 200                 14.510                     0.278           2.218              0.045                2.116                   0.043                 0.035                    0.004                  0.820                     0.024                 0.179                    0.013           0.825              0.026        0.150           0.001                28.361                    0.172                          23.477                              0.291                1.714                   0.019               0.388                  0.006                       NaN                          NaN
       two_stage_mlp 200                 14.698                     0.282           2.338              0.050                2.239                   0.049                 0.029                    0.003                  0.757                     0.022                 0.118                    0.009           0.755              0.023        0.143           0.001                28.212                    0.171                          23.302                              0.286                1.684                   0.023               0.397                  0.007                       NaN                          NaN
                 alt 200                 14.630                     0.254           2.327              0.049                2.235                   0.048                 0.029                    0.003                  0.749                     0.020                 0.114                    0.009           0.751              0.021        0.143           0.002                28.186                    0.173                          23.214                              0.243                1.718                   0.019               0.425                  0.007                       NaN                          NaN
                  dw 200                 14.135                     0.230           2.247              0.040                2.155                   0.039                 0.030                    0.003                  0.737                     0.019                 0.098                    0.009           0.737              0.020        0.144           0.001                28.237                    0.173                          22.773                              0.241                1.761                   0.019               0.434                  0.007                       NaN                          NaN
          e2e_lam0.1 200                 14.435                     0.254           2.257              0.043                2.162                   0.042                 0.030                    0.004                  0.775                     0.021                 0.146                    0.013           0.775              0.022        0.147           0.002                28.305                    0.173                          23.225                              0.266                1.742                   0.019               0.414                  0.006                       NaN                          NaN
two_stage_mlp+shield 200                 14.722                     0.264           2.262              0.043                2.164                   0.042                 0.038                    0.005                  0.837                     0.023                 0.139                    0.011           0.844              0.025        0.146           0.001                28.253                    0.172                          23.573                              0.287                1.701                   0.021               0.394                  0.007                     0.070                        0.003
          alt+shield 200                 14.549                     0.245           2.261              0.045                2.170                   0.045                 0.032                    0.003                  0.805                     0.020                 0.121                    0.010           0.810              0.021        0.144           0.001                28.225                    0.172                          23.296                              0.246                1.740                   0.018               0.427                  0.007                     0.061                        0.004
           dw+shield 200                 14.130                     0.231           2.186              0.040                2.096                   0.039                 0.036                    0.004                  0.800                     0.022                 0.107                    0.009           0.807              0.024        0.145           0.001                28.274                    0.173                          22.952                              0.245                1.776                   0.019               0.433                  0.007                     0.072                        0.002
   e2e_lam0.1+shield 200                 14.615                     0.234           2.197              0.040                2.103                   0.039                 0.043                    0.005                  0.877                     0.027                 0.161                    0.014           0.887              0.029        0.149           0.002                28.346                    0.173                          23.680                              0.264                1.748                   0.019               0.409                  0.006                     0.073                        0.004

Paired against the reference (episode level):

              method train_seeds  n_episodes  method_minus_reference     ci  effect_size_dz  wilcoxon_p
                 alt   0,1,2,3,4          40                 -0.0679 0.0919         -0.2363      0.4762
          alt+shield   0,1,2,3,4          40                 -0.1489 0.1156         -0.4118      0.0167
                  dw   0,1,2,3,4          40                 -0.5630 0.1942         -0.9270      0.0000
           dw+shield   0,1,2,3,4          40                 -0.5679 0.2100         -0.8650      0.0000
          e2e_lam0.1   0,1,2,3,4          40                 -0.2623 0.1337         -0.6276      0.0004
   e2e_lam0.1+shield   0,1,2,3,4          40                 -0.0822 0.1269         -0.2073      0.3644
two_stage_mlp+shield   0,1,2,3,4          40                  0.0240 0.0966          0.0795      0.7005

Seed level (training seed = unit; per-seed mean over all evaluation episodes; method minus reference):

              method  n_seeds                    seed_diffs  mean_diff    t_p  wilcoxon_p
                 alt        5 +0.06 +0.82 +0.01 -1.20 -0.02    -0.0679 0.8445      1.0000
          alt+shield        5 +0.08 +0.63 -0.10 -1.49 +0.14    -0.1489 0.6986      1.0000
                  dw        5 -0.22 +0.04 -0.76 -2.38 +0.51    -0.5630 0.3220      0.4375
           dw+shield        5 -0.23 +0.07 -0.68 -2.46 +0.47    -0.5679 0.3269      0.4375
          e2e_lam0.1        5 -0.03 +0.32 +0.60 -2.35 +0.15    -0.2623 0.6485      0.8125
   e2e_lam0.1+shield        5 +0.20 +0.28 +0.52 -1.94 +0.52    -0.0822 0.8691      0.6250
two_stage_mlp+shield        5 +0.08 +0.07 +0.01 -0.26 +0.22     0.0240 0.7790      0.6250

Shield effect (same agent with minus without the shield):

       method  shield_minus_none     ci  effect_size_dz  wilcoxon_p  intervention_rate
          alt            -0.0810 0.0835         -0.3102      0.0840             0.0607
           dw            -0.0049 0.0689         -0.0226      0.8722             0.0719
   e2e_lam0.1             0.1801 0.1284          0.4484      0.0046             0.0727
two_stage_mlp             0.0240 0.0966          0.0795      0.7005             0.0701

By speed (method minus reference):

              method  speed_kmh    diff     ci  wilcoxon_p
                 alt        3.0  0.0862 0.0453      0.0039
                 alt       30.0  0.0020 0.1743      0.8457
                 alt       60.0  0.0507 0.1959      0.3223
                 alt      120.0 -0.4105 0.1458      0.0020
          alt+shield        3.0  0.0812 0.0399      0.0039
          alt+shield       30.0 -0.0620 0.1534      0.4922
          alt+shield       60.0 -0.0234 0.2695      0.6250
          alt+shield      120.0 -0.5912 0.1935      0.0020
                  dw        3.0  0.0109 0.0729      1.0000
                  dw       30.0 -0.3364 0.1823      0.0039
                  dw       60.0 -0.4976 0.2433      0.0020
                  dw      120.0 -1.4291 0.2734      0.0020
           dw+shield        3.0  0.0055 0.0701      1.0000
           dw+shield       30.0 -0.3438 0.2277      0.0137
           dw+shield       60.0 -0.4027 0.1947      0.0020
           dw+shield      120.0 -1.5305 0.3212      0.0020
          e2e_lam0.1        3.0 -0.0297 0.0615      0.3594
          e2e_lam0.1       30.0 -0.1389 0.1481      0.0645
          e2e_lam0.1       60.0 -0.2619 0.3038      0.1055
          e2e_lam0.1      120.0 -0.6189 0.3972      0.0098
   e2e_lam0.1+shield        3.0 -0.0312 0.0605      0.3008
   e2e_lam0.1+shield       30.0  0.0324 0.1106      0.6953
   e2e_lam0.1+shield       60.0 -0.0862 0.2878      0.4922
   e2e_lam0.1+shield      120.0 -0.2439 0.4759      0.4922
two_stage_mlp+shield        3.0  0.0043 0.0124      0.6250
two_stage_mlp+shield       30.0 -0.0219 0.1412      0.7695
two_stage_mlp+shield       60.0  0.0535 0.1011      0.3223
two_stage_mlp+shield      120.0  0.0601 0.4113      0.8457

Predictor on the CHO test rows (mean over seeds; ece = raw output, ece_temp after refitting temperature, *_as_used = the calibrated probabilities the controller saw):

              macro_f1  macro_pr_auc  pr_auc_SUCCESS  pr_auc_PING_PONG  pr_auc_TOO_LATE  pr_auc_TOO_EARLY  pr_auc_WRONG_CELL     ece  ece_temp  ece_as_used  nll_as_used  mean_p_SUCCESS  mean_p_PING_PONG  mean_p_TOO_LATE  mean_p_TOO_EARLY  mean_p_WRONG_CELL
method                                                                                                                                                                                                                                                          
alt             0.3136        0.3748          0.8553            0.0616           0.7637            0.0427             0.1506  0.0733    0.0191       0.0111       0.7473          0.5738            0.0267           0.3217            0.0099             0.0678
dw              0.3005        0.3784          0.8573            0.0687           0.7659            0.0407             0.1593  0.0903    0.0154       0.0101       0.7430          0.5733            0.0270           0.3219            0.0095             0.0684
e2e_lam0.1      0.2987        0.3787          0.8587            0.0718           0.7649            0.0350             0.1631  0.0122    0.0110       0.0138       0.7452          0.5586            0.0221           0.3304            0.0076             0.0813
m1_predictor    0.2949        0.3795          0.8574            0.0692           0.7643            0.0396             0.1669  0.0127    0.0148       0.0100       0.7437          0.5697            0.0284           0.3205            0.0090             0.0724

Shield thresholds (mean over seeds; val_fire_*_pos = share of the targeted validation rows on which the rule fires):

               theta_late  theta_early  val_fire_late_pos  val_fire_early_pos
method                                                                       
alt                0.5380       0.1012             0.6502              0.2990
dw                 0.5453       0.0933             0.6517              0.2786
e2e_lam0.1         0.5765       0.0801             0.6493              0.2971
two_stage_mlp      0.5409       0.0934             0.6501              0.3003

## A3: per UE-minute (mean over scenarios ± 95 % CI)

              method   n  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  too_late_per_ue_min  too_late_per_ue_min_ci  too_early_per_ue_min  too_early_per_ue_min_ci  wrong_cell_per_ue_min  wrong_cell_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  hof_per_ue_min  hof_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci  mean_throughput_Mbps  mean_throughput_Mbps_ci  total_interruption_ms_per_ue_s  total_interruption_ms_per_ue_s_ci  signalling_per_ue_s  signalling_per_ue_s_ci  reserved_cells_avg  reserved_cells_avg_ci  shield_intervention_rate  shield_intervention_rate_ci
             default  40                 25.733                     0.612           4.199              0.106                4.053                   0.103                 0.128                    0.019                  1.005                     0.068                 0.440                    0.041           1.051              0.067        0.138           0.003                27.485                    0.423                          35.607                              0.734                0.752                   0.018                 0.0                    0.0                       NaN                          NaN
       oracle_static  40                 22.805                     0.675           3.397              0.104                3.269                   0.108                 0.098                    0.014                  0.987                     0.068                 1.047                    0.090           1.014              0.062        0.185           0.005                28.359                    0.434                          34.191                              0.829                0.853                   0.023                 0.0                    0.0                       NaN                          NaN
           bayes_opt  40                 22.776                     0.622           3.470              0.101                3.336                   0.103                 0.083                    0.012                  0.953                     0.072                 0.954                    0.077           0.962              0.062        0.179           0.004                28.275                    0.434                          33.886                              0.789                0.833                   0.022                 0.0                    0.0                       NaN                          NaN
                 mro  40                 24.995                     0.653           3.673              0.093                3.534                   0.085                 0.166                    0.018                  1.171                     0.078                 0.970                    0.063           1.259              0.075        0.172           0.004                28.011                    0.432                          36.279                              0.825                0.863                   0.021                 0.0                    0.0                       NaN                          NaN
            dqn_pred 200                 23.369                     0.266           3.783              0.059                3.597                   0.052                 0.077                    0.005                  0.837                     0.027                 0.698                    0.042           0.848              0.028        0.159           0.003                27.976                    0.174                          33.574                              0.294                0.771                   0.010                 0.0                    0.0                       NaN                          NaN
          dqn_nopred 200                 24.087                     0.345           4.027              0.092                3.852                   0.086                 0.063                    0.007                  0.759                     0.039                 0.620                    0.061           0.760              0.041        0.148           0.004                27.749                    0.181                          33.612                              0.339                0.733                   0.017                 0.0                    0.0                       NaN                          NaN
      base_paper_fix 200                 25.673                     0.333           4.586              0.071                3.754                   0.077                 0.077                    0.007                  0.507                     0.027                 0.473                    0.031           0.529              0.028        0.133           0.002                27.472                    0.173                          34.090                              0.322                0.585                   0.009                 0.0                    0.0                       NaN                          NaN
       two_stage_mlp 200                 23.346                     0.285           3.806              0.072                3.638                   0.068                 0.077                    0.007                  0.816                     0.034                 0.677                    0.049           0.824              0.036        0.158           0.003                27.980                    0.175                          33.488                              0.317                0.765                   0.014                 0.0                    0.0                       NaN                          NaN
                 alt 200                 23.571                     0.284           3.779              0.076                3.623                   0.073                 0.087                    0.009                  0.867                     0.038                 0.731                    0.056           0.886              0.042        0.161           0.004                27.997                    0.178                          33.914                              0.325                0.783                   0.016                 0.0                    0.0                       NaN                          NaN
                  dw 200                 23.290                     0.278           3.687              0.059                3.533                   0.057                 0.089                    0.007                  0.900                     0.035                 0.764                    0.045           0.917              0.035        0.165           0.003                28.053                    0.172                          33.847                              0.332                0.796                   0.013                 0.0                    0.0                       NaN                          NaN
          e2e_lam0.1 200                 23.447                     0.280           3.788              0.071                3.606                   0.065                 0.076                    0.007                  0.818                     0.037                 0.764                    0.051           0.828              0.039        0.162           0.003                28.009                    0.175                          33.674                              0.321                0.771                   0.016                 0.0                    0.0                       NaN                          NaN
two_stage_mlp+shield 200                 23.594                     0.263           3.835              0.067                3.670                   0.063                 0.078                    0.006                  0.859                     0.034                 0.635                    0.045           0.870              0.036        0.155           0.003                27.926                    0.174                          33.723                              0.304                0.770                   0.014                 0.0                    0.0                     0.107                        0.005
          alt+shield 200                 23.989                     0.276           3.876              0.070                3.723                   0.068                 0.093                    0.009                  0.908                     0.037                 0.608                    0.048           0.931              0.041        0.153           0.003                27.843                    0.176                          34.160                              0.321                0.779                   0.014                 0.0                    0.0                     0.175                        0.009
           dw+shield 200                 23.743                     0.261           3.796              0.055                3.647                   0.054                 0.089                    0.008                  0.942                     0.034                 0.622                    0.038           0.963              0.035        0.156           0.003                27.891                    0.171                          34.113                              0.319                0.791                   0.012                 0.0                    0.0                     0.166                        0.006
   e2e_lam0.1+shield 200                 23.694                     0.264           3.815              0.062                3.658                   0.059                 0.083                    0.007                  0.884                     0.036                 0.680                    0.047           0.898              0.038        0.158           0.003                27.937                    0.174                          33.971                              0.323                0.782                   0.014                 0.0                    0.0                     0.146                        0.007

Paired against the reference (episode level):

              method train_seeds  n_episodes  method_minus_reference     ci  effect_size_dz  wilcoxon_p
                 alt   0,1,2,3,4          40                  0.2242 0.1535          0.4671      0.0109
          alt+shield   0,1,2,3,4          40                  0.6424 0.1807          1.1369      0.0000
                  dw   0,1,2,3,4          40                 -0.0565 0.1217         -0.1484      0.8036
           dw+shield   0,1,2,3,4          40                  0.3965 0.2100          0.6039      0.0014
          e2e_lam0.1   0,1,2,3,4          40                  0.1006 0.1145          0.2810      0.0675
   e2e_lam0.1+shield   0,1,2,3,4          40                  0.3479 0.1245          0.8936      0.0000
two_stage_mlp+shield   0,1,2,3,4          40                  0.2477 0.1110          0.7134      0.0001

Seed level (training seed = unit; per-seed mean over all evaluation episodes; method minus reference):

              method  n_seeds                    seed_diffs  mean_diff    t_p  wilcoxon_p
                 alt        5 +0.20 -0.24 +0.23 +0.64 +0.29     0.2242 0.1818      0.3125
          alt+shield        5 +0.35 +0.16 +0.76 +1.24 +0.70     0.6424 0.0257      0.0625
                  dw        5 -0.66 -0.02 -0.09 +0.57 -0.08    -0.0565 0.7863      0.4375
           dw+shield        5 -0.34 +0.36 +0.61 +1.07 +0.28     0.3965 0.1606      0.1875
          e2e_lam0.1        5 -0.34 +0.22 +0.53 -0.03 +0.12     0.1006 0.5188      0.6250
   e2e_lam0.1+shield        5 -0.32 +0.36 +0.98 +0.26 +0.46     0.3479 0.1699      0.1875
two_stage_mlp+shield        5 +0.15 +0.34 +0.23 +0.20 +0.32     0.2477 0.0028      0.0625

Shield effect (same agent with minus without the shield):

       method  shield_minus_none     ci  effect_size_dz  wilcoxon_p  intervention_rate
          alt             0.4182 0.1665          0.8032      0.0001             0.1750
           dw             0.4530 0.1634          0.8865      0.0000             0.1659
   e2e_lam0.1             0.2473 0.1229          0.6437      0.0004             0.1455
two_stage_mlp             0.2477 0.1110          0.7134      0.0001             0.1071

By speed (method minus reference):

              method  speed_kmh    diff     ci  wilcoxon_p
                 alt        3.0  0.0160 0.0813      0.6953
                 alt       30.0  0.0090 0.1965      0.9434
                 alt       60.0  0.0909 0.3177      0.5566
                 alt      120.0  0.7809 0.3568      0.0039
          alt+shield        3.0  0.0059 0.0775      0.7695
          alt+shield       30.0  0.8964 0.1932      0.0020
          alt+shield       60.0  0.7988 0.4855      0.0059
          alt+shield      120.0  0.8687 0.3449      0.0020
                  dw        3.0  0.0304 0.0474      0.1602
                  dw       30.0  0.1303 0.2688      0.2754
                  dw       60.0 -0.1417 0.2455      0.2754
                  dw      120.0 -0.2451 0.3713      0.2324
           dw+shield        3.0  0.0300 0.0461      0.2324
           dw+shield       30.0  0.9397 0.3645      0.0020
           dw+shield       60.0  0.7020 0.4460      0.0137
           dw+shield      120.0 -0.0859 0.4386      0.7695
          e2e_lam0.1        3.0  0.0964 0.0658      0.0039
          e2e_lam0.1       30.0 -0.0343 0.2628      0.7695
          e2e_lam0.1       60.0  0.0051 0.2445      0.9375
          e2e_lam0.1      120.0  0.3352 0.3225      0.0527
   e2e_lam0.1+shield        3.0  0.0983 0.0640      0.0039
   e2e_lam0.1+shield       30.0  0.4406 0.2399      0.0098
   e2e_lam0.1+shield       60.0  0.5186 0.3347      0.0098
   e2e_lam0.1+shield      120.0  0.3340 0.3247      0.0293
two_stage_mlp+shield        3.0 -0.0008 0.0041      1.0000
two_stage_mlp+shield       30.0  0.4433 0.1963      0.0020
two_stage_mlp+shield       60.0  0.3575 0.3200      0.0273
two_stage_mlp+shield      120.0  0.1908 0.2467      0.1309

Predictor on the A3 test rows (mean over seeds; ece = raw output, ece_temp after refitting temperature, *_as_used = the calibrated probabilities the controller saw):

              macro_f1  macro_pr_auc  pr_auc_SUCCESS  pr_auc_PING_PONG  pr_auc_TOO_LATE  pr_auc_TOO_EARLY  pr_auc_WRONG_CELL     ece  ece_temp  ece_as_used  nll_as_used  mean_p_SUCCESS  mean_p_PING_PONG  mean_p_TOO_LATE  mean_p_TOO_EARLY  mean_p_WRONG_CELL
method                                                                                                                                                                                                                                                          
alt             0.4130        0.4750          0.8657            0.1473           0.7279            0.2684             0.3658  0.0654    0.0118       0.0147       0.7201          0.5670            0.0465           0.2974            0.0111             0.0779
dw              0.4140        0.4752          0.8643            0.1408           0.7267            0.2749             0.3693  0.0808    0.0135       0.0139       0.7219          0.5677            0.0465           0.2970            0.0111             0.0777
e2e_lam0.1      0.4127        0.4865          0.8671            0.1643           0.7314            0.2974             0.3725  0.0108    0.0116       0.0142       0.7176          0.5630            0.0379           0.3072            0.0115             0.0803
m1_predictor    0.4098        0.4859          0.8677            0.1633           0.7304            0.2952             0.3730  0.0154    0.0167       0.0148       0.7160          0.5683            0.0420           0.3003            0.0119             0.0775

Shield thresholds (mean over seeds; val_fire_*_pos = share of the targeted validation rows on which the rule fires):

               theta_late  theta_early  val_fire_late_pos  val_fire_early_pos
method                                                                       
alt                0.6186       0.1180             0.6233              0.4800
dw                 0.6266       0.1169             0.6219              0.4759
e2e_lam0.1         0.6399       0.0989             0.6318              0.5003
two_stage_mlp      0.6340       0.1079             0.6277              0.4899

# Phase 4 M2: DW and E2E vs the two-stage reference

Version: sim_v2 corrected (handover.command_delivery = bler_curve = sim_v2/config/corrected.yaml); predictor data phase2_v2 (config/phase2_v2.yaml; datasets in sim_v2/results_v2).

Every method: the same stage-A checkpoint (round 15), the same last rounds, the same evaluation episodes (5 per scenario, Phase 3 evaluation seeds). Paired differences: method minus reference, both averaged over the method's training seeds per episode (negative = method better).

## LTM: cost per UE-minute (mean over scenarios ± 95 % CI)

       method   n  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  too_late_per_ue_min  too_late_per_ue_min_ci  too_early_per_ue_min  too_early_per_ue_min_ci  wrong_cell_per_ue_min  wrong_cell_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
      default  40                 27.442                     0.698           4.788              0.123                4.712                   0.123                 0.003                    0.003                  0.560                     0.033                 0.771                    0.057        0.134           0.003
oracle_static  40                 22.429                     0.552           3.877              0.106                3.815                   0.106                 0.000                    0.000                  0.451                     0.037                 0.738                    0.062        0.152           0.003
    bayes_opt  40                 22.375                     0.562           3.891              0.104                3.829                   0.105                 0.000                    0.000                  0.435                     0.033                 0.707                    0.062        0.151           0.004
          mro  40                 28.024                     0.636           4.714              0.112                4.639                   0.113                 0.008                    0.005                  0.642                     0.051                 1.071                    0.084        0.142           0.004
     dqn_pred 200                 22.870                     0.257           3.975              0.047                3.902                   0.047                 0.001                    0.001                  0.460                     0.019                 0.717                    0.034        0.149           0.002
   dqn_nopred 200                 23.020                     0.261           4.060              0.048                3.986                   0.048                 0.000                    0.000                  0.429                     0.015                 0.649                    0.030        0.144           0.002
two_stage_mlp 200                 23.127                     0.286           3.969              0.049                3.897                   0.049                 0.001                    0.001                  0.484                     0.024                 0.809                    0.066        0.151           0.002
           dw 200                 22.866                     0.249           4.035              0.045                3.962                   0.045                 0.001                    0.000                  0.432                     0.013                 0.623                    0.027        0.145           0.001
   e2e_lam0.1 200                 23.023                     0.263           4.042              0.051                3.968                   0.051                 0.000                    0.000                  0.443                     0.021                 0.665                    0.041        0.146           0.002
   e2e_lam0.3 120                 22.822                     0.321           3.992              0.060                3.918                   0.060                 0.000                    0.000                  0.449                     0.019                 0.673                    0.047        0.147           0.002
     e2e_lam1 120                 23.084                     0.380           4.054              0.077                3.980                   0.077                 0.001                    0.001                  0.432                     0.020                 0.684                    0.043        0.147           0.003
     e2e_lam3 120                 22.946                     0.346           4.019              0.059                3.946                   0.059                 0.000                    0.000                  0.439                     0.020                 0.689                    0.046        0.148           0.002

Paired against the reference (two_stage_mlp):

    method train_seeds  n_episodes  method_minus_reference     ci  effect_size_dz  wilcoxon_p
        dw   0,1,2,3,4          40                 -0.2612 0.1893         -0.4412      0.0141
e2e_lam0.1   0,1,2,3,4          40                 -0.1043 0.1446         -0.2307      0.2853
e2e_lam0.3       0,1,2          40                 -0.4963 0.2563         -0.6193      0.0004
  e2e_lam1       0,1,2          40                 -0.2351 0.2436         -0.3087      0.0507
  e2e_lam3       0,1,2          40                 -0.3724 0.2805         -0.4245      0.0035

By speed (method minus reference):

    method  speed_kmh    diff     ci  wilcoxon_p
        dw        3.0  0.0027 0.0604      0.7695
        dw       30.0 -0.0714 0.1916      0.5566
        dw       60.0 -0.1889 0.2974      0.1934
        dw      120.0 -0.7871 0.6543      0.0195
e2e_lam0.1        3.0  0.0273 0.0245      0.0293
e2e_lam0.1       30.0 -0.1705 0.2198      0.1309
e2e_lam0.1       60.0 -0.1717 0.2356      0.1934
e2e_lam0.1      120.0 -0.1022 0.5777      1.0000
e2e_lam0.3        3.0  0.0820 0.0751      0.0273
e2e_lam0.3       30.0 -0.2680 0.2905      0.1055
e2e_lam0.3       60.0 -0.3603 0.4672      0.1055
e2e_lam0.3      120.0 -1.4387 0.6168      0.0020
  e2e_lam1        3.0  0.0709 0.0938      0.1211
  e2e_lam1       30.0 -0.3584 0.2025      0.0039
  e2e_lam1       60.0 -0.2380 0.4492      0.2754
  e2e_lam1      120.0 -0.4150 0.9769      0.4316
  e2e_lam3        3.0 -0.0176 0.0805      0.7578
  e2e_lam3       30.0 -0.2387 0.2201      0.0488
  e2e_lam3       60.0 -0.4852 0.5121      0.0488
  e2e_lam3      120.0 -0.7480 1.1045      0.2324

Predictor on the LTM test rows (mean over seeds; classification metrics on the model's pre-calibration output; ece_temp after refitting temperature on validation; *_as_used = the calibrated probabilities the controller saw):

              macro_f1  macro_pr_auc  pr_auc_SUCCESS  pr_auc_PING_PONG  pr_auc_TOO_LATE  pr_auc_TOO_EARLY  pr_auc_WRONG_CELL  ece_temp  ece_as_used  nll_as_used  mean_p_SUCCESS  mean_p_PING_PONG  mean_p_TOO_LATE  mean_p_TOO_EARLY  mean_p_WRONG_CELL
method                                                                                                                                                                                                                                                  
dw              0.2839        0.3549          0.7534            0.2277           0.6929            0.0007             0.0998    0.0213       0.0147       0.8822          0.5393            0.0893           0.3217            0.0004             0.0493
e2e_lam0.1      0.2773        0.3610          0.7599            0.2423           0.6957            0.0012             0.1059    0.0116       0.0167       0.8775          0.5322            0.0911           0.3233            0.0003             0.0531
e2e_lam0.3      0.2795        0.3615          0.7602            0.2465           0.6945            0.0010             0.1052    0.0101       0.0198       0.8773          0.5371            0.0949           0.3153            0.0003             0.0525
e2e_lam1        0.2848        0.3601          0.7581            0.2430           0.6933            0.0011             0.1049    0.0131       0.0268       0.8819          0.5367            0.0954           0.3175            0.0003             0.0501
e2e_lam3        0.2862        0.3568          0.7541            0.2365           0.6898            0.0012             0.1025    0.0174       0.0350       0.8914          0.5383            0.0954           0.3154            0.0002             0.0507
m1_predictor    0.2731        0.3594          0.7577            0.2396           0.6929            0.0007             0.1062    0.0117       0.0108       0.8795          0.5398            0.0929           0.3186            0.0004             0.0483

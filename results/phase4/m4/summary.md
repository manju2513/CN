# Phase 4 M4: full evaluation, ablations, generalisation, diagnostics

Version: sim_v2 corrected (handover.command_delivery = bler_curve = sim_v2/config/corrected.yaml); predictor data phase2_v2 (config/phase2_v2.yaml; datasets in sim_v2/results_v2).

Differences are method minus reference on the same evaluation environments (scenario x evaluation seed), both averaged over the same training seeds. ci_t = t interval over environments; boot_lo/hi = bootstrap over evaluation environments (2000 resamples, 95%); dz = mean / sd of the environment differences; wilcoxon_p = signed-rank over environments; seed_t_p = t-test with the training seed as the unit.

## 1. Main comparison with avoidability classes (all mechanisms, 5 training seeds)

LTM consistency with M3 (same agents and episodes): 1000 episodes, max |diff| 0.00e+00

### LTM

              method  n_episodes  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_av_avoidable_per_ue_min  rlf_av_late_onset_per_ue_min  rlf_av_marginal_per_ue_min  rlf_av_unavoidable_per_ue_min  rlf_av_unknown_per_ue_min
                 alt         200                 22.896                    18.226           3.980                        3.877                         0.103                         0.0                            0.0                        0.0
                  dw         200                 22.866                    18.199           4.035                        3.929                         0.106                         0.0                            0.0                        0.0
           dw+shield         200                 22.912                    18.220           4.029                        3.924                         0.106                         0.0                            0.0                        0.0
          e2e_lam0.1         200                 23.023                    18.434           4.042                        3.936                         0.107                         0.0                            0.0                        0.0
       two_stage_mlp         200                 23.127                    18.439           3.969                        3.862                         0.108                         0.0                            0.0                        0.0
two_stage_mlp+shield         200                 23.018                    18.310           3.962                        3.856                         0.107                         0.0                            0.0                        0.0

Total cost:

              method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p                    seed_diffs  seed_t_p
                 alt two_stage_mlp   0,1,2,3,4     40      22.8959   23.1269 -0.2310 0.1552  -0.3801  -0.0910 -0.4761      0.0026 -0.88 +0.12 -0.47 -0.12 +0.19    0.3115
                  dw two_stage_mlp   0,1,2,3,4     40      22.8658   23.1269 -0.2612 0.1893  -0.4416  -0.0904 -0.4412      0.0141 -0.81 +0.24 -1.09 +0.18 +0.17    0.4106
          e2e_lam0.1 two_stage_mlp   0,1,2,3,4     40      23.0226   23.1269 -0.1043 0.1446  -0.2409   0.0297 -0.2307      0.2853 -0.12 +0.39 -1.03 -0.09 +0.32    0.7023
two_stage_mlp+shield two_stage_mlp   0,1,2,3,4     40      23.0184   23.1269 -0.1085 0.0961  -0.2025  -0.0191 -0.3610      0.0475 -0.37 +0.03 -0.34 +0.09 +0.05    0.3414
           dw+shield            dw   0,1,2,3,4     40      22.9121   22.8658  0.0463 0.0879  -0.0364   0.1309  0.1686      0.3172 +0.22 -0.04 +0.27 -0.13 -0.08    0.6068

AVOIDABLE RLFs per UE-minute:

              method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p                    seed_diffs  seed_t_p
                 alt two_stage_mlp   0,1,2,3,4     40       3.8773    3.8620  0.0152 0.0251  -0.0076   0.0397  0.1942      0.4846 -0.00 -0.01 +0.15 -0.03 -0.03    0.6817
                  dw two_stage_mlp   0,1,2,3,4     40       3.9294    3.8620  0.0673 0.0415   0.0305   0.1089  0.5191      0.0032 +0.01 +0.09 +0.19 +0.00 +0.05    0.1209
          e2e_lam0.1 two_stage_mlp   0,1,2,3,4     40       3.9359    3.8620  0.0739 0.0458   0.0324   0.1213  0.5156      0.0041 -0.06 +0.10 +0.23 -0.05 +0.15    0.2576
two_stage_mlp+shield two_stage_mlp   0,1,2,3,4     40       3.8563    3.8620 -0.0058 0.0165  -0.0211   0.0104 -0.1113      0.3695 -0.04 +0.00 +0.03 +0.01 -0.02    0.6397
           dw+shield            dw   0,1,2,3,4     40       3.9236    3.9294 -0.0058 0.0152  -0.0210   0.0084 -0.1211      0.4523 +0.05 -0.03 +0.01 -0.04 -0.01    0.7231

CHO consistency with M3 (same agents and episodes): 1000 episodes, max |diff| 0.00e+00

### CHO

              method  n_episodes  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_av_avoidable_per_ue_min  rlf_av_late_onset_per_ue_min  rlf_av_marginal_per_ue_min  rlf_av_unavoidable_per_ue_min  rlf_av_unknown_per_ue_min
                 alt         200                 14.630                    12.298           2.327                        2.231                         0.096                         0.0                            0.0                        0.0
                  dw         200                 14.135                    11.984           2.247                        2.148                         0.098                         0.0                            0.0                        0.0
           dw+shield         200                 14.130                    11.953           2.186                        2.094                         0.093                         0.0                            0.0                        0.0
          e2e_lam0.1         200                 14.435                    12.269           2.257                        2.160                         0.098                         0.0                            0.0                        0.0
       two_stage_mlp         200                 14.698                    12.459           2.338                        2.239                         0.099                         0.0                            0.0                        0.0
two_stage_mlp+shield         200                 14.722                    12.463           2.262                        2.167                         0.096                         0.0                            0.0                        0.0

Total cost:

              method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p                    seed_diffs  seed_t_p
                 alt two_stage_mlp   0,1,2,3,4     40      14.6297   14.6976 -0.0679 0.0919  -0.1580   0.0201 -0.2363      0.4762 +0.06 +0.82 +0.01 -1.20 -0.02    0.8445
                  dw two_stage_mlp   0,1,2,3,4     40      14.1345   14.6976 -0.5630 0.1942  -0.7618  -0.3774 -0.9270      0.0000 -0.22 +0.04 -0.76 -2.38 +0.51    0.3220
          e2e_lam0.1 two_stage_mlp   0,1,2,3,4     40      14.4352   14.6976 -0.2623 0.1337  -0.3927  -0.1399 -0.6276      0.0004 -0.03 +0.32 +0.60 -2.35 +0.15    0.6485
two_stage_mlp+shield two_stage_mlp   0,1,2,3,4     40      14.7216   14.6976  0.0240 0.0966  -0.0658   0.1131  0.0795      0.7005 +0.08 +0.07 +0.01 -0.26 +0.22    0.7790
           dw+shield            dw   0,1,2,3,4     40      14.1297   14.1345 -0.0049 0.0689  -0.0688   0.0631 -0.0226      0.8722 -0.01 +0.03 +0.08 -0.08 -0.04    0.8673

AVOIDABLE RLFs per UE-minute:

              method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p                    seed_diffs  seed_t_p
                 alt two_stage_mlp   0,1,2,3,4     40       2.2313    2.2389 -0.0076 0.0218  -0.0278   0.0130 -0.1117       0.743 -0.01 +0.19 -0.08 -0.13 -0.00    0.8952
                  dw two_stage_mlp   0,1,2,3,4     40       2.1485    2.2389 -0.0904 0.0388  -0.1295  -0.0529 -0.7446       0.000 -0.05 -0.02 -0.18 -0.34 +0.14    0.3271
          e2e_lam0.1 two_stage_mlp   0,1,2,3,4     40       2.1595    2.2389 -0.0794 0.0284  -0.1069  -0.0534 -0.8938       0.000 +0.01 +0.03 -0.03 -0.46 +0.06    0.4564
two_stage_mlp+shield two_stage_mlp   0,1,2,3,4     40       2.1665    2.2389 -0.0724 0.0272  -0.1004  -0.0483 -0.8506       0.000 -0.04 -0.05 -0.08 -0.19 -0.01    0.0828
           dw+shield            dw   0,1,2,3,4     40       2.0938    2.1485 -0.0547 0.0237  -0.0783  -0.0330 -0.7387       0.000 -0.06 -0.05 -0.04 -0.07 -0.05    0.0009

A3 consistency with M3 (same agents and episodes): 1000 episodes, max |diff| 0.00e+00

### A3

              method  n_episodes  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_av_avoidable_per_ue_min  rlf_av_late_onset_per_ue_min  rlf_av_marginal_per_ue_min  rlf_av_unavoidable_per_ue_min  rlf_av_unknown_per_ue_min
                 alt         200                 23.571                    18.224           3.779                        3.608                         0.173                         0.0                            0.0                        0.0
                  dw         200                 23.290                    17.829           3.687                        3.514                         0.173                         0.0                            0.0                        0.0
           dw+shield         200                 23.743                    17.815           3.796                        3.627                         0.170                         0.0                            0.0                        0.0
          e2e_lam0.1         200                 23.447                    18.056           3.788                        3.616                         0.172                         0.0                            0.0                        0.0
       two_stage_mlp         200                 23.346                    17.958           3.806                        3.635                         0.171                         0.0                            0.0                        0.0
two_stage_mlp+shield         200                 23.594                    17.983           3.835                        3.668                         0.168                         0.0                            0.0                        0.0

Total cost:

              method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p                    seed_diffs  seed_t_p
                 alt two_stage_mlp   0,1,2,3,4     40      23.5706   23.3464  0.2242 0.1535   0.0870   0.3801  0.4671      0.0109 +0.20 -0.24 +0.23 +0.64 +0.29    0.1818
                  dw two_stage_mlp   0,1,2,3,4     40      23.2900   23.3464 -0.0565 0.1217  -0.1732   0.0534 -0.1484      0.8036 -0.66 -0.02 -0.09 +0.57 -0.08    0.7863
          e2e_lam0.1 two_stage_mlp   0,1,2,3,4     40      23.4470   23.3464  0.1006 0.1145  -0.0084   0.2121  0.2810      0.0675 -0.34 +0.22 +0.53 -0.03 +0.12    0.5188
two_stage_mlp+shield two_stage_mlp   0,1,2,3,4     40      23.5941   23.3464  0.2477 0.1110   0.1471   0.3567  0.7134      0.0001 +0.15 +0.34 +0.23 +0.20 +0.32    0.0028
           dw+shield            dw   0,1,2,3,4     40      23.7429   23.2900  0.4530 0.1634   0.2987   0.6059  0.8865      0.0000 +0.32 +0.38 +0.70 +0.51 +0.36    0.0027

AVOIDABLE RLFs per UE-minute:

              method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p                    seed_diffs  seed_t_p
                 alt two_stage_mlp   0,1,2,3,4     40       3.6075    3.6352 -0.0277 0.0477  -0.0724   0.0186 -0.1856      0.1584 +0.06 -0.35 -0.07 +0.25 -0.03    0.7900
                  dw two_stage_mlp   0,1,2,3,4     40       3.5144    3.6352 -0.1208 0.0646  -0.1816  -0.0599 -0.5983      0.0024 -0.37 -0.36 -0.13 +0.20 +0.06    0.3466
          e2e_lam0.1 two_stage_mlp   0,1,2,3,4     40       3.6164    3.6352 -0.0188 0.0369  -0.0537   0.0194 -0.1630      0.1220 -0.14 +0.08 -0.08 -0.26 +0.31    0.8578
two_stage_mlp+shield two_stage_mlp   0,1,2,3,4     40       3.6683    3.6352  0.0331 0.0265   0.0074   0.0567  0.3996      0.0150 -0.01 +0.07 +0.04 +0.03 +0.03    0.0572
           dw+shield            dw   0,1,2,3,4     40       3.6268    3.5144  0.1124 0.0455   0.0673   0.1560  0.7894      0.0001 +0.12 +0.17 +0.12 +0.12 +0.03    0.0078

## 2. Shield threshold sweep (reference and DW; training seeds 0,1,2, 2 episodes per scenario)

mech        method                        variant  false_block_rate   cost   rlf  avoidable_rlf  intervention_rate  early_fired  cost_vs_unshielded  boot_lo  boot_hi  wilcoxon_p
 ltm two_stage_mlp                  two_stage_mlp              0.00 22.999 3.854          3.743                NaN          NaN               0.000      NaN      NaN         NaN
 ltm two_stage_mlp           two_stage_mlp+shield              0.10 22.800 3.851          3.737              0.064        0.102              -0.198   -0.518    0.069       0.422
 ltm two_stage_mlp       two_stage_mlp+shield0.05              0.05 22.847 3.845          3.735              0.042        0.050              -0.152   -0.404    0.081       0.182
 ltm two_stage_mlp        two_stage_mlp+shield0.2              0.20 22.830 3.863          3.753              0.107        0.199              -0.168   -0.513    0.163       0.279
 ltm two_stage_mlp        two_stage_mlp+shield0.3              0.30 22.658 3.877          3.763              0.169        0.309              -0.341   -0.751    0.007       0.198
 ltm two_stage_mlp two_stage_mlp+shield_late_only              0.10 23.156 3.825          3.714              0.035        0.000               0.157   -0.078    0.465       0.347
 ltm            dw                             dw              0.00 22.333 3.934          3.824                NaN          NaN               0.000      NaN      NaN         NaN
 ltm            dw                      dw+shield              0.10 22.754 3.979          3.866              0.051        0.065               0.421    0.224    0.629       0.004
 ltm            dw                  dw+shield0.05              0.05 22.661 3.966          3.854              0.036        0.031               0.328    0.124    0.547       0.013
 ltm            dw                   dw+shield0.2              0.20 22.611 3.943          3.837              0.092        0.147               0.278    0.125    0.452       0.008
 ltm            dw                   dw+shield0.3              0.30 22.775 3.977          3.872              0.159        0.254               0.442    0.241    0.662       0.002
 ltm            dw            dw+shield_late_only              0.10 22.540 3.936          3.822              0.037        0.000               0.207    0.047    0.379       0.050
 cho two_stage_mlp                  two_stage_mlp              0.00 14.150 2.245          2.151                NaN          NaN               0.000      NaN      NaN         NaN
 cho two_stage_mlp           two_stage_mlp+shield              0.10 14.215 2.194          2.101              0.064        0.009               0.065   -0.105    0.237       0.422
 cho two_stage_mlp       two_stage_mlp+shield0.05              0.05 14.061 2.195          2.103              0.042        0.003              -0.089   -0.171   -0.003       0.081
 cho two_stage_mlp        two_stage_mlp+shield0.2              0.20 14.322 2.157          2.074              0.109        0.030               0.173   -0.026    0.386       0.173
 cho two_stage_mlp        two_stage_mlp+shield0.3              0.30 14.509 2.127          2.039              0.171        0.071               0.359    0.109    0.670       0.020
 cho two_stage_mlp two_stage_mlp+shield_late_only              0.10 14.169 2.190          2.098              0.059        0.000               0.019   -0.109    0.149       0.754
 cho            dw                             dw              0.00 13.867 2.161          2.071                NaN          NaN               0.000      NaN      NaN         NaN
 cho            dw                      dw+shield              0.10 13.900 2.110          2.026              0.070        0.014               0.033   -0.135    0.226       0.937
 cho            dw                  dw+shield0.05              0.05 13.877 2.150          2.063              0.049        0.006               0.010   -0.119    0.153       0.937
 cho            dw                   dw+shield0.2              0.20 14.113 2.101          2.014              0.114        0.042               0.245    0.086    0.434       0.011
 cho            dw                   dw+shield0.3              0.30 14.386 2.066          1.979              0.171        0.085               0.519    0.257    0.832       0.003
 cho            dw            dw+shield_late_only              0.10 13.892 2.116          2.029              0.064        0.000               0.025   -0.125    0.191       0.875
  a3 two_stage_mlp                  two_stage_mlp              0.00 23.070 3.826          3.659                NaN          NaN               0.000      NaN      NaN         NaN
  a3 two_stage_mlp           two_stage_mlp+shield              0.10 23.368 3.866          3.702              0.101        0.183               0.298    0.075    0.543       0.019
  a3 two_stage_mlp       two_stage_mlp+shield0.05              0.05 23.156 3.829          3.661              0.037        0.088               0.085   -0.003    0.187       0.117
  a3 two_stage_mlp        two_stage_mlp+shield0.2              0.20 23.804 3.979          3.824              0.241        0.327               0.733    0.390    1.068       0.004
  a3 two_stage_mlp        two_stage_mlp+shield0.3              0.30 24.724 4.180          4.025              0.368        0.433               1.653    1.008    2.280       0.001
  a3 two_stage_mlp two_stage_mlp+shield_late_only              0.10 23.094 3.762          3.594              0.029        0.000               0.024   -0.149    0.181       0.505
  a3            dw                             dw              0.00 22.915 3.549          3.381                NaN          NaN               0.000      NaN      NaN         NaN
  a3            dw                      dw+shield              0.10 23.360 3.684          3.523              0.183        0.261               0.445    0.115    0.768       0.016
  a3            dw                  dw+shield0.05              0.05 23.076 3.608          3.446              0.086        0.162               0.161   -0.034    0.348       0.136
  a3            dw                   dw+shield0.2              0.20 24.195 3.883          3.722              0.348        0.396               1.280    0.697    1.880       0.001
  a3            dw                   dw+shield0.3              0.30 25.031 4.078          3.920              0.463        0.483               2.116    1.280    2.967       0.001
  a3            dw            dw+shield_late_only              0.10 23.046 3.500          3.335              0.027        0.000               0.131   -0.015    0.309       0.239

## 3. Ablations (LTM, training seeds 0,1,2)

E2E variants (lambda 0.1) and the reference with the non-distilled predictor:

       method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p        seed_diffs  seed_t_p
   e2e_lr0.01 two_stage_mlp       0,1,2     40      23.1091   23.3187 -0.2096 0.2425  -0.4450   0.0159 -0.2764      0.0954 -0.78 +1.04 -0.90    0.7702
      e2e_lr1 two_stage_mlp       0,1,2     40      22.9823   23.3187 -0.3364 0.2649  -0.5946  -0.0980 -0.4062      0.0265 -0.76 +0.45 -0.70    0.4835
     e2e_head two_stage_mlp       0,1,2     40      23.3091   23.3187 -0.0096 0.2275  -0.2342   0.1976 -0.0135      0.3083 -0.39 +1.33 -0.98    0.9902
       e2e_cw two_stage_mlp       0,1,2     40      22.8579   23.3187 -0.4608 0.2124  -0.6657  -0.2637 -0.6939      0.0001 -0.39 +0.09 -1.09    0.3110
ref_nodistill two_stage_mlp       0,1,2     40      23.0052   23.3187 -0.3135 0.2607  -0.5686  -0.0892 -0.3845      0.0456 -0.70 +0.14 -0.38    0.3254
   e2e_lr0.01    e2e_lam0.1       0,1,2     40      23.1091   23.0657  0.0434 0.1330  -0.0797   0.1751  0.1044      0.3348 -0.66 +0.65 +0.13    0.9195
      e2e_lr1    e2e_lam0.1       0,1,2     40      22.9823   23.0657 -0.0834 0.1889  -0.2764   0.0947 -0.1412      0.5992 -0.64 +0.06 +0.33    0.8000
     e2e_head    e2e_lam0.1       0,1,2     40      23.3091   23.0657  0.2434 0.1769   0.0759   0.4140  0.4401      0.0192 -0.27 +0.94 +0.05    0.5697
       e2e_cw    e2e_lam0.1       0,1,2     40      22.8579   23.0657 -0.2078 0.1952  -0.3982  -0.0146 -0.3405      0.0356 -0.27 -0.30 -0.06    0.1116

Lambda sweep (M2 runs, seeds 0,1,2; lambda chosen on validation cost, M2):

    method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p        seed_diffs  seed_t_p
e2e_lam0.1 two_stage_mlp       0,1,2     40      23.0657   23.3187 -0.2530 0.2127  -0.4630  -0.0649 -0.3805      0.0056 -0.12 +0.39 -1.03    0.6049
e2e_lam0.3 two_stage_mlp       0,1,2     40      22.8224   23.3187 -0.4963 0.2563  -0.7418  -0.2691 -0.6193      0.0004 -0.81 +0.21 -0.88    0.2956
  e2e_lam1 two_stage_mlp       0,1,2     40      23.0836   23.3187 -0.2351 0.2436  -0.4672  -0.0040 -0.3087      0.0507 -0.78 -0.02 +0.09    0.4787
  e2e_lam3 two_stage_mlp       0,1,2     40      22.9463   23.3187 -0.3724 0.2805  -0.6424  -0.1182 -0.4245      0.0035 -0.20 +0.22 -1.14    0.4537

Distillation on / off (M1 predictor, test split, 5 seeds):

        model  macro_f1  macro_f1_ci  macro_pr_auc  ece_temp  nll_temp
xgb_reference    0.3437       0.0039        0.4350    0.0099    0.7989
  mlp_distill    0.3508       0.0083        0.4395    0.0089    0.7917
mlp_nodistill    0.3527       0.0049        0.4348    0.0113    0.7974

## 4. TOO_LATE cost variants (LTM; default 5; each run trained and scored under its cost)

 too_late_cost         method                        vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p        seed_diffs  seed_t_p
           5.0       dwcm_tl5             two_stage_mlp       0,1,2     40      23.4637   23.3187  0.1450 0.2274  -0.0594   0.3737  0.2040      0.4009 -0.74 +0.63 +0.55    0.7753
           5.0             dw             two_stage_mlp       0,1,2     40      22.7670   23.3187 -0.5517 0.3028  -0.8453  -0.2784 -0.5827      0.0004 -0.81 +0.24 -1.09    0.3066
           3.0       dwcm_tl3                   ref_tl3       0,1,2     40      15.0613   15.1275 -0.0662 0.1080  -0.1707   0.0319 -0.1959      0.1391 +0.02 -0.07 -0.14    0.2830
           3.0        ref_tl3 two_stage_mlp_trained_tl5       0,1,2     40      15.1275   15.6078 -0.4803 0.2989  -0.7743  -0.2135 -0.5140      0.0073 -0.32 +0.12 -1.25    0.3563
           3.0       dwcm_tl3            dw_trained_tl5       0,1,2     40      15.0613   14.8714  0.1899 0.1098   0.0898   0.2955  0.5530      0.0015 +0.51 -0.01 +0.07    0.3613
           3.0 dw_trained_tl5 two_stage_mlp_trained_tl5       0,1,2     40      14.8714   15.6078 -0.7364 0.3345  -1.0644  -0.4369 -0.7041      0.0000 -0.81 +0.06 -1.45    0.2345
          10.0      dwcm_tl10                  ref_tl10       0,1,2     40      42.6327   42.4372  0.1954 0.2428  -0.0378   0.4273  0.2574      0.0844 +0.04 +0.60 -0.05    0.4358
          10.0       ref_tl10 two_stage_mlp_trained_tl5       0,1,2     40      42.4372   42.5959 -0.1587 0.2994  -0.4351   0.1186 -0.1695      0.2316 -0.61 +0.53 -0.39    0.6942
          10.0      dwcm_tl10            dw_trained_tl5       0,1,2     40      42.6327   42.5060  0.1267 0.3027  -0.1821   0.4070  0.1338      0.3074 +0.22 +0.42 -0.26    0.5916
          10.0 dw_trained_tl5 two_stage_mlp_trained_tl5       0,1,2     40      42.5060   42.5959 -0.0899 0.3823  -0.4370   0.2718 -0.0752      0.4427 -0.79 +0.71 -0.18    0.8554

## 5. Transfer A3 -> LTM (zero-shot: seeds 0,1,2,3,4; fine-tuned 5 rounds: seeds 0,1,2)

       method  n_episodes  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci
           dw         200                 22.866                    18.199           4.035              3.236
        dw_ft         120                 23.473                    18.553           3.962              3.144
       ref_ft         120                 22.993                    18.271           4.018              3.217
two_stage_mlp         200                 23.127                    18.439           3.969              3.150
        zs_dw         200                 32.015                    17.990           3.678              2.935
       zs_ref         200                 28.544                    17.496           3.770              3.016

method            vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p                      seed_diffs  seed_t_p
 zs_dw        zs_ref   0,1,2,3,4     40      32.0151   28.5440  3.4711 0.5111   2.9594   3.9399  2.1721      0.0000   +8.65 +7.18 +2.59 -3.07 +2.00    0.1699
 dw_ft        ref_ft       0,1,2     40      23.4733   22.9935  0.4798 0.1771   0.3161   0.6558  0.8663      0.0000               -0.22 -0.00 +1.66    0.5044
zs_ref two_stage_mlp   0,1,2,3,4     40      28.5440   23.1269  5.4171 0.7607   4.6725   6.1522  2.2775      0.0000   +2.32 +2.21 +4.87 +7.84 +9.85    0.0231
 zs_dw            dw   0,1,2,3,4     40      32.0151   22.8658  9.1494 0.7490   8.4678   9.8714  3.9067      0.0000 +11.78 +9.14 +8.56 +4.59 +11.68    0.0022
ref_ft two_stage_mlp       0,1,2     40      22.9935   23.3187 -0.3252 0.3293  -0.6375  -0.0342 -0.3158      0.1116               -0.53 +0.37 -0.81    0.4576
 dw_ft            dw       0,1,2     40      23.4733   22.7670  0.7063 0.2100   0.5053   0.9117  1.0758      0.0000               +0.05 +0.12 +1.94    0.3714

## 6. Generalisation (A3, training seeds 0,1,2)

Unseen = scenarios outside the split's training set. Rows 2-3: the split-trained agent minus the agent trained on every scenario (same method).

       split scenarios           method               vs train_seeds  n_env  mean_method  mean_ref    diff   ci_t  boot_lo  boot_hi      dz  wilcoxon_p          seed_diffs  seed_t_p
unseen_speed    unseen  unseen_speed_dw unseen_speed_ref       0,1,2     10      65.0133   57.6065  7.4068 0.5152   6.9853   7.8478 10.2847      0.0020 +10.02 +0.21 +11.98    0.1789
unseen_speed    unseen unseen_speed_ref    two_stage_mlp       0,1,2     10      57.6065   53.7041  3.9024 2.2874   2.0552   5.7530  1.2204      0.0020   +5.49 +0.59 +5.63    0.1426
unseen_speed    unseen  unseen_speed_dw               dw       0,1,2     10      65.0133   53.1954 11.8179 2.8537   9.5380  14.1180  2.9625      0.0020 +17.51 +0.45 +17.49    0.1732
unseen_speed      seen  unseen_speed_dw unseen_speed_ref       0,1,2     30      13.0593   13.0662 -0.0069 0.1279  -0.1264   0.1151 -0.0203      0.6576   -0.13 +0.19 -0.08    0.9507
unseen_speed      seen unseen_speed_ref    two_stage_mlp       0,1,2     30      13.0662   13.5196 -0.4533 0.2458  -0.6908  -0.2289 -0.6886      0.0001   -0.48 -0.79 -0.09    0.1534
unseen_speed      seen  unseen_speed_dw               dw       0,1,2     30      13.0593   13.3457 -0.2864 0.2346  -0.5067  -0.0685 -0.4558      0.0277   -0.40 -0.45 -0.01    0.1725
     density    unseen       density_dw      density_ref       0,1,2     20      25.1681   24.0075  1.1607 0.5672   0.6579   1.7334  0.9578      0.0009   +2.57 +1.07 -0.15    0.2782
     density    unseen      density_ref    two_stage_mlp       0,1,2     20      24.0075   23.3167  0.6907 0.5489   0.2451   1.2237  0.5889      0.0269   -0.36 +0.91 +1.52    0.3384
     density    unseen       density_dw               dw       0,1,2     20      25.1681   22.9850  2.1831 1.2020   1.1220   3.3347  0.8500      0.0002   +2.95 +1.89 +1.71    0.0299
     density      seen       density_dw      density_ref       0,1,2     20      23.6306   23.5785  0.0520 0.1648  -0.0966   0.2016  0.1478      0.5379   +0.34 -0.32 +0.14    0.8143
     density      seen      density_ref    two_stage_mlp       0,1,2     20      23.5785   23.8146 -0.2361 0.2093  -0.4387  -0.0514 -0.5280      0.0583   -0.40 -0.33 +0.02    0.2088
     density      seen       density_dw               dw       0,1,2     20      23.6306   23.6312 -0.0007 0.3545  -0.3565   0.2723 -0.0009      0.1769   +0.52 -0.51 -0.02    0.9985

## 7. Compute

wall_s_per_round = training rounds 16-20, mean over seeds (runs of one batch share the CPU: compare within a mechanism and batch); policy_ms_per_decision = evaluation, joint rollout (network + predictor + shield).

mech                 method  wall_s_per_round  policy_ms_per_decision
  a3                    alt           1568.51                    2.80
  a3                     dw           1550.45                    2.84
  a3              dw+shield               NaN                    3.64
  a3             e2e_lam0.1           1552.78                    2.82
  a3          two_stage_mlp           2296.43                    2.89
  a3   two_stage_mlp+shield               NaN                    3.67
 cho                    alt           2279.57                    2.61
 cho                     dw           2260.53                    2.55
 cho              dw+shield               NaN                    4.26
 cho             e2e_lam0.1           2262.96                    2.60
 cho          two_stage_mlp           2283.30                    2.60
 cho   two_stage_mlp+shield               NaN                    4.26
 ltm                    alt           2244.34                    2.86
 ltm                     dw           1650.47                    2.32
 ltm              dw+shield               NaN                    3.08
 ltm             e2e_lam0.1           1084.94                    2.54
 ltm             e2e_lam0.3           1663.64                     NaN
 ltm               e2e_lam1           1669.66                     NaN
 ltm               e2e_lam3           1675.77                     NaN
 ltm          two_stage_mlp           2269.84                    2.40
 ltm   two_stage_mlp+shield               NaN                    3.25
 ltm two_stage_shield_train            445.28                     NaN

## 8. Diagnostics

Class probabilities on the test rows (calibrated output; mean_abs_dp = mean |p - p_M1| per row):

                   mean_p_SUCCESS  mean_p_PING_PONG  mean_p_TOO_LATE  mean_p_TOO_EARLY  mean_p_WRONG_CELL  mean_abs_dp_SUCCESS  mean_abs_dp_PING_PONG  mean_abs_dp_TOO_LATE  mean_abs_dp_TOO_EARLY  mean_abs_dp_WRONG_CELL
mech method                                                                                                                                                                                                               
a3   alt                   0.5670            0.0465           0.2974            0.0111             0.0779               0.0339                 0.0136                0.0252                 0.0037                  0.0135
     dw                    0.5677            0.0465           0.2970            0.0111             0.0777               0.0332                 0.0151                0.0227                 0.0036                  0.0141
     e2e_lam0.1            0.5630            0.0379           0.3072            0.0115             0.0803               0.0248                 0.0071                0.0201                 0.0028                  0.0101
     m1_predictor          0.5683            0.0420           0.3003            0.0119             0.0775               0.0000                 0.0000                0.0000                 0.0000                  0.0000
cho  alt                   0.5738            0.0267           0.3217            0.0099             0.0678               0.0301                 0.0072                0.0264                 0.0054                  0.0156
     dw                    0.5733            0.0270           0.3219            0.0095             0.0684               0.0244                 0.0052                0.0209                 0.0034                  0.0122
     e2e_lam0.1            0.5586            0.0221           0.3304            0.0076             0.0813               0.0336                 0.0071                0.0302                 0.0026                  0.0139
     m1_predictor          0.5697            0.0284           0.3205            0.0090             0.0724               0.0000                 0.0000                0.0000                 0.0000                  0.0000
ltm  alt                   0.5364            0.0922           0.3212            0.0004             0.0498               0.0314                 0.0182                0.0272                 0.0003                  0.0137
     dw                    0.5393            0.0893           0.3217            0.0004             0.0493               0.0244                 0.0150                0.0200                 0.0002                  0.0093
     e2e_lam0.1            0.5322            0.0911           0.3233            0.0003             0.0531               0.0297                 0.0154                0.0286                 0.0002                  0.0080
     m1_predictor          0.5398            0.0929           0.3186            0.0004             0.0483               0.0000                 0.0000                0.0000                 0.0000                  0.0000

Recall per true class (argmax of the calibrated output; full matrices in diagnostics/confusion_matrices.csv):

true               PING_PONG  SUCCESS  TOO_EARLY  TOO_LATE  WRONG_CELL
mech method                                                           
a3   alt               0.000    0.851      0.180     0.683       0.235
     dw                0.000    0.849      0.169     0.690       0.224
     e2e_lam0.1        0.000    0.839      0.202     0.688       0.288
     m1_predictor      0.000    0.843      0.178     0.689       0.271
cho  alt               0.000    0.868      0.000     0.685       0.002
     dw                0.000    0.864      0.000     0.692       0.001
     e2e_lam0.1        0.000    0.851      0.000     0.706       0.010
     m1_predictor      0.000    0.866      0.000     0.683       0.002
ltm  alt               0.001    0.834      0.000     0.640       0.000
     dw                0.001    0.831      0.000     0.648       0.000
     e2e_lam0.1        0.009    0.830      0.000     0.649       0.000
     m1_predictor      0.000    0.841      0.000     0.633       0.000

Decisions where DW and the reference choose differently (DW agent's episodes, LTM at [120.0] km/h; the reference's choice evaluated on the same situation with its own probabilities; only DW's outcome is observed): 7467 decisions, differ on 86.6 %. DW outcome with a failure: 17.1 % where they differ vs 16.7 % where they agree.

   scenario  ue  t_s                 dw_action                ref_action  p_dw_TOO_LATE  p_m1_TOO_LATE  p_dw_PING_PONG  p_m1_PING_PONG          dw_outcomes
v120_isd150  48 2.04  {'offset': 2, 'ttt': -1} {'offset': -1, 'ttt': -1}          0.502          0.529           0.065           0.060              SUCCESS
v120_isd150  24 2.04  {'offset': 2, 'ttt': -1} {'offset': -1, 'ttt': -1}          0.702          0.610           0.030           0.054           WRONG_CELL
v120_isd150  40 2.12  {'offset': 2, 'ttt': -1}  {'offset': 1, 'ttt': -1}          0.285          0.284           0.099           0.120              SUCCESS
v120_isd150  20 2.04  {'offset': 2, 'ttt': -1}   {'offset': 1, 'ttt': 0}          0.500          0.532           0.066           0.052              SUCCESS
v120_isd150  47 2.04  {'offset': 2, 'ttt': -1} {'offset': -1, 'ttt': -1}          0.471          0.475           0.048           0.044 FAILURE_REEST_TARGET
v120_isd150  46 2.04  {'offset': 2, 'ttt': -1} {'offset': -2, 'ttt': -1}          0.533          0.530           0.027           0.021              SUCCESS
v120_isd150  14 2.70  {'offset': 2, 'ttt': -1} {'offset': -2, 'ttt': -1}          0.589          0.566           0.019           0.024              SUCCESS
v120_isd150  29 2.54  {'offset': 2, 'ttt': -1} {'offset': -2, 'ttt': -1}          0.428          0.419           0.069           0.068           WRONG_CELL
v120_isd150  48 2.64 {'offset': -1, 'ttt': -1}   {'offset': 1, 'ttt': 0}          0.316          0.305           0.058           0.065              SUCCESS
v120_isd150  44 2.04  {'offset': 2, 'ttt': -1} {'offset': -1, 'ttt': -1}          0.950          0.926           0.006           0.010             TOO_LATE
v120_isd150  26 2.98  {'offset': 2, 'ttt': -1} {'offset': -1, 'ttt': -1}          0.339          0.319           0.060           0.082              SUCCESS
v120_isd150   4 2.58  {'offset': 2, 'ttt': -1} {'offset': -2, 'ttt': -1}          0.548          0.518           0.039           0.032              SUCCESS

Training stability (rounds 16-20; non-finite losses: 0):

                                             loss        train_cost pred_grad_norm        alt_pred_loss        ce_loss       
                                             mean    max       mean           mean    max          mean    max    mean    max
family                                                                                                                       
joint/alt/a3                                2.960  3.195     21.994            NaN    NaN         0.527  0.572     NaN    NaN
joint/alt/cho                               0.794  0.982     15.048            NaN    NaN         0.609  0.663     NaN    NaN
joint/alt/ltm                               1.155  1.280     22.095            NaN    NaN         0.617  0.670     NaN    NaN
joint/dw/a3                                 2.965  3.224     22.518            NaN    NaN           NaN    NaN     NaN    NaN
joint/dw/cho                                0.802  1.010     15.694            NaN    NaN           NaN    NaN     NaN    NaN
joint/dw/ltm                                1.165  1.322     22.160            NaN    NaN           NaN    NaN     NaN    NaN
joint/e2e_lam0.1/a3                         2.952  3.236     21.427          0.944  1.430           NaN    NaN   0.644  0.647
joint/e2e_lam0.1/cho                        0.814  1.029     15.683          1.144  1.900           NaN    NaN   0.690  0.694
joint/e2e_lam0.1/ltm                        1.169  1.357     21.382          1.470  2.301           NaN    NaN   0.818  0.822
joint/e2e_lam0.3/ltm                        1.189  1.297     24.457          1.563  2.337           NaN    NaN   0.810  0.816
joint/e2e_lam1/ltm                          1.178  1.295     22.656          1.625  2.243           NaN    NaN   0.797  0.811
joint/e2e_lam3/ltm                          1.175  1.304     24.283          2.345  2.902           NaN    NaN   0.784  0.807
joint/two_stage_shield_train/ltm            1.226  1.322     23.219            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/ablations/e2e_cw/ltm                1.178  1.284     24.826          1.710  2.434           NaN    NaN   1.140  1.249
m4/runs/ablations/e2e_head/ltm              1.197  1.366     23.827          1.084  1.650           NaN    NaN   0.823  0.824
m4/runs/ablations/e2e_lr0.01/ltm            1.182  1.296     22.705          1.386  1.905           NaN    NaN   0.822  0.823
m4/runs/ablations/e2e_lr1/ltm               1.189  1.300     24.545          1.846  3.120           NaN    NaN   0.823  0.826
m4/runs/ablations/ref_nodistill/ltm         1.186  1.358     23.271            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/cost/dwcm_tl10/ltm                  1.918  2.867     45.800            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/cost/dwcm_tl3/ltm                   0.885  1.160     15.490            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/cost/dwcm_tl5/ltm                   1.210  1.321     24.421            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/cost/ref_tl10/ltm                   1.788  2.302     39.455            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/cost/ref_tl3/ltm                    0.882  1.187     14.390            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/generalization/density/dw/a3        2.779  2.958     23.886            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/generalization/density/ref/a3       2.843  3.059     25.184            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/generalization/unseen_speed/dw/a3   1.982  2.104     14.315            NaN    NaN           NaN    NaN     NaN    NaN
m4/runs/generalization/unseen_speed/ref/a3  1.989  2.126     12.941            NaN    NaN           NaN    NaN     NaN    NaN
two_stage/ref/a3                            2.974  3.212     21.543            NaN    NaN           NaN    NaN     NaN    NaN
two_stage/ref/cho                           0.809  1.031     15.774            NaN    NaN           NaN    NaN     NaN    NaN
two_stage/ref/ltm                           1.142  1.259     21.675            NaN    NaN           NaN    NaN     NaN    NaN


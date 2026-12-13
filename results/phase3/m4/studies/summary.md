# Phase 3 M4: studies

## Gamma and predictor study (A3; dqn_pred = gamma 0.9, XGBoost predictor; training seeds 0-2)

Mean of per-scenario means ± CI (combined per-scenario standard errors).

controller_group  n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default 16            8                 25.312                     0.781           4.091              0.139                 0.412                    0.047        0.137           0.005
       bayes_opt 16            8                 22.193                     1.052           3.324              0.143                 0.944                    0.189        0.179           0.009
        dqn_pred 48            8                 22.922                     0.416           3.694              0.116                 0.671                    0.089        0.157           0.006
        gamma0.0 48            8                 40.773                     0.697           8.054              0.166                 0.028                    0.012        0.025           0.004
        gamma0.5 48            8                 23.137                     0.392           3.796              0.093                 0.602                    0.056        0.152           0.004
       gamma0.99 48            8                 26.320                     1.742           4.551              0.429                 0.674                    0.119        0.140           0.011
      pred_torch 48            8                 23.083                     0.434           3.755              0.143                 0.642                    0.084        0.153           0.006

Total cost per speed:

speed_kmh         3.0    30.0   60.0   120.0
controller_group                            
bayes_opt          0.00   9.47  26.15  53.15
default            0.09  13.02  29.48  58.65
dqn_pred           0.36  10.68  27.11  53.54
gamma0.0           4.35  30.20  48.20  80.33
gamma0.5           0.19  10.63  27.36  54.36
gamma0.99          0.38  10.20  27.54  67.16
pred_torch         0.32   9.96  27.08  54.97

Paired on common episodes (dqn_pred minus other; negative = dqn_pred better):

        vs  n_episodes  dqn_pred_minus_other    ci  other_mean  dqn_pred_mean
  gamma0.0          16               -17.850 5.238      40.773         22.922
 gamma0.99          16                -3.398 3.457      26.320         22.922
   default          16                -2.390 1.096      25.312         22.922
  gamma0.5          16                -0.215 0.278      23.137         22.922
pred_torch          16                -0.161 0.560      23.083         22.922
 bayes_opt          16                 0.730 0.342      22.193         22.922

## Generalisation gen_unseen_speed (A3, held-out scenarios ['v120_isd150', 'v120_isd100']; dqn_pred trained on all scenarios)

Mean of per-scenario means ± CI (combined per-scenario standard errors).

controller_group  n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default 10            2                 57.438                     1.436           9.083              0.292                 0.720                    0.127        0.201           0.009
   oracle_static 10            2                 52.359                     1.780           7.835              0.286                 1.397                    0.339        0.258           0.018
       bayes_opt 10            2                 52.334                     1.250           8.083              0.259                 1.147                    0.265        0.243           0.014
             mro 10            2                 55.895                     1.978           7.862              0.257                 1.752                    0.251        0.268           0.012
  predictor_rule 10            2                 54.609                     1.597           7.782              0.276                 1.965                    0.355        0.281           0.015
        dqn_pred 50            2                 52.861                     0.642           8.505              0.164                 0.907                    0.081        0.224           0.005
      dqn_nopred 50            2                 55.580                     1.122           9.440              0.324                 0.625                    0.164        0.189           0.013
gen_unseen_speed 30            2                 63.817                     4.364          11.720              1.088                 0.246                    0.075        0.126           0.025

Total cost per speed:

speed_kmh         120.0
controller_group       
bayes_opt         52.33
default           57.44
dqn_nopred        55.58
dqn_pred          52.86
gen_unseen_speed  63.82
mro               55.89
oracle_static     52.36
predictor_rule    54.61

Paired on common episodes (gen_unseen_speed minus other; negative = gen_unseen_speed better):

            vs  n_episodes  gen_unseen_speed_minus_other    ci  other_mean  gen_unseen_speed_mean
       default          10                         6.379 1.563      57.438                 63.817
           mro          10                         7.923 3.923      55.895                 63.817
    dqn_nopred          10                         8.237 1.220      55.580                 63.817
predictor_rule          10                         9.208 3.956      54.609                 63.817
      dqn_pred          10                        10.956 2.289      52.861                 63.817
 oracle_static          10                        11.458 2.398      52.359                 63.817
     bayes_opt          10                        11.484 2.623      52.334                 63.817

## Generalisation gen_density (A3, held-out scenarios ['v3_isd100', 'v30_isd100', 'v60_isd100', 'v120_isd100']; dqn_pred trained on all scenarios)

Mean of per-scenario means ± CI (combined per-scenario standard errors).

controller_group   n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default  20            4                 25.932                     1.000           4.433              0.199                 0.292                    0.052        0.136           0.004
   oracle_static  20            4                 22.461                     1.145           3.319              0.186                 0.997                    0.154        0.196           0.008
       bayes_opt  20            4                 22.406                     1.015           3.401              0.182                 0.895                    0.121        0.190           0.007
             mro  20            4                 24.159                     1.066           3.716              0.172                 0.772                    0.089        0.173           0.006
  predictor_rule  20            4                 24.054                     0.945           3.738              0.195                 0.855                    0.122        0.176           0.007
        dqn_pred 100            4                 23.184                     0.441           3.823              0.095                 0.616                    0.050        0.165           0.004
      dqn_nopred 100            4                 24.233                     0.611           4.136              0.160                 0.530                    0.062        0.153           0.006
     gen_density  60            4                 25.117                     0.557           4.449              0.121                 0.307                    0.045        0.135           0.004

Total cost per speed:

speed_kmh         3.0    30.0   60.0   120.0
controller_group                            
bayes_opt          0.04   8.25  26.46  54.87
default            0.11  12.33  29.90  61.39
dqn_nopred         0.20   9.69  27.14  59.90
dqn_pred           0.32   9.79  26.96  55.67
gen_density        0.60  10.75  28.06  61.07
mro                0.11  11.47  28.49  56.57
oracle_static      0.09   8.25  26.46  55.04
predictor_rule     0.11  12.00  28.76  55.34

Paired on common episodes (gen_density minus other; negative = gen_density better):

            vs  n_episodes  gen_density_minus_other    ci  other_mean  gen_density_mean
       default          20                   -0.814 0.566      25.932            25.117
    dqn_nopred          20                    0.884 0.239      24.233            25.117
           mro          20                    0.958 1.040      24.159            25.117
predictor_rule          20                    1.064 1.400      24.054            25.117
      dqn_pred          20                    1.933 1.010      23.184            25.117
 oracle_static          20                    2.656 1.057      22.461            25.117
     bayes_opt          20                    2.712 1.128      22.406            25.117

## Transfer A3 -> LTM (zero-shot; and fine-tuned 5 rounds; dqn_pred = trained on LTM for 20 rounds)

Mean of per-scenario means ± CI (combined per-scenario standard errors).

controller_group  n  n_scenarios  total_cost_per_ue_min  total_cost_per_ue_min_ci  rlf_per_ue_min  rlf_per_ue_min_ci  ping_pong_per_ue_min  ping_pong_per_ue_min_ci  ho_per_ue_s  ho_per_ue_s_ci
         default 16            8                 27.162                     0.896           4.699              0.133                 0.772                    0.098        0.133           0.005
       bayes_opt 16            8                 21.961                     0.534           3.803              0.072                 0.716                    0.111        0.151           0.007
             mro 16            8                 27.679                     0.759           4.629              0.135                 1.093                    0.175        0.142           0.006
        dqn_pred 80            8                 22.602                     0.236           3.901              0.036                 0.744                    0.048        0.149           0.002
     zeroshot_a3 80            8                 30.160                     1.229           3.745              0.040                 4.299                    0.575        0.227           0.011
     transfer_ft 48            8                 23.135                     0.687           4.054              0.144                 0.716                    0.077        0.145           0.005

Total cost per speed:

speed_kmh         3.0    30.0   60.0   120.0
controller_group                            
bayes_opt          0.07   8.52  25.12  54.14
default            0.14  13.74  31.11  63.66
dqn_pred           0.26   9.36  25.47  55.32
mro                0.14  13.99  32.02  64.57
transfer_ft        0.25   9.44  25.52  57.33
zeroshot_a3       11.12  18.34  31.72  59.46

Paired on common episodes (dqn_pred minus other; negative = dqn_pred better):

         vs  n_episodes  dqn_pred_minus_other    ci  other_mean  dqn_pred_mean
zeroshot_a3          16                -7.558 1.784      30.160         22.602
        mro          16                -5.078 1.950      27.679         22.602
    default          16                -4.560 1.770      27.162         22.602
transfer_ft          16                -0.533 0.637      23.135         22.602
  bayes_opt          16                 0.641 0.370      21.961         22.602

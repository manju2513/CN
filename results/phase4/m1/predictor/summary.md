# Phase 4 M1: PyTorch predictor vs the reference XGBoost (test split, 5 seeds)

Version: sim_v2 corrected (handover.command_delivery = bler_curve = sim_v2/config/corrected.yaml); phase2_v2 (config/phase2_v2.yaml; datasets in sim_v2/results_v2).

Mean ± 95 % CI over seeds. Classification metrics and PR-AUC on uncalibrated probabilities (Phase 2 procedure); ECE after calibration fitted on validation.

| model | macro_f1 | pr_auc_SUCCESS | pr_auc_PING_PONG | pr_auc_TOO_LATE | pr_auc_TOO_EARLY | pr_auc_WRONG_CELL | macro_pr_auc | ece_cal | ece_temp | nll_temp | cost_bayes_cal | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb_reference | 0.344 ± 0.004 | 0.826 ± 0.002 | 0.210 ± 0.006 | 0.719 ± 0.004 | 0.195 ± 0.005 | 0.224 ± 0.002 | 0.435 ± 0.002 | 0.011 ± 0.003 | 0.010 ± 0.003 | 0.799 ± 0.003 | 0.539 ± 0.002 | 0.685 ± 0.002 |
| mlp_distill | 0.351 ± 0.008 | 0.828 ± 0.001 | 0.213 ± 0.009 | 0.726 ± 0.001 | 0.197 ± 0.013 | 0.233 ± 0.003 | 0.440 ± 0.002 | 0.008 ± 0.002 | 0.009 ± 0.002 | 0.792 ± 0.002 | 0.538 ± 0.002 | 0.687 ± 0.001 |
| mlp_nodistill | 0.353 ± 0.005 | 0.825 ± 0.001 | 0.207 ± 0.008 | 0.722 ± 0.003 | 0.188 ± 0.014 | 0.232 ± 0.004 | 0.435 ± 0.002 | 0.009 ± 0.001 | 0.011 ± 0.002 | 0.797 ± 0.002 | 0.541 ± 0.002 | 0.686 ± 0.001 |

## Acceptance (rule: mean_not_below_ci; ECE (temperature) <= 0.02)

- **mlp_distill: PASS**; macro_f1 ok, pr_auc_SUCCESS ok, pr_auc_PING_PONG ok, pr_auc_TOO_LATE ok, pr_auc_TOO_EARLY ok, pr_auc_WRONG_CELL ok, ece_temp <= 0.02 ok
- **mlp_nodistill: FAIL**; macro_f1 ok, pr_auc_SUCCESS ok, pr_auc_PING_PONG ok, pr_auc_TOO_LATE ok, pr_auc_TOO_EARLY FAIL, pr_auc_WRONG_CELL ok, ece_temp <= 0.02 ok

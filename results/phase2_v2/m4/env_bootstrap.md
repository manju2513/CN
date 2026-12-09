# Task A: confidence intervals over test environments (cluster bootstrap)

Test split: 26125 attempts from 42 environments (simulator seeds). 2000 resamples of the environments with replacement; in each, every model's metric is averaged over its 5 training seeds. Interval = 95 % percentile interval. 'Seed CI' is the ± half-width of the existing table (training repetitions on the fixed test set), shown for comparison. Macro-F1 and PR-AUC: uncalibrated outputs; cost: cost-optimal decision on calibrated probabilities (as in comparison_table.md).

| Model | macro-F1 | env interval | seed CI | macro PR-AUC | env interval | seed CI | cost | env interval | seed CI |
|---|---|---|---|---|---|---|---|---|---|
| Snapshot XGBoost (Sun et al. replica) | 0.365 | 0.343–0.387 | ± 0.002 | 0.401 | 0.378–0.426 | ± 0.003 | 0.555 | 0.518–0.589 | ± 0.002 |
| History-feature XGBoost, class weights (M4 final) | 0.391 | 0.368–0.414 | ± 0.003 | 0.417 | 0.392–0.440 | ± 0.004 | 0.548 | 0.511–0.583 | ± 0.002 |
| History-feature XGBoost, no re-balancing (M2 features) | 0.344 | 0.315–0.368 | ± 0.009 | 0.433 | 0.405–0.458 | ± 0.003 | 0.547 | 0.509–0.583 | ± 0.003 |
| History-feature XGBoost, no re-balancing (shipped) | 0.344 | 0.314–0.368 | ± 0.004 | 0.435 | 0.406–0.460 | ± 0.002 | 0.539 | 0.502–0.573 | ± 0.002 |
| History-feature XGBoost, class weights + LTM attempt origin | 0.391 | 0.367–0.414 | ± 0.003 | 0.417 | 0.392–0.439 | ± 0.003 | 0.546 | 0.509–0.581 | ± 0.003 |
| History-feature XGBoost, no re-balancing + LTM attempt origin | 0.344 | 0.314–0.370 | ± 0.004 | 0.436 | 0.406–0.461 | ± 0.003 | 0.539 | 0.503–0.574 | ± 0.002 |
| History-feature XGBoost, SMOTE | 0.390 | 0.368–0.408 | ± 0.003 | 0.402 | 0.380–0.421 | ± 0.002 | 0.561 | 0.521–0.598 | ± 0.002 |
| GRU | 0.357 | 0.335–0.374 | ± 0.005 | 0.411 | 0.384–0.435 | ± 0.008 | 0.549 | 0.514–0.583 | ± 0.005 |
| LSTM | 0.357 | 0.335–0.374 | ± 0.005 | 0.408 | 0.381–0.431 | ± 0.007 | 0.549 | 0.514–0.581 | ± 0.005 |
| TCN | 0.358 | 0.337–0.375 | ± 0.005 | 0.407 | 0.381–0.430 | ± 0.006 | 0.548 | 0.512–0.582 | ± 0.004 |
| Transformer | 0.357 | 0.336–0.375 | ± 0.005 | 0.410 | 0.383–0.433 | ± 0.008 | 0.551 | 0.514–0.585 | ± 0.007 |
| GRU, focal loss | 0.364 | 0.327–0.393 | ± 0.010 | 0.430 | 0.401–0.457 | ± 0.004 | 0.548 | 0.512–0.582 | ± 0.002 |

## Paired differences (same resampled environments)

Δ = model a − model b. For cost, a negative Δ means a is cheaper. 'a better' = share of resamples in which a is better.

| a | b | metric | Δ | interval | a better |
|---|---|---|---|---|---|
| history_xgb | snapshot_xgb | macro_f1 | +0.0260 | +0.0201 to +0.0316 | 100.0 % |
| history_xgb | snapshot_xgb | macro_pr_auc | +0.0161 | +0.0075 to +0.0238 | 100.0 % |
| history_xgb | snapshot_xgb | cost_bayes | -0.0067 | -0.0120 to -0.0011 | 99.0 % |
| history_xgb | gru | macro_f1 | +0.0346 | +0.0261 to +0.0461 | 100.0 % |
| history_xgb | gru | macro_pr_auc | +0.0063 | -0.0015 to +0.0147 | 94.7 % |
| history_xgb | gru | cost_bayes | -0.0015 | -0.0069 to +0.0042 | 70.2 % |
| history_xgb_unweighted | history_xgb | macro_f1 | -0.0468 | -0.0628 to -0.0322 | 0.0 % |
| history_xgb_unweighted | history_xgb | macro_pr_auc | +0.0160 | +0.0111 to +0.0202 | 100.0 % |
| history_xgb_unweighted | history_xgb | cost_bayes | -0.0012 | -0.0050 to +0.0028 | 73.3 % |
| gru | snapshot_xgb | macro_f1 | -0.0086 | -0.0174 to -0.0027 | 0.1 % |
| gru | snapshot_xgb | macro_pr_auc | +0.0097 | -0.0014 to +0.0191 | 95.5 % |
| gru | snapshot_xgb | cost_bayes | -0.0052 | -0.0111 to -0.0001 | 97.7 % |
| history_xgb_full_unweighted | history_xgb | macro_f1 | -0.0476 | -0.0641 to -0.0333 | 0.0 % |
| history_xgb_full_unweighted | history_xgb | macro_pr_auc | +0.0177 | +0.0118 to +0.0230 | 100.0 % |
| history_xgb_full_unweighted | history_xgb | cost_bayes | -0.0092 | -0.0128 to -0.0058 | 100.0 % |
| history_xgb_full_unweighted | history_xgb_unweighted | macro_f1 | -0.0008 | -0.0060 to +0.0043 | 34.4 % |
| history_xgb_full_unweighted | history_xgb_unweighted | macro_pr_auc | +0.0016 | -0.0022 to +0.0049 | 82.1 % |
| history_xgb_full_unweighted | history_xgb_unweighted | cost_bayes | -0.0081 | -0.0114 to -0.0047 | 100.0 % |
| history_xgb_full_unweighted | snapshot_xgb | macro_f1 | -0.0216 | -0.0402 to -0.0056 | 0.1 % |
| history_xgb_full_unweighted | snapshot_xgb | macro_pr_auc | +0.0337 | +0.0229 to +0.0438 | 100.0 % |
| history_xgb_full_unweighted | snapshot_xgb | cost_bayes | -0.0159 | -0.0214 to -0.0104 | 100.0 % |
| history_xgb_origin | history_xgb | macro_f1 | -0.0004 | -0.0018 to +0.0010 | 28.9 % |
| history_xgb_origin | history_xgb | macro_pr_auc | -0.0003 | -0.0013 to +0.0007 | 29.5 % |
| history_xgb_origin | history_xgb | cost_bayes | -0.0017 | -0.0032 to -0.0001 | 98.1 % |
| history_xgb_origin_unweighted | history_xgb_full_unweighted | macro_f1 | +0.0005 | -0.0024 to +0.0034 | 64.1 % |
| history_xgb_origin_unweighted | history_xgb_full_unweighted | macro_pr_auc | +0.0006 | -0.0008 to +0.0016 | 79.7 % |
| history_xgb_origin_unweighted | history_xgb_full_unweighted | cost_bayes | +0.0006 | -0.0009 to +0.0020 | 20.5 % |

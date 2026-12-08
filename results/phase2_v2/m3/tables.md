## Main comparison (test; classification metrics from the uncalibrated argmax)

| Model | val macro-F1 | macro-F1 | balanced acc | macro PR-AUC | PP recall | TE recall | TL recall | WC recall | cost (argmax) | cost (calibrated, Bayes) | ECE raw → calibrated | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Snapshot XGBoost (Sun et al. features) | 0.369 | 0.365 ± 0.002 | 0.510 ± 0.003 | 0.401 ± 0.003 | 0.493 ± 0.006 | 0.559 ± 0.017 | 0.649 ± 0.009 | 0.404 ± 0.008 | 0.790 ± 0.007 | 0.555 ± 0.002 | 0.025 → 0.009 | nan |
| History-feature XGBoost **(best on val)** | 0.388 | 0.387 ± 0.001 | 0.498 ± 0.006 | 0.415 ± 0.005 | 0.458 ± 0.018 | 0.466 ± 0.022 | 0.673 ± 0.010 | 0.385 ± 0.012 | 0.767 ± 0.007 | 0.554 ± 0.003 | 0.055 → 0.013 | nan |
| GRU | 0.359 | 0.357 ± 0.005 | 0.530 ± 0.008 | 0.411 ± 0.008 | 0.570 ± 0.024 | 0.670 ± 0.071 | 0.610 ± 0.021 | 0.380 ± 0.041 | 0.831 ± 0.040 | 0.549 ± 0.005 | 0.034 → 0.009 | 3.77 |
| LSTM | 0.361 | 0.357 ± 0.005 | 0.528 ± 0.011 | 0.408 ± 0.007 | 0.570 ± 0.046 | 0.643 ± 0.060 | 0.612 ± 0.033 | 0.396 ± 0.030 | 0.829 ± 0.055 | 0.549 ± 0.005 | 0.034 → 0.010 | 1.18 |
| TCN | 0.363 | 0.358 ± 0.005 | 0.526 ± 0.005 | 0.407 ± 0.006 | 0.579 ± 0.035 | 0.643 ± 0.066 | 0.625 ± 0.045 | 0.359 ± 0.044 | 0.827 ± 0.046 | 0.548 ± 0.004 | 0.037 → 0.009 | 3.27 |
| Transformer | 0.361 | 0.357 ± 0.005 | 0.524 ± 0.009 | 0.410 ± 0.008 | 0.589 ± 0.038 | 0.617 ± 0.092 | 0.599 ± 0.050 | 0.390 ± 0.060 | 0.843 ± 0.047 | 0.551 ± 0.007 | 0.044 → 0.009 | 1.64 |

## Imbalance handling (test, uncalibrated argmax)

| Model | macro-F1 | balanced acc | macro PR-AUC | PP recall | TE recall | WC recall | NLL |
|---|---|---|---|---|---|---|---|
| GRU, focal loss | 0.364 ± 0.010 | 0.354 ± 0.010 | 0.430 ± 0.004 | 0.002 ± 0.002 | 0.171 ± 0.054 | 0.102 ± 0.013 | 0.857 ± 0.007 |
| History-feature XGBoost, no re-balancing | 0.344 ± 0.009 | 0.336 ± 0.006 | 0.433 ± 0.003 | 0.003 ± 0.002 | 0.084 ± 0.031 | 0.089 ± 0.004 | 0.804 ± 0.003 |
| History-feature XGBoost, SMOTE | 0.390 ± 0.003 | 0.481 ± 0.012 | 0.402 ± 0.002 | 0.299 ± 0.058 | 0.532 ± 0.032 | 0.298 ± 0.015 | 1.055 ± 0.021 |
| History-feature XGBoost | 0.387 ± 0.001 | 0.498 ± 0.006 | 0.415 ± 0.005 | 0.458 ± 0.018 | 0.466 ± 0.022 | 0.385 ± 0.012 | 1.084 ± 0.006 |

## Calibration (test; calibrators fitted on validation)

| Model | ECE raw | ECE temperature | ECE bias+temperature | NLL raw | NLL temperature | NLL bias+temperature |
|---|---|---|---|---|---|---|
| GRU, focal loss | 0.140 | 0.038 | 0.034 | 0.857 | 0.816 | 0.813 |
| GRU | 0.034 | 0.032 | 0.009 | 1.168 | 1.168 | 0.810 |
| LSTM | 0.034 | 0.036 | 0.010 | 1.171 | 1.171 | 0.812 |
| TCN | 0.037 | 0.034 | 0.009 | 1.156 | 1.156 | 0.811 |
| Transformer | 0.044 | 0.037 | 0.009 | 1.159 | 1.157 | 0.810 |
| History-feature XGBoost, no re-balancing | 0.015 | 0.008 | 0.010 | 0.804 | 0.804 | 0.804 |
| History-feature XGBoost, SMOTE | 0.106 | 0.030 | 0.017 | 1.055 | 0.998 | 0.828 |
| History-feature XGBoost | 0.055 | 0.041 | 0.013 | 1.084 | 1.057 | 0.818 |
| Snapshot XGBoost (Sun et al. features) | 0.025 | 0.049 | 0.009 | 1.120 | 1.110 | 0.823 |

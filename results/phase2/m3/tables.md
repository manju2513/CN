## Main comparison (test; classification metrics from the uncalibrated argmax)

| Model | val macro-F1 | macro-F1 | balanced acc | macro PR-AUC | PP recall | TE recall | TL recall | WC recall | cost (argmax) | cost (calibrated, Bayes) | ECE raw → calibrated | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Snapshot XGBoost (Sun et al. features) | 0.349 | 0.355 ± 0.002 | 0.489 ± 0.006 | 0.390 ± 0.002 | 0.482 ± 0.008 | 0.514 ± 0.035 | 0.613 ± 0.006 | 0.383 ± 0.017 | 0.904 ± 0.007 | 0.458 ± 0.001 | 0.040 → 0.010 | nan |
| History-feature XGBoost **(best on val)** | 0.370 | 0.378 ± 0.002 | 0.469 ± 0.002 | 0.400 ± 0.003 | 0.431 ± 0.015 | 0.363 ± 0.017 | 0.661 ± 0.006 | 0.363 ± 0.015 | 0.877 ± 0.008 | 0.456 ± 0.002 | 0.098 → 0.014 | nan |
| GRU | 0.341 | 0.346 ± 0.007 | 0.504 ± 0.011 | 0.390 ± 0.013 | 0.555 ± 0.040 | 0.589 ± 0.065 | 0.585 ± 0.026 | 0.370 ± 0.068 | 0.947 ± 0.059 | 0.467 ± 0.013 | 0.034 → 0.009 | 3.15 |
| LSTM | 0.338 | 0.343 ± 0.009 | 0.504 ± 0.019 | 0.388 ± 0.010 | 0.571 ± 0.061 | 0.573 ± 0.071 | 0.578 ± 0.045 | 0.392 ± 0.041 | 0.950 ± 0.082 | 0.462 ± 0.005 | 0.033 → 0.007 | 0.76 |
| TCN | 0.340 | 0.344 ± 0.005 | 0.491 ± 0.033 | 0.383 ± 0.018 | 0.570 ± 0.036 | 0.500 ± 0.231 | 0.603 ± 0.048 | 0.382 ± 0.072 | 0.933 ± 0.125 | 0.469 ± 0.014 | 0.034 → 0.007 | 2.27 |
| Transformer | 0.338 | 0.343 ± 0.012 | 0.496 ± 0.013 | 0.389 ± 0.006 | 0.569 ± 0.068 | 0.537 ± 0.151 | 0.609 ± 0.023 | 0.380 ± 0.055 | 0.902 ± 0.076 | 0.461 ± 0.002 | 0.031 → 0.010 | 0.98 |

## Imbalance handling (test, uncalibrated argmax)

| Model | macro-F1 | balanced acc | macro PR-AUC | PP recall | TE recall | WC recall | NLL |
|---|---|---|---|---|---|---|---|
| GRU, focal loss | 0.351 ± 0.015 | 0.340 ± 0.009 | 0.420 ± 0.007 | 0.015 ± 0.031 | 0.099 ± 0.046 | 0.077 ± 0.021 | 0.847 ± 0.010 |
| History-feature XGBoost, no re-balancing | 0.332 ± 0.004 | 0.327 ± 0.002 | 0.421 ± 0.002 | 0.005 ± 0.003 | 0.068 ± 0.013 | 0.052 ± 0.002 | 0.788 ± 0.001 |
| History-feature XGBoost, SMOTE | 0.382 ± 0.003 | 0.458 ± 0.012 | 0.394 ± 0.002 | 0.337 ± 0.073 | 0.418 ± 0.031 | 0.278 ± 0.021 | 1.066 ± 0.020 |
| History-feature XGBoost | 0.378 ± 0.002 | 0.469 ± 0.002 | 0.400 ± 0.003 | 0.431 ± 0.015 | 0.363 ± 0.017 | 0.363 ± 0.015 | 1.082 ± 0.010 |

## Calibration (test; calibrators fitted on validation)

| Model | ECE raw | ECE temperature | ECE bias+temperature | NLL raw | NLL temperature | NLL bias+temperature |
|---|---|---|---|---|---|---|
| GRU, focal loss | 0.147 | 0.045 | 0.035 | 0.847 | 0.800 | 0.797 |
| GRU | 0.034 | 0.024 | 0.009 | 1.198 | 1.197 | 0.799 |
| LSTM | 0.033 | 0.031 | 0.007 | 1.210 | 1.210 | 0.797 |
| TCN | 0.034 | 0.024 | 0.007 | 1.203 | 1.202 | 0.805 |
| Transformer | 0.031 | 0.029 | 0.010 | 1.202 | 1.202 | 0.802 |
| History-feature XGBoost, no re-balancing | 0.012 | 0.007 | 0.008 | 0.788 | 0.788 | 0.788 |
| History-feature XGBoost, SMOTE | 0.129 | 0.023 | 0.013 | 1.066 | 0.990 | 0.807 |
| History-feature XGBoost | 0.098 | 0.029 | 0.014 | 1.082 | 1.035 | 0.801 |
| Snapshot XGBoost (Sun et al. features) | 0.040 | 0.040 | 0.010 | 1.128 | 1.116 | 0.807 |

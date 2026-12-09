# Task B: early warning before T310 starts (test split)

Original = threshold maximising F1 on all validation snapshots (taskb/tables.md). A = same models, threshold maximising F1 on pre-T310 validation snapshots. B = XGBoost trained, early-stopped and calibrated on pre-T310 snapshots only, threshold as in A. One threshold is applied to every snapshot, so no T310 state is needed at run time. Mean ± 95 % CI over 5 seeds.

## Pre-T310 snapshots (the actionable case)

| H (s) | model | variant | prevalence | PR-AUC | precision | recall | F1 | alarm rate |
|---|---|---|---|---|---|---|---|---|
| 0.5 | Snapshot XGBoost | original | 0.0011 | 0.029 ± 0.002 | 0.150 ± 0.278 | 0.004 ± 0.007 | 0.008 ± 0.013 | – |
| 0.5 | Snapshot XGBoost | existing model, pre-T310 threshold | 0.0011 | 0.029 ± 0.002 | 0.035 ± 0.006 | 0.134 ± 0.088 | 0.054 ± 0.013 | 0.004 ± 0.003 |
| 0.5 | Snapshot XGBoost | trained on pre-T310 | 0.0011 | 0.030 ± 0.004 | 0.042 ± 0.004 | 0.148 ± 0.096 | 0.063 ± 0.012 | 0.004 ± 0.002 |
| 0.5 | History-feature XGBoost | original | 0.0011 | 0.028 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – |
| 0.5 | History-feature XGBoost | existing model, pre-T310 threshold | 0.0011 | 0.028 ± 0.002 | 0.042 ± 0.012 | 0.190 ± 0.200 | 0.061 ± 0.003 | 0.006 ± 0.007 |
| 0.5 | History-feature XGBoost | trained on pre-T310 | 0.0011 | 0.030 ± 0.006 | 0.039 ± 0.012 | 0.120 ± 0.077 | 0.055 ± 0.024 | 0.003 ± 0.002 |
| 0.5 | GRU | original | 0.0011 | 0.033 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – |
| 0.5 | GRU | existing model, pre-T310 threshold | 0.0011 | 0.033 ± 0.002 | 0.050 ± 0.009 | 0.177 ± 0.076 | 0.076 ± 0.014 | 0.004 ± 0.002 |
| 1 | Snapshot XGBoost | original | 0.0046 | 0.045 ± 0.001 | 0.065 ± 0.020 | 0.020 ± 0.010 | 0.030 ± 0.014 | – |
| 1 | Snapshot XGBoost | existing model, pre-T310 threshold | 0.0046 | 0.045 ± 0.001 | 0.054 ± 0.005 | 0.269 ± 0.145 | 0.088 ± 0.005 | 0.024 ± 0.015 |
| 1 | Snapshot XGBoost | trained on pre-T310 | 0.0046 | 0.051 ± 0.002 | 0.069 ± 0.011 | 0.170 ± 0.071 | 0.095 ± 0.005 | 0.012 ± 0.007 |
| 1 | History-feature XGBoost | original | 0.0046 | 0.048 ± 0.001 | 0.074 ± 0.016 | 0.019 ± 0.006 | 0.030 ± 0.009 | – |
| 1 | History-feature XGBoost | existing model, pre-T310 threshold | 0.0046 | 0.048 ± 0.001 | 0.056 ± 0.009 | 0.291 ± 0.141 | 0.091 ± 0.005 | 0.025 ± 0.016 |
| 1 | History-feature XGBoost | trained on pre-T310 | 0.0046 | 0.056 ± 0.005 | 0.079 ± 0.022 | 0.215 ± 0.138 | 0.107 ± 0.011 | 0.014 ± 0.013 |
| 1 | GRU | original | 0.0046 | 0.051 ± 0.003 | 0.109 ± 0.028 | 0.012 ± 0.005 | 0.021 ± 0.009 | – |
| 1 | GRU | existing model, pre-T310 threshold | 0.0046 | 0.051 ± 0.003 | 0.065 ± 0.009 | 0.257 ± 0.130 | 0.101 ± 0.003 | 0.019 ± 0.012 |
| 2 | Snapshot XGBoost | original | 0.0809 | 0.337 ± 0.003 | 0.401 ± 0.010 | 0.300 ± 0.043 | 0.342 ± 0.025 | – |
| 2 | Snapshot XGBoost | existing model, pre-T310 threshold | 0.0809 | 0.337 ± 0.003 | 0.317 ± 0.020 | 0.569 ± 0.061 | 0.406 ± 0.002 | 0.146 ± 0.024 |
| 2 | Snapshot XGBoost | trained on pre-T310 | 0.0809 | 0.337 ± 0.003 | 0.320 ± 0.009 | 0.568 ± 0.026 | 0.409 ± 0.002 | 0.144 ± 0.010 |
| 2 | History-feature XGBoost | original | 0.0809 | 0.361 ± 0.005 | 0.419 ± 0.009 | 0.359 ± 0.022 | 0.386 ± 0.010 | – |
| 2 | History-feature XGBoost | existing model, pre-T310 threshold | 0.0809 | 0.361 ± 0.005 | 0.339 ± 0.019 | 0.577 ± 0.050 | 0.426 ± 0.004 | 0.138 ± 0.019 |
| 2 | History-feature XGBoost | trained on pre-T310 | 0.0809 | 0.365 ± 0.002 | 0.342 ± 0.020 | 0.571 ± 0.060 | 0.427 ± 0.003 | 0.136 ± 0.022 |
| 2 | GRU | original | 0.0809 | 0.347 ± 0.006 | 0.419 ± 0.018 | 0.303 ± 0.056 | 0.349 ± 0.035 | – |
| 2 | GRU | existing model, pre-T310 threshold | 0.0809 | 0.347 ± 0.006 | 0.326 ± 0.013 | 0.556 ± 0.047 | 0.411 ± 0.004 | 0.138 ± 0.018 |

## All snapshots at the same threshold (what the alarm costs overall)

| H (s) | model | variant | prevalence | PR-AUC | precision | recall | F1 | alarm rate |
|---|---|---|---|---|---|---|---|---|
| 0.5 | Snapshot XGBoost | original | 0.0424 | 0.835 ± 0.001 | 0.738 ± 0.019 | 0.788 ± 0.017 | 0.762 ± 0.004 | – |
| 0.5 | Snapshot XGBoost | existing model, pre-T310 threshold | 0.0424 | 0.835 ± 0.001 | 0.429 ± 0.051 | 0.959 ± 0.012 | 0.591 ± 0.047 | 0.096 ± 0.013 |
| 0.5 | Snapshot XGBoost | trained on pre-T310 | 0.0424 | 0.297 ± 0.016 | 0.323 ± 0.038 | 0.238 ± 0.059 | 0.270 ± 0.034 | 0.032 ± 0.011 |
| 0.5 | History-feature XGBoost | original | 0.0424 | 0.903 ± 0.001 | 0.830 ± 0.012 | 0.823 ± 0.009 | 0.826 ± 0.002 | – |
| 0.5 | History-feature XGBoost | existing model, pre-T310 threshold | 0.0424 | 0.903 ± 0.001 | 0.518 ± 0.134 | 0.946 ± 0.028 | 0.663 ± 0.111 | 0.081 ± 0.026 |
| 0.5 | History-feature XGBoost | trained on pre-T310 | 0.0424 | 0.301 ± 0.031 | 0.377 ± 0.045 | 0.176 ± 0.149 | 0.217 ± 0.140 | 0.020 ± 0.018 |
| 0.5 | GRU | original | 0.0424 | 0.925 ± 0.002 | 0.865 ± 0.021 | 0.856 ± 0.015 | 0.860 ± 0.005 | – |
| 0.5 | GRU | existing model, pre-T310 threshold | 0.0424 | 0.925 ± 0.002 | 0.559 ± 0.084 | 0.949 ± 0.015 | 0.701 ± 0.064 | 0.073 ± 0.013 |
| 1 | Snapshot XGBoost | original | 0.0851 | 0.872 ± 0.001 | 0.756 ± 0.010 | 0.827 ± 0.016 | 0.790 ± 0.002 | – |
| 1 | Snapshot XGBoost | existing model, pre-T310 threshold | 0.0851 | 0.872 ± 0.001 | 0.557 ± 0.056 | 0.954 ± 0.016 | 0.702 ± 0.041 | 0.147 ± 0.017 |
| 1 | Snapshot XGBoost | trained on pre-T310 | 0.0851 | 0.539 ± 0.013 | 0.545 ± 0.034 | 0.404 ± 0.070 | 0.460 ± 0.035 | 0.064 ± 0.015 |
| 1 | History-feature XGBoost | original | 0.0851 | 0.877 ± 0.001 | 0.755 ± 0.009 | 0.831 ± 0.012 | 0.791 ± 0.001 | – |
| 1 | History-feature XGBoost | existing model, pre-T310 threshold | 0.0851 | 0.877 ± 0.001 | 0.549 ± 0.056 | 0.957 ± 0.016 | 0.697 ± 0.041 | 0.149 ± 0.018 |
| 1 | History-feature XGBoost | trained on pre-T310 | 0.0851 | 0.538 ± 0.062 | 0.564 ± 0.044 | 0.413 ± 0.307 | 0.441 ± 0.189 | 0.063 ± 0.050 |
| 1 | GRU | original | 0.0851 | 0.882 ± 0.001 | 0.753 ± 0.013 | 0.848 ± 0.016 | 0.797 ± 0.001 | – |
| 1 | GRU | existing model, pre-T310 threshold | 0.0851 | 0.882 ± 0.001 | 0.569 ± 0.045 | 0.956 ± 0.013 | 0.712 ± 0.033 | 0.144 ± 0.014 |
| 2 | Snapshot XGBoost | original | 0.1607 | 0.737 ± 0.001 | 0.623 ± 0.018 | 0.678 ± 0.023 | 0.649 ± 0.002 | – |
| 2 | Snapshot XGBoost | existing model, pre-T310 threshold | 0.1607 | 0.737 ± 0.001 | 0.507 ± 0.026 | 0.808 ± 0.028 | 0.622 ± 0.011 | 0.257 ± 0.022 |
| 2 | Snapshot XGBoost | trained on pre-T310 | 0.1607 | 0.638 ± 0.008 | 0.510 ± 0.012 | 0.804 ± 0.013 | 0.625 ± 0.005 | 0.253 ± 0.010 |
| 2 | History-feature XGBoost | original | 0.1607 | 0.747 ± 0.001 | 0.621 ± 0.010 | 0.704 ± 0.012 | 0.660 ± 0.002 | – |
| 2 | History-feature XGBoost | existing model, pre-T310 threshold | 0.1607 | 0.747 ± 0.001 | 0.524 ± 0.023 | 0.811 ± 0.023 | 0.636 ± 0.010 | 0.249 ± 0.018 |
| 2 | History-feature XGBoost | trained on pre-T310 | 0.1607 | 0.668 ± 0.012 | 0.527 ± 0.025 | 0.798 ± 0.029 | 0.634 ± 0.009 | 0.244 ± 0.020 |
| 2 | GRU | original | 0.1607 | 0.744 ± 0.002 | 0.639 ± 0.024 | 0.672 ± 0.027 | 0.655 ± 0.003 | – |
| 2 | GRU | existing model, pre-T310 threshold | 0.1607 | 0.744 ± 0.002 | 0.520 ± 0.019 | 0.798 ± 0.022 | 0.630 ± 0.008 | 0.247 ± 0.016 |

## Recall on pre-T310 snapshots by time to failure (H = 2 s, history XGBoost)

| time to failure (s) | existing model, pre-T310 threshold | trained on pre-T310 | n |
|---|---|---|---|
| 0-0.5 | 0.893 | 0.878 | 103 |
| 0.5-1.0 | 0.750 | 0.735 | 344 |
| 1.0-1.5 | 0.695 | 0.690 | 3905 |
| 1.5-2.0 | 0.409 | 0.404 | 3314 |

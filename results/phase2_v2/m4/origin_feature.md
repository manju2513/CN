# Task A: LTM attempt origin as an input (test split)

ctx__ltm_kept = 1 for attempts opened automatically after an LTM switch (known at the decision). History-feature XGBoost on the full feature set, same hyper-parameters, 5 seeds, mean ± 95 % CI. Macro-F1 / PR-AUC: uncalibrated outputs; cost: cost-optimal decision on calibrated probabilities; every run is calibrated on all of its validation rows and scored on the subset.

## History XGBoost, class weights

| subset | n | input | macro-F1 | macro PR-AUC | cost | NLL (cal.) |
|---|---|---|---|---|---|---|
| all test attempts | 26125 | without | 0.391 ± 0.003 | 0.417 ± 0.004 | 0.548 ± 0.002 | 0.811 ± 0.003 |
| all test attempts | 26125 | with origin | 0.391 ± 0.003 | 0.417 ± 0.003 | 0.546 ± 0.003 | 0.811 ± 0.003 |
| LTM: trigger-opened | 8403 | without | 0.309 ± 0.006 | 0.342 ± 0.002 | 0.557 ± 0.005 | 0.877 ± 0.003 |
| LTM: trigger-opened | 8403 | with origin | 0.310 ± 0.004 | 0.342 ± 0.002 | 0.553 ± 0.002 | 0.877 ± 0.002 |
| LTM: opened after a switch | 2424 | without | 0.206 ± 0.011 | 0.284 ± 0.006 | 0.790 ± 0.013 | 0.975 ± 0.006 |
| LTM: opened after a switch | 2424 | with origin | 0.207 ± 0.007 | 0.283 ± 0.007 | 0.786 ± 0.018 | 0.974 ± 0.006 |
| A3 + CHO | 15298 | without | 0.399 ± 0.005 | 0.423 ± 0.002 | 0.505 ± 0.003 | 0.749 ± 0.004 |
| A3 + CHO | 15298 | with origin | 0.398 ± 0.003 | 0.423 ± 0.002 | 0.504 ± 0.004 | 0.748 ± 0.004 |

## History XGBoost, no re-balancing (shipped)

| subset | n | input | macro-F1 | macro PR-AUC | cost | NLL (cal.) |
|---|---|---|---|---|---|---|
| all test attempts | 26125 | without | 0.344 ± 0.004 | 0.435 ± 0.002 | 0.539 ± 0.002 | 0.799 ± 0.002 |
| all test attempts | 26125 | with origin | 0.344 ± 0.004 | 0.436 ± 0.003 | 0.539 ± 0.002 | 0.799 ± 0.002 |
| LTM: trigger-opened | 8403 | without | 0.274 ± 0.002 | 0.351 ± 0.002 | 0.547 ± 0.002 | 0.868 ± 0.003 |
| LTM: trigger-opened | 8403 | with origin | 0.273 ± 0.002 | 0.350 ± 0.002 | 0.550 ± 0.002 | 0.868 ± 0.003 |
| LTM: opened after a switch | 2424 | without | 0.189 ± 0.005 | 0.294 ± 0.005 | 0.775 ± 0.007 | 0.963 ± 0.006 |
| LTM: opened after a switch | 2424 | with origin | 0.189 ± 0.009 | 0.295 ± 0.006 | 0.772 ± 0.019 | 0.962 ± 0.006 |
| A3 + CHO | 15298 | without | 0.364 ± 0.004 | 0.443 ± 0.002 | 0.497 ± 0.003 | 0.736 ± 0.003 |
| A3 + CHO | 15298 | with origin | 0.364 ± 0.004 | 0.444 ± 0.002 | 0.496 ± 0.002 | 0.735 ± 0.003 |


| split | model | accuracy | macro_f1 | balanced_acc | recall_SUCCESS | recall_PING_PONG | recall_TOO_LATE | recall_TOO_EARLY |
|---|---|---|---|---|---|---|---|---|
| random | sun2025_xgb | 0.641 ± 0.004 | 0.381 ± 0.012 | 0.411 ± 0.020 | 0.796 ± 0.005 | 0.323 ± 0.004 | 0.319 ± 0.014 | 0.204 ± 0.078 |
| random | always_success | 0.672 ± 0.002 | 0.201 ± 0.000 | 0.250 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| contiguous | sun2025_xgb | 0.568 ± 0.003 | 0.275 ± 0.002 | 0.300 ± 0.007 | 0.720 ± 0.007 | 0.292 ± 0.010 | 0.056 ± 0.012 | 0.132 ± 0.022 |
| contiguous | always_success | 0.651 ± 0.000 | 0.197 ± 0.000 | 0.250 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

Paper reports 94.83 % accuracy. 5 seeds, mean ± 95% CI; test = 30 % of 180839 rows.

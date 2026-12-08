## Generalisation (test rows of the held-out condition; mean ± 95 % CI)

In-distribution: trained on all conditions (main split). Held out: trained without the condition. Both scored on the same rows (main-split test environments of the held-out condition); 'all rows' scores the held-out model on every held-out environment.

| Split | Model | macro-F1 in-dist | macro-F1 held out | Δ | macro-F1 held out (all rows) | PR-AUC in-dist | PR-AUC held out | cost in-dist | cost held out | n (same rows / all) |
|---|---|---|---|---|---|---|---|---|---|---|
| Speed 3/30/60 → 120 km/h | Snapshot XGBoost | 0.325 ± 0.002 | 0.330 ± 0.004 | +0.004 | 0.330 ± 0.004 | 0.381 | 0.379 | 0.580 | 0.606 | 10763 / 10767 |
| Speed 3/30/60 → 120 km/h | History-feature XGBoost | 0.348 ± 0.003 | 0.356 ± 0.009 | +0.008 | 0.357 ± 0.009 | 0.395 | 0.366 | 0.577 | 0.608 | 10763 / 10767 |
| Speed 3/30/60 → 120 km/h | GRU | 0.294 ± 0.009 | 0.218 ± 0.038 | -0.077 | 0.218 ± 0.038 | 0.390 | 0.357 | 0.580 | 0.600 | 10763 / 10767 |
| ISD 150 → 100/200 m | Snapshot XGBoost | 0.396 ± 0.009 | 0.385 ± 0.006 | -0.011 | 0.364 ± 0.005 | 0.417 | 0.395 | 0.530 | 0.539 | 7200 / 35520 |
| ISD 150 → 100/200 m | History-feature XGBoost | 0.416 ± 0.006 | 0.409 ± 0.006 | -0.008 | 0.396 ± 0.005 | 0.430 | 0.414 | 0.529 | 0.532 | 7200 / 35520 |
| ISD 150 → 100/200 m | GRU | 0.367 ± 0.013 | 0.346 ± 0.011 | -0.020 | 0.346 ± 0.005 | 0.423 | 0.420 | 0.526 | 0.522 | 7200 / 35520 |
| A3 → CHO/LTM | Snapshot XGBoost | 0.331 ± 0.003 | 0.232 ± 0.011 | -0.099 | 0.240 ± 0.009 | 0.364 | 0.292 | 0.579 | 0.812 | 18402 / 104342 |
| A3 → CHO/LTM | History-feature XGBoost | 0.353 ± 0.003 | 0.258 ± 0.002 | -0.095 | 0.265 ± 0.001 | 0.371 | 0.300 | 0.575 | 0.833 | 18402 / 104342 |
| A3 → CHO/LTM | GRU | 0.325 ± 0.003 | 0.146 ± 0.075 | -0.179 | 0.146 ± 0.074 | 0.363 | 0.236 | 0.573 | 1.295 | 18402 / 104342 |

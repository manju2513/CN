## Generalisation (test rows of the held-out condition; mean ± 95 % CI)

In-distribution: trained on all conditions (main split). Held out: trained without the condition. Both scored on the same rows (main-split test environments of the held-out condition); 'all rows' scores the held-out model on every held-out environment.

| Split | Model | macro-F1 in-dist | macro-F1 held out | Δ | macro-F1 held out (all rows) | PR-AUC in-dist | PR-AUC held out | cost in-dist | cost held out | n (same rows / all) |
|---|---|---|---|---|---|---|---|---|---|---|
| Speed 3/30/60 → 120 km/h | Snapshot XGBoost | 0.312 ± 0.003 | 0.329 ± 0.004 | +0.017 | 0.329 ± 0.004 | 0.361 | 0.352 | 0.437 | 0.444 | 10121 / 10125 |
| Speed 3/30/60 → 120 km/h | History-feature XGBoost | 0.343 ± 0.003 | 0.343 ± 0.003 | +0.000 | 0.343 ± 0.003 | 0.376 | 0.343 | 0.437 | 0.444 | 10121 / 10125 |
| Speed 3/30/60 → 120 km/h | GRU | 0.276 ± 0.012 | 0.206 ± 0.014 | -0.070 | 0.206 ± 0.014 | 0.365 | 0.324 | 0.439 | 0.447 | 10121 / 10125 |
| ISD 150 → 100/200 m | Snapshot XGBoost | 0.366 ± 0.005 | 0.361 ± 0.009 | -0.005 | 0.345 ± 0.005 | 0.398 | 0.384 | 0.437 | 0.444 | 6856 / 33527 |
| ISD 150 → 100/200 m | History-feature XGBoost | 0.385 ± 0.007 | 0.393 ± 0.011 | +0.008 | 0.379 ± 0.006 | 0.411 | 0.399 | 0.432 | 0.432 | 6856 / 33527 |
| ISD 150 → 100/200 m | GRU | 0.336 ± 0.009 | 0.328 ± 0.009 | -0.007 | 0.336 ± 0.007 | 0.391 | 0.388 | 0.437 | 0.434 | 6856 / 33527 |
| A3 → CHO/LTM | Snapshot XGBoost | 0.327 ± 0.004 | 0.217 ± 0.007 | -0.111 | 0.221 ± 0.006 | 0.356 | 0.296 | 0.464 | 0.609 | 17221 / 97373 |
| A3 → CHO/LTM | History-feature XGBoost | 0.350 ± 0.004 | 0.245 ± 0.003 | -0.105 | 0.249 ± 0.003 | 0.366 | 0.304 | 0.461 | 0.623 | 17221 / 97373 |
| A3 → CHO/LTM | GRU | 0.319 ± 0.011 | 0.163 ± 0.027 | -0.157 | 0.161 ± 0.029 | 0.355 | 0.236 | 0.475 | 1.159 | 17221 / 97373 |

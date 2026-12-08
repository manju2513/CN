## Ablations: history-feature XGBoost (test, mean ± 95 % CI over 5 seeds)

| Variant | features | macro-F1 | Δ macro-F1 | macro PR-AUC | cost (calibrated, Bayes) | ECE (calibrated) |
|---|---|---|---|---|---|---|
| Full (2 s window, K = 4, L1 + L3, speed/heading, mechanism parameters) | 181 | 0.384 ± 0.003 | +0.000 | 0.405 ± 0.004 | 0.452 ± 0.002 | 0.012 |
| Window 0.2 s | 181 | 0.387 ± 0.002 | +0.003 | 0.407 ± 0.002 | 0.450 ± 0.002 | 0.009 |
| Window 0.5 s | 181 | 0.385 ± 0.002 | +0.001 | 0.405 ± 0.003 | 0.451 ± 0.002 | 0.009 |
| Window 1 s | 181 | 0.383 ± 0.002 | -0.001 | 0.402 ± 0.002 | 0.454 ± 0.002 | 0.012 |
| L1 RSRP only (no L3) | 125 | 0.383 ± 0.001 | -0.001 | 0.407 ± 0.002 | 0.452 ± 0.003 | 0.012 |
| L3 RSRP only (no L1) | 132 | 0.381 ± 0.001 | -0.003 | 0.402 ± 0.003 | 0.454 ± 0.003 | 0.012 |
| K = 1 neighbour | 118 | 0.379 ± 0.003 | -0.005 | 0.402 ± 0.003 | 0.453 ± 0.002 | 0.011 |
| K = 2 neighbours | 139 | 0.381 ± 0.004 | -0.003 | 0.404 ± 0.003 | 0.453 ± 0.004 | 0.010 |
| Without speed / heading | 178 | 0.378 ± 0.002 | -0.006 | 0.400 ± 0.003 | 0.456 ± 0.002 | 0.014 |
| Without mechanism parameters | 163 | 0.370 ± 0.003 | -0.014 | 0.392 ± 0.003 | 0.464 ± 0.003 | 0.010 |

## Window length, GRU on the raw window (test)

| Window | macro-F1 | macro PR-AUC | cost (calibrated, Bayes) |
|---|---|---|---|
| 0.2 s | 0.345 ± 0.008 | 0.389 ± 0.012 | 0.469 ± 0.013 |
| 0.5 s | 0.347 ± 0.009 | 0.393 ± 0.013 | 0.462 ± 0.010 |
| 1.0 s | 0.346 ± 0.008 | 0.393 ± 0.010 | 0.462 ± 0.007 |
| 2 s | 0.346 ± 0.007 | 0.390 ± 0.013 | 0.467 ± 0.013 |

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

## Lead time (time from the decision to the failure event)

Failure event: TOO_LATE = RLF; TOO_EARLY / WRONG_CELL = RLF after the handover, or the handover execution for handover failures (lower bound); PING_PONG = the return handover. All samples:

| Class | n | 10 % | median | 90 % (s) |
|---|---|---|---|---|
| PING_PONG | 5977 | 0.45 | 0.93 | 1.52 |
| TOO_EARLY | 1313 | 0.05 | 0.29 | 0.74 |
| TOO_LATE | 69567 | 0.60 | 0.88 | 1.24 |
| WRONG_CELL | 5809 | 0.08 | 0.47 | 1.19 |

History-feature XGBoost (final), test, mean over 5 seeds: recall of the true class (argmax) and share flagged as any failure (argmax / calibrated cost-optimal decision), by lead time:

| Class | lead time (s) | n | recall (argmax) | flagged as failure (argmax) | flagged (Bayes) |
|---|---|---|---|---|---|
| SUCCESS (false alarm) | - | 10313 | 0.533 | 0.467 | 0.756 |
| PING_PONG | 0-0.25 | 13 | 0.769 | 0.954 | 0.985 |
| PING_PONG | 0.25-0.5 | 116 | 0.724 | 0.897 | 0.966 |
| PING_PONG | 0.5-1.0 | 552 | 0.422 | 0.659 | 0.834 |
| PING_PONG | 1.0-2.0 | 442 | 0.318 | 0.638 | 0.860 |
| PING_PONG | 2.0-inf | 47 | 0.391 | 0.421 | 0.532 |
| TOO_LATE | 0-0.25 | 57 | 0.589 | 0.828 | 0.965 |
| TOO_LATE | 0.25-0.5 | 212 | 0.681 | 0.888 | 0.986 |
| TOO_LATE | 0.5-1.0 | 9223 | 0.750 | 0.911 | 0.995 |
| TOO_LATE | 1.0-2.0 | 2120 | 0.320 | 0.656 | 0.967 |
| TOO_LATE | 2.0-inf | 299 | 0.554 | 0.678 | 0.956 |
| TOO_EARLY | 0-0.25 | 112 | 0.480 | 0.845 | 0.964 |
| TOO_EARLY | 0.25-0.5 | 60 | 0.327 | 0.867 | 0.997 |
| TOO_EARLY | 0.5-1.0 | 44 | 0.268 | 0.855 | 0.995 |
| TOO_EARLY | 1.0-2.0 | 5 | 0.200 | 0.800 | 1.000 |
| TOO_EARLY | 2.0-inf | 1 | 0.000 | 1.000 | 1.000 |
| WRONG_CELL | 0-0.25 | 270 | 0.633 | 0.880 | 0.989 |
| WRONG_CELL | 0.25-0.5 | 249 | 0.414 | 0.834 | 0.981 |
| WRONG_CELL | 0.5-1.0 | 364 | 0.280 | 0.814 | 0.980 |
| WRONG_CELL | 1.0-2.0 | 150 | 0.193 | 0.689 | 0.920 |
| WRONG_CELL | 2.0-inf | 29 | 0.097 | 0.614 | 0.876 |

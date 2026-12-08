## Ablations: history-feature XGBoost (test, mean ± 95 % CI over 5 seeds)

| Variant | features | macro-F1 | Δ macro-F1 | macro PR-AUC | cost (calibrated, Bayes) | ECE (calibrated) |
|---|---|---|---|---|---|---|
| Full (2 s window, K = 4, L1 + L3, speed/heading, mechanism parameters) | 181 | 0.391 ± 0.003 | +0.000 | 0.417 ± 0.004 | 0.548 ± 0.002 | 0.014 |
| Window 0.2 s | 181 | 0.394 ± 0.002 | +0.002 | 0.424 ± 0.003 | 0.544 ± 0.003 | 0.013 |
| Window 0.5 s | 181 | 0.391 ± 0.003 | -0.001 | 0.417 ± 0.004 | 0.544 ± 0.003 | 0.013 |
| Window 1 s | 181 | 0.393 ± 0.003 | +0.001 | 0.417 ± 0.003 | 0.545 ± 0.003 | 0.013 |
| L1 RSRP only (no L3) | 125 | 0.388 ± 0.003 | -0.003 | 0.415 ± 0.002 | 0.547 ± 0.004 | 0.014 |
| L3 RSRP only (no L1) | 132 | 0.389 ± 0.001 | -0.002 | 0.413 ± 0.004 | 0.552 ± 0.001 | 0.014 |
| K = 1 neighbour | 118 | 0.384 ± 0.004 | -0.007 | 0.411 ± 0.005 | 0.547 ± 0.002 | 0.012 |
| K = 2 neighbours | 139 | 0.388 ± 0.003 | -0.004 | 0.416 ± 0.003 | 0.546 ± 0.001 | 0.014 |
| Without speed / heading | 178 | 0.387 ± 0.001 | -0.005 | 0.415 ± 0.005 | 0.554 ± 0.003 | 0.013 |
| Without mechanism parameters | 163 | 0.374 ± 0.004 | -0.017 | 0.399 ± 0.005 | 0.569 ± 0.001 | 0.015 |

## Window length, GRU on the raw window (test)

| Window | macro-F1 | macro PR-AUC | cost (calibrated, Bayes) |
|---|---|---|---|
| 0.2 s | 0.359 ± 0.006 | 0.412 ± 0.007 | 0.548 ± 0.003 |
| 0.5 s | 0.359 ± 0.006 | 0.411 ± 0.006 | 0.549 ± 0.004 |
| 1.0 s | 0.358 ± 0.006 | 0.411 ± 0.007 | 0.548 ± 0.004 |
| 2 s | 0.357 ± 0.005 | 0.411 ± 0.008 | 0.549 ± 0.005 |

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

## Lead time (time from the decision to the failure event)

Failure event: TOO_LATE = RLF; TOO_EARLY / WRONG_CELL = RLF after the handover, or the handover execution for handover failures (lower bound); PING_PONG = the return handover. All samples:

| Class | n | 10 % | median | 90 % (s) |
|---|---|---|---|---|
| PING_PONG | 8272 | 0.45 | 0.89 | 1.42 |
| TOO_EARLY | 961 | 0.05 | 0.21 | 0.62 |
| TOO_LATE | 48138 | 0.57 | 0.87 | 1.20 |
| WRONG_CELL | 9280 | 0.07 | 0.39 | 0.91 |

History-feature XGBoost (final), test, mean over 5 seeds: recall of the true class (argmax) and share flagged as any failure (argmax / calibrated cost-optimal decision), by lead time:

| Class | lead time (s) | n | recall (argmax) | flagged as failure (argmax) | flagged (Bayes) |
|---|---|---|---|---|---|
| SUCCESS (false alarm) | - | 14574 | 0.508 | 0.492 | 0.588 |
| PING_PONG | 0-0.25 | 17 | 0.824 | 0.918 | 0.894 |
| PING_PONG | 0.25-0.5 | 175 | 0.794 | 0.935 | 0.838 |
| PING_PONG | 0.5-1.0 | 829 | 0.470 | 0.699 | 0.614 |
| PING_PONG | 1.0-2.0 | 514 | 0.319 | 0.620 | 0.601 |
| PING_PONG | 2.0-inf | 50 | 0.464 | 0.504 | 0.296 |
| TOO_LATE | 0-0.25 | 44 | 0.495 | 0.818 | 0.882 |
| TOO_LATE | 0.25-0.5 | 147 | 0.698 | 0.883 | 0.971 |
| TOO_LATE | 0.5-1.0 | 6560 | 0.743 | 0.905 | 0.981 |
| TOO_LATE | 1.0-2.0 | 1242 | 0.334 | 0.709 | 0.879 |
| TOO_LATE | 2.0-inf | 188 | 0.607 | 0.717 | 0.894 |
| TOO_EARLY | 0-0.25 | 99 | 0.549 | 0.873 | 0.861 |
| TOO_EARLY | 0.25-0.5 | 30 | 0.440 | 0.920 | 0.953 |
| TOO_EARLY | 0.5-1.0 | 21 | 0.171 | 0.867 | 0.952 |
| TOO_EARLY | 1.0-2.0 | 2 | 0.000 | 1.000 | 1.000 |
| WRONG_CELL | 0-0.25 | 481 | 0.617 | 0.874 | 0.938 |
| WRONG_CELL | 0.25-0.5 | 458 | 0.403 | 0.883 | 0.950 |
| WRONG_CELL | 0.5-1.0 | 534 | 0.275 | 0.848 | 0.910 |
| WRONG_CELL | 1.0-2.0 | 137 | 0.181 | 0.680 | 0.775 |
| WRONG_CELL | 2.0-inf | 23 | 0.052 | 0.496 | 0.626 |

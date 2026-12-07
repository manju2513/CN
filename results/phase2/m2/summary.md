# Phase 2 — milestone 2: baselines

Task A, 5 classes, test split (24,678 attempts from 42 held-out simulated environments), mean ± 95 % CI
over 5 seeds (seed = train/val re-partition + model seed; the test environments are fixed).
Hyper-parameters tuned on the seed-0 validation split only (Optuna, 20 trials per XGBoost model;
LR C grid). All models class-weighted and given mechanism + parameters (+ speed, heading) as context.

| Model | macro-F1 | balanced acc | macro PR-AUC | PP recall | TE recall | TL recall | WC recall | ECE | cost/sample |
|---|---|---|---|---|---|---|---|---|---|
| Majority (TOO_LATE) | 0.130 | 0.200 | 0.200 | 0 | 0 | 1 | 0 | 0.517 | 0.517 |
| Always SUCCESS | 0.118 | 0.200 | 0.200 | 0 | 0 | 0 | 0 | 0.582 | 2.716 |
| Snapshot XGBoost (Sun et al. features) | 0.355 ± 0.002 | 0.489 ± 0.006 | 0.390 ± 0.002 | 0.482 | 0.514 | 0.613 | 0.383 | 0.040 | 0.904 |
| Snapshot XGBoost + cell ids | 0.357 ± 0.002 | 0.488 ± 0.004 | 0.391 ± 0.002 | 0.465 | 0.515 | 0.616 | 0.381 | 0.045 | 0.905 |
| History features, LR | 0.322 ± 0.001 | 0.474 ± 0.004 | 0.358 ± 0.001 | 0.589 | 0.533 | 0.513 | 0.325 | 0.026 | 1.060 |
| **History features, XGBoost** | **0.378 ± 0.002** | 0.469 ± 0.002 | **0.400 ± 0.003** | 0.431 | 0.363 | 0.661 | 0.363 | 0.098 | **0.877** |

Full table with CIs: `main_table.md` / `main_table.csv`; breakdown by mechanism and speed: `breakdown_macro_f1.csv`;
figures: `per_class.png`, `confusion_matrices.png`; latency: `timing.csv`.

## Findings
- History XGBoost beats the snapshot on macro-F1 (+0.023), macro PR-AUC (+0.010) and cost, in every
  mechanism and speed class except < 10 km/h, and has higher F1 in all five classes. The gain is real
  (CIs ±0.002) but **small**. Its lower PING_PONG / TOO_EARLY recall comes with higher precision:
  an argmax trade-off, not lost signal (per-class PR-AUC is equal or higher except TOO_EARLY, tied).
- Where the gain comes from (validation split, same hyper-parameters, `diagnostics.csv`):

  | Inputs | val macro-F1 | val PR-AUC |
  |---|---|---|
  | context only (mechanism, params, speed, heading) | 0.260 | 0.299 |
  | snapshot, L3 RSRP + SINR (Sun et al.) | 0.352 | 0.385 |
  | snapshot, L1 RSRP + SINR | 0.362 | 0.390 |
  | snapshot + handover history | 0.360 | 0.384 |
  | all 5 cells, last values only | 0.375 | 0.397 |
  | history statistics, no handover history | 0.384 | 0.399 |
  | history statistics + handover history | 0.385 | 0.398 |

  Two thirds of the gain comes from seeing **more cells** (all top-4 neighbours) at the decision instant;
  the time statistics (means, slopes, minima over 2 s) add about +0.01; time since last handover and the
  handover count add nothing. The L3 snapshot is already a 200 ms filtered history, and the L1 snapshot
  is slightly better than L3 because the filter lags.
- Absolute scores are low for the rare classes (PR-AUC 0.14–0.19 at 1–4 % prevalence). Our hypothesis is
  that the outcome is decided largely by the channel AFTER the decision (fast fading and shadowing during
  preparation, T310 and T_store), which no past window contains. This is a hypothesis, not yet measured.
- Latency on CPU (single sample): snapshot 0.7 ms features + 1.7 ms model; history 6.3 ms features
  + 1.2 ms model. Batched: ~10 µs per sample.

## Reference check on Sun et al.'s data (`../reference_sun2025/`)
Their published recipe on THA.csv (180,839 rows; 67 % successful HO; speed column constant = 3):

| Split | Accuracy | macro-F1 | balanced acc | PP recall | TL recall | TE recall |
|---|---|---|---|---|---|---|
| random 70/30 rows (as published) | 0.641 ± 0.004 | 0.381 ± 0.012 | 0.411 ± 0.020 | 0.323 | 0.319 | 0.204 |
| always SUCCESS | 0.672 | 0.201 | 0.250 | 0 | 0 | 0 |
| contiguous rows (first 70 % → last 30 %) | 0.568 ± 0.003 | 0.275 ± 0.002 | 0.300 ± 0.007 | 0.292 | 0.056 | 0.132 |

This reproduces the earlier re-run (64 %, macro-F1 0.38, PP 0.33, TE 0.16) and not the reported 94.83 %.
The random row split is optimistic: keeping neighbouring rows apart (contiguous split) drops macro-F1
to 0.275. Their 4-class scores are not directly comparable with our 5-class scores on different data.

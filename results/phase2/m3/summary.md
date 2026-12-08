# Phase 2 — milestone 3 summary

Test split (42 held-out environments, n = 24,678); mean ± 95 % CI over 5 seeds. All choices (learning rate,
epochs, calibrator, best model) were made on validation. Full tables: `tables.md`, `main_table_*.csv`, `runs.csv`.

## Sequence models do not beat the tabular history model

| Model | macro-F1 (argmax) | macro PR-AUC | cost / sample, calibrated + Bayes decision |
|---|---|---|---|
| Always TOO_LATE (majority) | 0.130 | 0.200 | 0.517 |
| Snapshot XGBoost (Sun et al. features) | 0.355 ± 0.002 | 0.390 ± 0.002 | 0.458 ± 0.001 |
| History-feature XGBoost (best on val) | **0.378 ± 0.002** | 0.400 ± 0.003 | 0.456 ± 0.002 |
| GRU / LSTM / TCN / Transformer | 0.343–0.346 | 0.383–0.390 | 0.461–0.469 |
| History XGBoost, no re-balancing | 0.332 ± 0.004 | **0.421 ± 0.002** | **0.449** |
| GRU, focal loss (no class weights) | 0.351 ± 0.015 | 0.420 ± 0.007 | 0.456 |

* The four sequence architectures are indistinguishable from each other and sit at the snapshot level, below the
  hand-made history features. Validation macro-F1 peaks after 1–3 epochs and then fluctuates while training loss
  keeps falling: the models fit the training environments, not more signal. The window-length ablation (M4) is
  where we test whether the raw history carries anything the summary statistics miss.
* All models are far from the leakage alarm (0.95). Per-class PR-AUC for the rare classes stays at 0.14–0.19
  (base rates 1–5 %): failure type is only weakly predictable from what the UE has measured at the decision.

## Imbalance handling

* Class weighting / SMOTE raise rare-class recall under argmax (and therefore macro-F1) but **lower** ranking
  quality (PR-AUC) and NLL. Training on the natural distribution (XGB without weights, GRU with focal loss and no
  weights) gives the best PR-AUC and NLL and, after calibration + cost-optimal decision, the lowest cost.
* SMOTE ≈ class weights for XGBoost (macro-F1 0.382 vs 0.378, PR-AUC 0.394 vs 0.400).
* Focal loss without class weights almost never predicts PING_PONG / TOO_EARLY / WRONG_CELL under argmax
  (recall 0.02–0.10); its value is in probabilities, not argmax labels.

## Calibration

* Temperature alone fixes over-confidence but not the prior shift from class weighting; **bias + temperature**
  (fitted on val by NLL) brings ECE to ≤ 0.014 for every model (from up to 0.147) and NLL to 0.79–0.81.
  Chosen for Phase 3.
* The calibrated cost-optimal decision (argmin p·C) cuts cost/sample by ~45 % vs argmax (e.g. 0.877 → 0.456)
  but predicts the rare classes rarely, so its macro-F1 is lower (0.25–0.31). The cost matrix makes
  "always TOO_LATE" a strong baseline (0.517); the best model improves on it by 13 %.

## Breakdowns (macro-F1, history XGBoost)

A3 0.39, CHO 0.32, LTM 0.31; speed > 90 km/h is where GRU/LSTM/TCN/Transformer degrade most (0.27–0.28 vs 0.34).

## Latency (single sample, CPU)

Model only: LSTM 0.8 ms, Transformer 1.0 ms, TCN 2.3 ms, GRU 3.2 ms; history XGBoost 1.2 ms + 6.3 ms feature
extraction (M2).

## Honest reading

History helps only a little (+0.023 macro-F1, +0.010 PR-AUC over the snapshot; most of it from seeing all
neighbours, see M2 diagnostics), and learned sequence encoders add nothing on top. We did not keep tuning the
sequence models to make them win.

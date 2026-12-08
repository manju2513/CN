# Phase 2 report: predicting the handover failure type

**Question.** At the moment a handover attempt starts, can a model that sees the recent measurement *history*
predict the outcome (SUCCESS, PING_PONG, TOO_LATE, TOO_EARLY, WRONG_CELL) better than one that sees a single
*snapshot* (the Sun et al. 2025 setup)?

**Data and protocol.** 139,567 attempts from 252 simulated environments (A3, CHO, LTM; 3–120 km/h; ISD 100,
150 and 200 m; default and randomised parameters). Splits are by simulator seed, never by row: 0 identical
windows cross the splits (grouping by episode would have leaked 164). The 42 test environments are fixed; 5
seeds re-partition train/val and re-seed the model. Every choice was made on validation, and test was scored
once. The mechanism and its parameters are inputs to every model. Results are mean ± 95 % CI over the 5 seeds.

## Headline numbers (test, n = 24,678)

| Model | macro-F1 | macro PR-AUC | 3-class macro-F1 | cost / sample* |
|---|---|---|---|---|
| Majority (TOO_LATE) | 0.130 | 0.200 | 0.232 | 0.517 |
| Snapshot XGBoost (Sun et al. replica) | 0.355 ± 0.002 | 0.390 ± 0.002 | 0.497 | 0.458 |
| **History-feature XGBoost (final, shipped)** | **0.384 ± 0.003** | 0.405 ± 0.004 | 0.517 | 0.452 |
| History XGBoost, no re-balancing | 0.332 ± 0.004 | **0.421 ± 0.002** | 0.489 | **0.449** |
| GRU / LSTM / TCN / Transformer (raw window) | 0.343–0.346 | 0.383–0.390 | 0.48–0.49 | 0.46–0.47 |

\* Spec cost matrix, using the expected-cost decision on calibrated probabilities.
Full table: `results/phase2/comparison_table.md`.

* **History wins, but only by a little:** +0.029 macro-F1 and +0.015 PR-AUC over the snapshot, with
  non-overlapping CIs. The gain comes from seeing **more cells** and the **context**, not from **time**:
  * A 0.2 s window is as good as 2 s (0.387 vs 0.384).
  * The GRU is flat from 0.2 to 2 s.
  * Dropping the mechanism parameters costs the most (−0.014), then speed/heading (−0.006) and K = 1 neighbour
    (−0.005).
  * L1 vs L3 makes no difference.
* **Learned sequence models add nothing.** All four reach the snapshot level and fit the training environments
  within 1–3 epochs. We did not tune them further to make them win.
* **Calibration works.** Bias + temperature scaling on validation brings ECE to ≤ 0.014 for every model (from up
  to 0.15).
* **Generalization.**
  * Unseen speed (120 km/h): the tree models hold up (history XGB 0.343 = in-distribution); the GRU drops −0.07.
  * Unseen density (ISD 100/200 m): fine (Δ within ±0.01).
  * **A3 → CHO/LTM fails** (−0.10 to −0.16 macro-F1). A model must see a mechanism to predict for it.
* **Lead time** from decision to failure, median:
  * TOO_LATE 0.88 s; PING_PONG 0.93 s (to the return handover).
  * WRONG_CELL 0.47 s; TOO_EARLY 0.29 s.
  * Recall falls for failures more than 1 s away (TOO_LATE: 0.75 at 0.5–1 s, 0.32 at 1–2 s).
* **CPU latency.** Model alone: 1.2 ms (XGB), 0.8–3.2 ms (sequence models). The stand-alone predictor takes
  18 ms per single sample, mostly computing window statistics in Python.

**Task B, LTM early warning** (841 k snapshots every 0.1 s; positive = the next RLF or HOF within H).
Full tables: `results/phase2/taskb/tables.md`.

* On all snapshots, PR-AUC is 0.92–0.96 for H ≤ 1 s and 0.82 for H = 2 s.
* That is almost entirely T310 already running: with T310 = 1 s, ~98 % of positives at H ≤ 1 s are inside T310.
* The actionable case is **pre-T310** snapshots at H = 2 s:
  * PR-AUC 0.465 (history XGB) vs 0.446 (snapshot), against a chance level of 0.109.
  * At the validation-chosen threshold, recall is 0.45 at precision 0.49.
  * Recall drops from 0.72 for failures 0.5–1 s ahead to 0.27 for failures 1.5–2 s ahead.

## Surprises

1. **Sun et al.'s 94.8 % accuracy is not reproduced.**
   * On their own `THA.csv` with their recipe we get 0.64 accuracy and 0.38 macro-F1, below "always SUCCESS"
     (0.67).
   * With a contiguous split instead of a random row split: 0.57 accuracy and 0.28 macro-F1.
2. **The failure type is weakly predictable from the past.**
   * Rare-class PR-AUC is 0.14–0.19 (base rates 1–5 %), and no model exceeds 0.39 macro-F1. The 0.95 leakage
     alarm was never close.
   * The outcome depends mostly on fading and events *after* the decision.
3. **Class weighting helps macro-F1 but hurts probability quality.**
   * The unweighted model has the best PR-AUC, NLL and calibrated cost.
   * SMOTE ≈ class weights.
4. **The cost matrix makes alarms cheap.**
   * The cost-optimal decision flags 76 % of true SUCCESS attempts as failures (vs 47 % for argmax).
   * Even so, it beats always-TOO_LATE by only 13 % in cost.

## Limitations

* **Simulated data only.** The simulator uses true speed/heading; real UEs report coarse estimates.
* **Rare classes are rare.** LTM has only 30 TOO_EARLY samples, and TOO_EARLY / WRONG_CELL come mostly from
  handover failures because T_store = 1 s and T310 = 1 s.
* **CIs are narrower than they look.** They cover training variability only (fixed test environments), and
  hyper-parameters were tuned once on seed 0.
* **No transfer to unseen mechanisms.** The model does not extrapolate to a mechanism it has not seen.
* **Task B coverage.** Task B is LTM only at ISD 150 m, and its alarm threshold is tuned on all snapshots, so it
  rarely fires before T310 at H ≤ 1 s.

## For Phase 3

* Use `predictor.load("models/phase2_predictor")`. It is the calibrated history-feature XGBoost, with
  `predict_proba` on raw windows plus context.
* Feed its **probabilities**, not argmax labels, to the controller.
* A useful warning horizon is beyond T310 (≈ 1–2 s). The gain from history is real but small. Most of the
  signal is in the current multi-cell picture and the mechanism parameters.

Deliverables are in `results/phase2/`:
* `comparison_table.{csv,md}`
* `per_class.png`, `confusion_matrices.png`, `reliability.png`, `window_ablation.png`
* `generalization_table.{csv,md}`
* `taskb/`
* the per-milestone folders `m1`–`m4`

Settings are in `config/phase2.yaml`; assumptions in `ASSUMPTIONS.md`.

# Phase 2 report: predicting the handover failure type

**Question.** At the moment a handover attempt starts, can a model that sees the recent measurement *history*
predict the outcome (SUCCESS, PING_PONG, TOO_LATE, TOO_EARLY, WRONG_CELL) better than one that sees a single
*snapshot* (the Sun et al. 2025 setup)?

**Version.** These are the **v2** results: the Phase 2 pipeline rerun on the corrected simulator (`sim_v2/`,
handover-command delivery by BLER curve; see `sim_v2/SIM_V2_CHANGES.md`). Deliverables are in
`results/phase2_v2/`. The v1 run on the original simulator (`results/phase2/`) is kept as a robustness check;
every v1 conclusion but one holds in v2 (`results/phase2_v2/V1_VS_V2.md`).

**Data and protocol.** 148,098 attempts from 252 simulated environments (A3, CHO, LTM; 3–120 km/h; ISD 100,
150 and 200 m; default and randomised parameters). Splits are by simulator seed, never by row: 0 identical
windows cross the splits (grouping by episode would have leaked 168). The 42 test environments are fixed; 5
seeds re-partition train/val and re-seed the model. Every choice was made on validation, and test was scored
once. The mechanism and its parameters are inputs to every model. Results are mean ± 95 % CI over the 5 seeds;
a second interval over the test environments is given below.

## Headline numbers (test, n = 26,125)

| Model | macro-F1 | macro PR-AUC | 3-class macro-F1 | cost / sample* |
|---|---|---|---|---|
| Majority class (always SUCCESS) | 0.143 | 0.200 | 0.239 | 1.960 |
| Lowest-cost constant (always TOO_LATE) | 0.095 | 0.200 | 0.184 | 0.687 |
| Snapshot XGBoost (Sun et al. replica) | 0.365 ± 0.002 | 0.401 ± 0.003 | 0.475 | 0.555 |
| **History-feature XGBoost (final, shipped)** | **0.391 ± 0.003** | 0.417 ± 0.004 | 0.499 | 0.548 |
| History XGBoost, no re-balancing | 0.344 ± 0.009 | **0.433 ± 0.003** | 0.484 | **0.547** |
| GRU / LSTM / TCN / Transformer (raw window) | 0.357–0.358 | 0.407–0.411 | 0.48–0.49 | 0.548–0.551 |

\* Spec cost matrix, using the expected-cost decision on calibrated probabilities. Macro-F1 and PR-AUC use the
uncalibrated outputs. Full table: `results/phase2_v2/comparison_table.md`.

In v2 the most common outcome is SUCCESS (56 % of test attempts), not TOO_LATE as in v1. "Always SUCCESS" is
therefore a poor cost baseline (it misses every failure); the fair constant is "always TOO_LATE" at 0.687.

* **History wins, but only by a little:** +0.026 macro-F1 and +0.016 PR-AUC over the snapshot, with
  non-overlapping CIs. The gain comes from seeing **more cells** and the **context**, not from **time**:
  * A 0.2 s window is as good as 2 s (0.394 vs 0.391).
  * The GRU is flat from 0.2 to 2 s.
  * Dropping the mechanism parameters costs the most (−0.017), then K = 1 neighbour (−0.007) and
    speed/heading (−0.005).
  * L1 vs L3 makes no difference.
* **Learned sequence models add nothing.** All four reach the snapshot level and fit the training environments
  within 1–3 epochs. We did not tune them further to make them win.
* **Calibration works.** Bias + temperature scaling on validation brings ECE to ≤ 0.017 for every model except
  the focal-loss GRU (0.034).
* **Cost.** The best models are 20 % cheaper than always answering TOO_LATE (0.548 vs 0.687). To get there the
  cost-optimal decision flags 59 % of true SUCCESS attempts as failures (49 % for argmax).
* **Generalization.**
  * Unseen speed (120 km/h): the tree models hold up (history XGB 0.356 vs 0.348 in-distribution); the GRU
    drops −0.08.
  * Unseen density (ISD 100/200 m): XGBoost within −0.011; the GRU −0.020.
  * **A3 → CHO/LTM fails** (−0.10 to −0.18 macro-F1). A model must see a mechanism to predict for it.
* **Lead time** from decision to failure, median:
  * TOO_LATE 0.87 s; PING_PONG 0.89 s (to the return handover).
  * WRONG_CELL 0.39 s; TOO_EARLY 0.21 s.
  * Recall falls for failures more than 1 s away (TOO_LATE: 0.74 at 0.5–1 s, 0.33 at 1–2 s).
* **CPU latency.** Model alone: 2.3 ms (XGB), batched 18 µs per sample. The stand-alone predictor takes about
  5 ms per single sample, mostly computing window statistics in Python.

### Uncertainty over the choice of test environments

The ± CIs above cover training randomness only: the 42 test environments are fixed. Resampling those
environments (cluster bootstrap, 2,000 resamples, no retraining; `results/phase2_v2/m4/env_bootstrap.md`) gives
intervals about **10× wider**, e.g. history XGB macro-F1 0.368–0.414 and cost 0.511–0.583. Single-model numbers
should therefore be quoted with the environment interval.

Comparisons stay meaningful when made **paired**, on the same resampled environments:

| Comparison | Δ macro-F1 | Δ macro PR-AUC | Δ cost |
|---|---|---|---|
| History XGB − snapshot XGB | +0.026 (+0.020 to +0.032) | +0.016 (+0.008 to +0.024) | −0.007 (−0.012 to −0.001) |
| History XGB − GRU | +0.035 (+0.026 to +0.046) | +0.006 (−0.002 to +0.015) | −0.002 (−0.007 to +0.004) |
| Unweighted − weighted history XGB | −0.047 (−0.063 to −0.032) | +0.016 (+0.011 to +0.020) | −0.001 (−0.005 to +0.003) |

* History beats the snapshot on all three metrics in ≥ 99 % of resamples.
* History XGB beats the GRU clearly on macro-F1 only; on PR-AUC and cost they are not distinguishable.
* The weighted and unweighted XGBoost have the same cost; the unweighted one has the better probabilities.

**Task B, LTM early warning** (snapshots every 0.1 s; positive = the next RLF or HOF within H).
Full tables: `results/phase2_v2/taskb/tables.md`.

* On all snapshots, PR-AUC is 0.88–0.93 for H ≤ 1 s and 0.74–0.75 for H = 2 s.
* That is almost entirely T310 already running (T310 = 1 s).
* The actionable case is **pre-T310** snapshots at H = 2 s:
  * PR-AUC 0.361 (history XGB) vs 0.337 (snapshot), against a chance level of 0.081 (4.5×).
  * At the validation-chosen threshold, recall is 0.36 at precision 0.42.
  * Recall drops from 0.51 for failures 0.5–1 s ahead to 0.21 for failures 1.5–2 s ahead.
* Pre-T310 at H ≤ 1 s the alarm almost never fires (recall ≤ 0.02), because the threshold is tuned on all
  snapshots, where T310 dominates.

## Surprises

1. **Sun et al.'s 94.8 % accuracy is not reproduced.**
   * On their own `THA.csv` with their recipe we get 0.64 accuracy and 0.38 macro-F1, below "always SUCCESS"
     (0.67).
   * With a contiguous split instead of a random row split: 0.57 accuracy and 0.28 macro-F1.
2. **The failure type is weakly predictable from the past.**
   * Rare-class PR-AUC is 0.18–0.21 (base rates 1–6 %), and no model exceeds 0.40 macro-F1. The 0.95 leakage
     alarm was never close.
   * The outcome depends mostly on fading and events *after* the decision.
3. **Class weighting helps macro-F1 but hurts probability quality.**
   * The unweighted model has the best PR-AUC, NLL and calibrated cost.
   * SMOTE ≈ class weights.
   * Calibration's per-class bias restores the natural class prior, so after calibration the weighted and
     unweighted models make similar decisions (see "For Phase 3").
4. **Attempts opened automatically after an LTM switch are hard.** They are 9 % of test rows; history XGB scores
   macro-F1 0.206 on them vs 0.309 on trigger-opened LTM attempts. Leaving them out changes the overall score by
   at most +0.004. Their origin is not yet a model input.

## Limitations

* **Simulated data only.** The simulator uses true speed/heading; real UEs report coarse estimates.
* **Rare classes are rare.** LTM has only 18 TOO_EARLY samples, and TOO_EARLY / WRONG_CELL come mostly from
  handover failures because T_store = 1 s and T310 = 1 s.
* **Hyper-parameters were tuned once on seed 0.** Neither CI covers that choice.
* **No transfer to unseen mechanisms.** The model does not extrapolate to a mechanism it has not seen.
* **Task B coverage.** Task B is LTM only at ISD 150 m, and its alarm threshold is tuned on all snapshots.
* **TOO_LATE coverage split is not informative.** Every v2 TOO_LATE is classed AVOIDABLE, because the rule
  (`sim_v2/hosim/labeling.py`) takes the best of all cells against Qout, which a dense grid always meets.
* **Spec values to verify.** `ASSUMPTIONS.md` and `config/default.yaml` still carry TODO-VERIFY items,
  including Qout/Qin, T310 and the HOF threshold, which set the labels.

## For Phase 3

* Use `predictor.load("models/phase2_predictor")`. It is the v2 calibrated history-feature XGBoost
  (`models/phase2_predictor_v1` is the v1 model, kept for reference).
* Feed its **probabilities** to the controller, or use `decide()` for a cost-optimal label. **Do not take the
  argmax of `predict_proba`**: calibration restores the natural prior, so that argmax rarely picks a rare class
  (test macro-F1 0.343, cost 0.913, against 0.548 for `decide()`). `predictor.json` records all three numbers.
* A useful warning horizon is beyond T310 (≈ 1–2 s). The gain from history is real but small. Most of the
  signal is in the current multi-cell picture and the mechanism parameters.

Deliverables are in `results/phase2_v2/`:
* `comparison_table.{csv,md}`
* `per_class.png`, `confusion_matrices.png`, `reliability.png`, `window_ablation.png`
* `generalization_table.{csv,md}`
* `m4/env_bootstrap.{csv,md}`, `m4/env_bootstrap_deltas.csv`
* `taskb/`
* `V1_VS_V2.md`
* the per-milestone folders `m1`–`m4`

Settings are in `config/phase2_v2.yaml`; assumptions in `ASSUMPTIONS.md`.

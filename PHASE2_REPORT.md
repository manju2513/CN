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
| History-feature XGBoost, class weights (M4 final) | **0.391 ± 0.003** | 0.417 ± 0.004 | 0.499 | 0.548 |
| **History-feature XGBoost, no re-balancing (shipped)** | 0.344 ± 0.004 | **0.435 ± 0.002** | 0.485 | **0.539** |
| GRU / LSTM / TCN / Transformer (raw window) | 0.357–0.358 | 0.407–0.411 | 0.48–0.49 | 0.548–0.551 |

\* Spec cost matrix, using the expected-cost decision on calibrated probabilities. Macro-F1 and PR-AUC use the
uncalibrated outputs. Full table: `results/phase2_v2/comparison_table.md`.

In v2 the most common outcome is SUCCESS (56 % of test attempts), not TOO_LATE as in v1. "Always SUCCESS" is
therefore a poor cost baseline (it misses every failure); the fair constant is "always TOO_LATE" at 0.687.

**Which model is shipped.** Two history-feature XGBoost models share the same features (history, speed/heading,
mechanism context) and differ only in class weighting:
* The **class-weighted** one (M4 final) has the best macro-F1. It answers the research question like-for-like
  against the (also class-weighted) snapshot model, so the comparisons below use it.
* The **unweighted** one, trained on the natural class mix, has the best probabilities and the lowest cost.
  Phase 3 consumes probabilities, so it is the model in `models/phase2_predictor` (Phase 2 revision,
  2026-12-09).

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
* **Cost.** The shipped model is 22 % cheaper than always answering TOO_LATE (0.539 vs 0.687; class-weighted
  0.548). To get there the cost-optimal decision flags 57–59 % of true SUCCESS attempts as failures (49 % for
  the class-weighted argmax).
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
| Shipped (unweighted) − class-weighted history XGB | −0.048 (−0.064 to −0.033) | +0.018 (+0.012 to +0.023) | −0.009 (−0.013 to −0.006) |
| Shipped − snapshot XGB | −0.022 (−0.040 to −0.006) | +0.034 (+0.023 to +0.044) | −0.016 (−0.021 to −0.010) |

* History (class-weighted) beats the snapshot on all three metrics in ≥ 99 % of resamples.
* History XGB beats the GRU clearly on macro-F1 only; on PR-AUC and cost they are not distinguishable.
* The shipped unweighted model is cheaper and better calibrated than the class-weighted one in 100 % of
  resamples. Its lower macro-F1 only reflects that argmax on the natural class mix rarely picks a rare class.
* Adding speed/heading to the unweighted model lowers its cost by 0.008 (100 % of resamples); the M3
  unweighted model without them had the same cost as the class-weighted one.

**Task B, LTM early warning** (snapshots every 0.1 s; positive = the next RLF or HOF within H).
Full tables: `results/phase2_v2/taskb/tables.md`.

* On all snapshots, PR-AUC is 0.88–0.93 for H ≤ 1 s and 0.74–0.75 for H = 2 s.
* That is almost entirely T310 already running (T310 = 1 s).
* The actionable case is **pre-T310** snapshots at H = 2 s:
  * PR-AUC 0.361 (history XGB) vs 0.337 (snapshot), against a chance level of 0.081 (4.5×).
  * At the validation-chosen threshold, recall is 0.36 at precision 0.42.
  * Recall drops from 0.51 for failures 0.5–1 s ahead to 0.21 for failures 1.5–2 s ahead.
* **Threshold for warning before T310** (Phase 2 revision; `results/phase2_v2/taskb/pre_t310.md`). With the
  threshold tuned on all snapshots, where T310 dominates, the alarm almost never fired before T310 at H ≤ 1 s
  (recall ≤ 0.02). Tuning it on pre-T310 validation snapshots instead fixes that. One threshold applies to every
  snapshot, so no T310 state is needed at run time. History XGB, pre-T310 test snapshots:

  | H | threshold tuned on | precision | recall | F1 | alarms (share of all snapshots) |
  |---|---|---|---|---|---|
  | 2 s | all snapshots | 0.42 | 0.36 | 0.386 | – |
  | 2 s | **pre-T310 snapshots** | 0.34 | **0.58** | **0.426** | 25 % |
  | 1 s | all snapshots | 0.07 | 0.02 | 0.030 | – |
  | 1 s | **pre-T310 snapshots** | 0.06 | **0.29** | **0.091** | 15 % |

  * At H = 2 s the alarm now catches 0.69 of failures 1–1.5 s ahead and 0.41 of those 1.5–2 s ahead.
  * At H ≤ 1 s precision stays at 4–8 %: only 0.1–0.5 % of pre-T310 snapshots fail that soon, and PR-AUC is
    0.03–0.06. Near-term failures that have not yet started are barely predictable from these measurements.
  * On all snapshots the lower threshold raises recall (H = 2 s: 0.70 → 0.81) and lowers precision
    (0.62 → 0.52).
  * Models trained only on pre-T310 snapshots add nothing worth having: pre-T310 PR-AUC 0.365 vs 0.361 at
    H = 2 s, and much worse once T310 runs (PR-AUC 0.30 vs 0.90 at H = 0.5 s). The fix is the threshold.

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
   * Calibration's per-class bias restores the natural class prior, so after calibration the class-weighted
     model behaves much like an unweighted one, only with worse probabilities. Hence the shipped model is the
     unweighted one.
4. **Attempts opened automatically after an LTM switch are hard.** They are 9 % of test rows; history XGB scores
   macro-F1 0.206 on them vs 0.309 on trigger-opened LTM attempts. Leaving them out changes the overall score by
   at most +0.004.
   * Adding their origin as an input (`ctx__ltm_kept`, Phase 2 revision; `results/phase2_v2/m4/origin_feature.md`)
     changes nothing: every metric on every subset stays within the CI (shipped model on these attempts: cost
     0.775 → 0.772 ± 0.019). Paired over resampled test environments, the shipped model's overall cost changes
     by +0.0006 (−0.0009 to +0.0020); the class-weighted model gains a consistent but negligible −0.0017
     (−0.0032 to −0.0001, 0.3 %).
   * The model already knows the origin: every such attempt has "time since last handover" = 0.01 s, and no
     trigger-opened LTM attempt is below 0.2 s. They are hard because the UE has just switched cell (little
     post-switch history, 16 % PING_PONG), not because the model cannot tell them apart. The input is not
     shipped.

## Limitations

* **Simulated data only.** The simulator uses true speed/heading; real UEs report coarse estimates.
* **Rare classes are rare.** LTM has only 18 TOO_EARLY samples, and TOO_EARLY / WRONG_CELL come mostly from
  handover failures because T_store = 1 s and T310 = 1 s.
* **Hyper-parameters were tuned once on seed 0.** Neither CI covers that choice.
* **No transfer to unseen mechanisms.** The model does not extrapolate to a mechanism it has not seen.
* **Task B coverage.** Task B is LTM only at ISD 150 m. Its main tables (`taskb/tables.md`) use the threshold
  tuned on all snapshots; the pre-T310 operating point is in `taskb/pre_t310.md`.
* **Almost every TOO_LATE is avoidable, even under a strict rule.** The original coverage rule classed all of
  them AVOIDABLE because it took the best of all cells against Qout. Fix 5 (2026-12-09) re-checked this with
  other cells only, Qin, and a deadline at T310 start − preparation (relabel-only replay of every Phase 2
  episode; all 180k attempt labels reproduced exactly). 96–97 % stay AVOIDABLE, ~3 % are LATE_ONSET, none are
  coverage holes. The target had been usable for the configured TTT + preparation before T310 start in 59 % (A3),
  40 % (CHO) and 68 % (LTM) of the avoidable cases; the rest needed a faster trigger. For Phase 3 this means the
  failures are a decision-timing problem, not a coverage problem (`sim_v2/results_v2/avoidability/summary.md`).
* **Spec values to verify.** `ASSUMPTIONS.md` and `config/default.yaml` still carry TODO-VERIFY items,
  including Qout/Qin, T310 and the HOF threshold, which set the labels.

## For Phase 3

* Use `predictor.load("models/phase2_predictor")`. It is the v2 calibrated history-feature XGBoost trained on
  the natural class mix (`models/phase2_predictor_v1` is the v1 class-weighted model, kept for reference).
* Feed its **probabilities** to the controller, or use `decide()` for a cost-optimal label. **Do not take the
  argmax of `predict_proba`** as a decision: it rarely picks a rare class (seed-0 test macro-F1 0.355), while
  `decide()` gives cost 0.539. `predictor.json` records these numbers.
* To re-export the class-weighted model instead: `scripts/phase2_export_predictor.py --config
  config/phase2_v2.yaml --weighting balanced`.
* A useful warning horizon is beyond T310 (≈ 1–2 s). The gain from history is real but small. Most of the
  signal is in the current multi-cell picture and the mechanism parameters.

Deliverables are in `results/phase2_v2/`:
* `comparison_table.{csv,md}`
* `per_class.png`, `confusion_matrices.png`, `reliability.png`, `window_ablation.png`
* `generalization_table.{csv,md}`
* `m4/env_bootstrap.{csv,md}`, `m4/env_bootstrap_deltas.csv`
* `m4/origin_feature.{csv,md}` (LTM attempt origin as an input)
* `taskb/` (`pre_t310.{csv,md}`: threshold and models for warning before T310)
* `V1_VS_V2.md`
* the per-milestone folders `m1`–`m4`

Settings are in `config/phase2_v2.yaml`; assumptions in `ASSUMPTIONS.md`.

# Phase 4 M1 (part 1): PyTorch predictor that matches the XGBoost (2026-12-13)

Version: sim_v2 corrected (command_delivery = bler_curve); Phase 2 v2 data. Full table: `predictor/summary.md`;
per-seed: `predictor/runs.csv`. Code: `joint/predictor.py`, `scripts/train_joint.py --step predictor`.

## Model
- **Option A:** an MLP (181 → 256 → 256 → 5, ReLU, dropout 0.1) on the shipped XGBoost's 181 history and context
  features, standardised and clipped to ±8σ.
- **Distillation:** loss = 0.5 CE(true labels) + 0.5 KL(XGBoost || MLP).
  - The teacher is the XGBoost's out-of-fold probability for each training row (5 folds grouped by simulator
    seed, like the splits), calibrated by bias + temperature fitted on the reference run's validation outputs.
  - Out-of-fold, because in-sample XGBoost probabilities are over-confident.
- **Training:** Adam, lr 1e-3; early stopping on validation NLL; 14–24 epochs.
- **Scoring:** the same 5 Phase 2 partitions and the same scoring code as the reference. A re-fit XGBoost
  reproduced the saved Phase 2 predictions exactly.

## Result (test, mean ± 95 % CI over 5 seeds)
| | macro-F1 | PR-AUC SUCC | PP | TL | TE | WC | macro PR-AUC | ECE (temp.) | NLL (temp.) |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost (reference) | 0.344 ± 0.004 | 0.826 | 0.210 | 0.719 | 0.195 | 0.224 | 0.435 | 0.010 | 0.799 |
| **MLP, distilled** | 0.351 ± 0.008 | 0.828 | 0.213 | 0.726 | 0.197 | 0.233 | 0.440 | 0.009 | 0.792 |
| MLP, no distillation | 0.353 ± 0.005 | 0.825 | 0.207 | 0.722 | **0.188** | 0.232 | 0.435 | 0.011 | 0.797 |

**Acceptance.** Rule: each metric's mean is not below the reference's mean minus its CI half-width, and the
temperature-scaled ECE is ≤ 0.02.
- **Distilled MLP: PASS.** It is at least as good as the XGBoost on every metric, and slightly better on NLL and
  the TL / WC PR-AUC.
- **Without distillation: FAIL.** TOO_EARLY PR-AUC is 0.188, below the reference's lower bound of 0.190. It is
  the rarest class (961 of 148,098 samples), and the teacher's soft targets help most there.
- **Leakage:** the gains are small (≤ 0.009). Test rows are never used by the teacher or the MLP.

## Controller use (`joint/runtime.py`)
- **Which model:** the seed-0 distilled MLP (same partition as the shipped XGBoost), calibrated by bias +
  temperature like the XGBoost the Phase 3 controller used.
- **Features:** computed from the raw decision window by the same `predictor` code (fastfeat).
- **Round-trip test:** 400 test rows give the same logits to < 1e-3. When the MLP is unfrozen, gradients reach
  every layer (`tests_phase4/test_mlp_runtime.py`).

| Inference per decision (1 thread) | single | batch of 32 |
|---|---|---|
| XGBoost (features + trees) | 3.1 ms | 0.37 ms |
| MLP (features + MLP) | 1.2 ms | 0.19 ms |
| MLP forward pass only | | 0.01 ms |

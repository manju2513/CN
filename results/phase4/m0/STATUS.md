# Phase 4, milestone 0: status, go/no-go, gradient flow (2026-12-13)

Simulator: sim_v2, corrected (`handover.command_delivery: bler_curve`; identical to `sim_v2/config/corrected.yaml`,
which changes only that setting). Predictor: Phase 2 v2 (`models/phase2_predictor`).

## 1. Current state
**Phase 2 (v2, final).** Test, mean ± CI over 5 seeds:

| Predictor | macro-F1 | macro PR-AUC | cost / sample |
|---|---|---|---|
| History XGBoost, unweighted (shipped; used by Phase 3) | 0.344 ± 0.004 | 0.435 ± 0.002 | 0.539 |
| History XGBoost, class-weighted | 0.391 ± 0.003 | 0.417 ± 0.004 | 0.548 |
| Weighted-CE GRU (Phase 3 differentiable predictor) | about 0.357 | about 0.41 | 0.547 |

The spec quotes the v1 numbers (macro-F1 about 0.38, sequence models 0.34–0.35). v2 is final.

**Phase 3 (final).**
- **Best controller:** Double DQN with the XGBoost predictor (`dqn_pred`). The DQN without the predictor is close
  (−0.7 on A3, −0.15 on LTM, +0.1 on CHO).
- **PPO was not run;** only the bandit and the DQN were trained.

Cost per UE-minute on 40 evaluation episodes per mechanism:

| | LTM | CHO | A3 |
|---|---|---|---|
| Two-stage DQN (`dqn_pred`) | 22.87 ± 0.26 | 14.60 ± 0.23 | 23.37 ± 0.27 |
| Oracle static, tuned per scenario | 22.43 ± 0.55 | 15.06 ± 0.51 | 22.81 ± 0.68 |
| Bayesian optimisation, tuned per scenario | **22.38 ± 0.56** | **12.71 ± 0.52** | **22.78 ± 0.62** |
| Rule-based MRO | 28.02 ± 0.64 | 21.32 ± 0.68 | 25.00 ± 0.65 |
| Default | 27.44 ± 0.70 | 20.33 ± 0.66 | 25.73 ± 0.61 |

## 2. Go/no-go: does two-stage RL beat the strongest baseline in any scenario?
**No.** Per scenario, two-stage is compared with the best of oracle static, Bayesian optimisation and MRO, using a
paired difference over 5 evaluation episodes with a 95 % CI. Table: `go_no_go.csv`.

| Mechanism | better | tie | worse |
|---|---|---|---|
| LTM | 0 | 3 (120 km/h ISD 150; 30 and 60 km/h ISD 100) | 5 |
| CHO | 0 | 0 | 8 (by 0.3–4.4; Bayesian optimisation wins every scenario) |
| A3 | 0 | 4 (120 km/h both ISDs; 30 km/h ISD 150; 60 km/h ISD 100) | 4 |

- **Against the deployable baselines it is much better.** It beats MRO by 0.9–15.6 in every scenario except
  3 km/h, where every controller costs under 0.5.
- **Where it ties the tuned statics:** in some 30/60/120 km/h scenarios on LTM and A3, not on CHO.
- **Why the tuned statics are hard to beat:** they are oracles in one respect. They are tuned separately for
  each scenario, knowing its speed and ISD, on that scenario's tuning seeds. The DQN runs one policy for all
  scenarios.

## 3. Gradient flow (`tests_phase4/test_gradient_flow.py`, passing)
**Setup.**
- Agent: the trained Phase 3 DQN that uses the GRU predictor (`m4/runs/pred_torch/seed0`).
- Loss: controller-only Huber TD loss, with no prediction term.
- Inputs: 64 synthetic decision windows. The other features are drawn from their training distribution.

**Results.**
- **Predictor unfrozen:** every predictor weight gets a finite, non-zero gradient.
- **Predictor frozen:** no predictor gradient at all.

| Gradient L2 norm | range |
|---|---|
| Predictor layers (GRU, context, head) | 1.1e-3 to 3.6e-2 |
| Q-network layers | 4.3e-2 to 2.5 |

**Caveat for E2E.** The controller loss reaches the predictor about 50–100× more weakly than it reaches the
Q-network. With the spec's predictor learning rate of 0.1× the controller's, the decision signal will be weak
next to the λ·CE term, so it needs watching in M2.

## 4. Other differences between the spec and the repo
- **The predictor to match in Step 1:** the XGBoost Phase 3 used is the unweighted one (macro-F1 0.344, PR-AUC
  0.435). The class-weighted one has a higher macro-F1.
- **RLF coverage class (AVOIDABLE / MARGINAL / UNAVOIDABLE):**
  - The simulator already labels it.
  - The Phase 3 evaluation does not output it, and adding it means extending `controller/evaluate.py` (Phase 3
    code).
  - On dense grids, about 96–97 % of TOO_LATE are AVOIDABLE (Phase 2, fix 5).
- **Throughput, interruption, signalling and CHO reserved resources** are already in every evaluation row.
- **Bootstrap over evaluation environments:** each mechanism has 40 (8 scenarios × 5 seeds).

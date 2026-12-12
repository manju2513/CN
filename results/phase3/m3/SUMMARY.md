# Phase 3 milestone 3: learned controllers on A3, LTM and CHO

Setup: config/phase3.yaml `m3.agents` (lr 1e-4, 20 rounds x 10 episodes, Huber delta 10; DQNs discount by elapsed
time, gamma 0.9 per 2 s; see ASSUMPTIONS.md and results/phase3/m3_diag/DIAGNOSIS.md for why). 5 training seeds per
agent. Evaluation seeds 200000+ only (disjoint from training 100000+, validation 400000+, normaliser 300000+).
Per-mechanism tables: `<mech>/comparison.md` (their heading still reads "milestone 2"; same format).

## Paired comparison (dqn_pred minus controller; cost per UE-min; mean +- 95 % t-interval)
16 episodes = the 2 evaluation seeds per scenario that every controller ran (agents: averaged over 5 training
seeds). Negative = DQN better.

| vs | A3 | LTM | CHO |
|---|---|---|---|
| default | -2.44 +- 1.12 | -4.56 +- 1.77 | -5.53 +- 2.67 |
| MRO | -1.79 +- 1.06 | -5.08 +- 1.95 | -6.40 +- 3.10 |
| predictor rule | -1.51 +- 1.02 | -6.04 +- 2.10 | -6.64 +- 2.85 |
| Huang et al. (CHO only) | | | -5.53 +- 2.67 |
| base paper (M2) / fixed | -3.72 +- 1.93 / -2.26 +- 1.39 | | |
| bandit (pred) | -13.75 +- 4.22 | -11.56 +- 4.00 | -7.82 +- 3.14 |
| oracle static grid (per scenario) | +0.57 +- 0.39 | +0.64 +- 0.38 | -0.26 +- 0.45 |
| Bayesian opt. (per scenario) | +0.68 +- 0.35 | +0.64 +- 0.37 | +1.74 +- 0.78 |
| dqn_nopred | -0.63 +- 0.78 | -0.08 +- 0.16 | +0.10 +- 0.16 |

Mean cost on those 16 episodes, dqn_pred: A3 22.87, LTM 22.60, CHO 14.46.

## Findings
1. The DQN beats every adaptive baseline (default, MRO, predictor rule, Huang, base paper) on all three mechanisms.
2. It does NOT beat the best static setting tuned separately per scenario (Bayesian optimisation): it is 0.6-1.7
   worse. Those baselines know the scenario (speed, ISD) and were tuned on 2 x 8 training episodes; the DQN uses one
   policy for all scenarios. Not a leakage concern: RL is not better than the strong baselines.
3. The predictor adds nothing measurable: dqn_pred vs dqn_nopred is within noise on every mechanism.
4. Bandits (gamma 0) are worst on every mechanism: one-step credit is not enough.
5. CHO: Bayesian optimisation (12.7) beats the oracle grid (14.7) because it searches prep offset down to -4 dB,
   outside the grid's {-2, 0, 2}.

## Open issues for M4
- Huang et al. baseline is nearly inactive: identical to default on 30 of 40 evaluation episodes (max difference
  0.31); all tuned thresholds 0.3-0.7 give about the same cost. It is reproduced from the idea only
  [TODO-VERIFY]; to investigate (does P(TOO_LATE) at CHO decisions ever reach the threshold?) before the report.
  Changing it needs the user's OK.
- Learned controllers use 2 evaluation seeds per scenario per training seed, baselines 5 (config).
- 3 km/h: DQN slightly worse than default (0.1-0.4 vs 0.1), negligible in absolute terms.

# M3 diagnosis: why the A3 DQN stops near default cost (2026-12-09/10)

All runs: dqn_pred (Double + dueling DQN, predictor state), A3, training seed 0. Cost = Phase 2 outcome costs per UE-min.

## 1. Longer training (12 -> 40 rounds; the 12-round M3 trial runs are kept in a3/old_m3_r12, lr 1e-3, 1-step)
Validation cost (4 episodes) is flat from round ~15: 24.1-27.7, mean 25.0 over rounds 15-39 (default 25.9,
oracle static 22.8 on the same 4 seeds). Training loss flat at ~1.2; replay full (200k) from round 18.

## 2. Capability of the action space (tuning seeds, 8 scenarios x 2 episodes; `diag_capability.csv`)
| controller | cost |
|---|---|
| oracle_static | 21.43 +- 0.80 |
| steer_to_oracle (main RL action set, per-UE one step per decision toward the oracle setting) | 21.80 +- 0.74 |
| dqn after 40 rounds | 24.34 +- 0.83 |
| default | 24.81 +- 0.87 |
| dqn after 12 rounds | 26.28 +- 0.83 |
The relative per-UE action set can reach oracle-level cost (gap 0.4); the state contains speed and the current
parameters. So the gap is in learning, not in the action space or state.

## 3. Learning-rate and n-step variants (20 rounds, 8 validation episodes = one per scenario)
Reference on these 8 validation seeds: default 26.30, oracle static 23.33, 40-round DQN (lr 1e-3) 25.23.
| variant | val cost, rounds 13-19 (4 checks) | final (round 19) | loss |
|---|---|---|---|
| lr 1e-4, 1-step | 25.6-26.8 | 25.46 | ~1.3 |
| lr 1e-3, 3-step | 28.0-29.9 | 29.43 | ~2.2 |
| lr 1e-4, 3-step | 31.3-33.5 | 32.59 | ~2.0 |
Lower lr: same level as lr 1e-3, reached in fewer rounds. n-step returns make it WORSE (above default):
longer returns add variance. Reading: per-decision rewards are noisy (rare 4-5 cost outcomes dominate; mean reward
~ -1 per decision), and the agent's value estimates are noise-limited, not horizon-limited.

## Corrections (2026-12-10)
- Section 3's "lr 1e-4: same level in fewer rounds" is NOT established: the two learning rates were validated on
  different episode sets, one seed each. The noise explanation is likewise a hypothesis, not a measurement.
- Likely cause not considered above: huber_delta = 1. Over 173,043 saved A3 dqn_pred transitions the mean reward
  is -1.43, but the constant minimising Huber(delta = 1) is -0.42 (delta 5: -1.43). Rewards reach -11.6 and
  28 % are below -1.5, so the loss under-weights failures relative to ping-pong. It may affect the base-paper
  baseline too (same loss). Effect on final cost NOT yet tested.

## 4. Loss test: huber_delta 10 vs 1 (A3, lr 1e-4, 20 rounds, 2 training seeds; `huber_test.csv`)
16 tuning-seed episodes per agent (cost per UE-min): default 24.81, oracle 21.43 (picked on these seeds, so
optimistic); delta 1: 24.79 / 26.04; delta 10: 32.40 / 28.92. Not a fix on its own. By speed, delta 10 is at oracle
level at 30 km/h (8.2-8.7 vs 8.14; 11.4 vs 10.9) but far worse at 120 km/h (83.5-91.8 vs oracle 53.2 at ISD 100).

## 5. Cause: the training objective is per DECISION, the score is per MINUTE
Training discounts by gamma = 0.9 per decision, and the agent controls how often it is asked: while a handover is
being held back it is asked again every 0.5 s. Credited costs match the scored ones (no accounting error).
One episode each (seed 0 agents, first tuning seed), 120 km/h, ISD 100:
| controller | cost per decision | cost per UE-min | decisions | TTT used (median) |
|---|---|---|---|---|
| default | 2.39 | 62.0 | 1456 | 160 ms |
| oracle static | 2.04 | 55.3 | 1545 | 40 ms |
| DQN delta 10 | 1.83 | 92.2 | 2746 | 1280 ms |
The delta-10 DQN is best per decision and worst per minute: it delays handovers (750 RLFs with no attempt), which
spreads the cost over more decisions. (Cost per decision includes the small penalties.) Proposed, NOT tested:
discount by elapsed time, gamma^(dt / dt_ref), plus delta 10.

## 6. Elapsed-time discount + huber_delta 10 (A3, dqn_pred, 20 rounds; `time_test.csv`)
Same 16 tuning-seed episodes (cost per UE-min). Paired difference, mean +- 1.96 SE over episodes.
| controller | cost | vs default | vs oracle static | 120 km/h ISD100 / ISD150 |
|---|---|---|---|---|
| default | 24.81 | | | 60.4 / 53.5 |
| oracle static (picked on these seeds) | 21.43 | | | 53.2 / 49.4 |
| time, lr 1e-4, seed 0 | 23.57 | -1.24 +- 0.78 | +2.14 +- 0.82 | 57.5 / 52.2 |
| time, lr 1e-4, seed 1 | 22.23 | -2.58 +- 1.08 | +0.80 +- 0.33 | 53.7 / 50.6 |
| time, lr 1e-3, seed 0 | 23.42 | -1.39 +- 0.67 | +1.99 +- 0.95 | 59.0 / 53.2 |
| time, lr 1e-3, seed 1 | 23.73 | -1.08 +- 0.94 | +2.29 +- 0.96 | 56.2 / 54.9 |
All four beat default; the 120 km/h collapse of section 4 is gone (83.5-91.8 -> 53.7-57.5 at lr 1e-4), which supports
section 5. None reaches the oracle static. Learning rates are not distinguishable (2 seeds each).
Tuned on the same seeds: best MRO 24.03, best predictor rule 23.66.
NOT tested: time discount with huber_delta 1, agents without predictor, bandits, LTM/CHO, evaluation seeds.

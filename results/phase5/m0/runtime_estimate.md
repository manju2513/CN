# Phase 5 M0: runtime estimate

Measured on this PC: 40 episodes (every method type x 2 new-condition scenarios x 3 mechanisms) in one pool of 11 workers: batch wall 4.3 min. Effective cost per episode = mean episode wall time under full load / workers.

| Mech | Method (timing class) | Episode wall s (11 in parallel) | Effective s / episode | ms / decision |
|---|---|---|---|---|
| a3 | base_paper_fix | 59 | 5.4 | 6.74 |
| a3 | default | 49 | 4.4 | 0.01 |
| a3 | dqn_nopred | 50 | 4.5 | 1.13 |
| a3 | dw | 48 | 4.4 | 3.06 |
| a3 | dw_shield | 45 | 4.1 | 3.66 |
| a3 | mro | 59 | 5.4 | 0.01 |
| a3 | predictor_rule | 44 | 4.0 | 4.96 |
| cho | default | 52 | 4.7 | 0.03 |
| cho | dqn_nopred | 52 | 4.7 | 1.02 |
| cho | dw | 57 | 5.2 | 2.85 |
| cho | dw_shield | 60 | 5.5 | 4.61 |
| cho | huang | 60 | 5.5 | 4.21 |
| cho | mro | 91 | 8.3 | 0.00 |
| cho | predictor_rule | 67 | 6.1 | 6.14 |
| ltm | default | 56 | 5.1 | 0.01 |
| ltm | dqn_nopred | 60 | 5.4 | 0.84 |
| ltm | dw | 67 | 6.0 | 2.32 |
| ltm | dw_shield | 69 | 6.3 | 3.17 |
| ltm | mro | 104 | 9.4 | 0.00 |
| ltm | predictor_rule | 76 | 6.9 | 5.71 |

| Design | Final-test episodes | Hours | Per-scenario baseline tuning episodes (grid + BO) | Hours | Total hours |
|---|---|---|---|---|---|
| full | 36450 | 53.1 | 41580 | 54.8 | 107.8 |
| reduced | 20750 | 30.3 | 29020 | 38.8 | 69.1 |
| minimal | 14650 | 21.9 | 16820 | 22.4 | 44.3 |

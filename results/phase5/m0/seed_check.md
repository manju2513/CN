# Phase 5 M0: final-test seed overlap check

Final-test seeds: 450 (90 scenarios x 5), 900000..989004. Result: **PASS**.

| Checked against | Development seeds / range | Shared with final test |
|---|---|---|
| episode_indexes (observed) | 312 seeds, 1000..70129 | 0 |
| episode_csvs (observed) | 352 seeds, 1000..207004 | 0 |
| job_caches (observed) | 66 seeds, 100000..407007 | 0 |
| sim_v2 default seed (observed) | 1 seeds, 12345..12345 | 0 |
| p3_tuning (formula) | 100000..107001 | 0 |
| p3_p4_agent_training (formula) | 150000..190329 | 0 |
| p3_p4_evaluation (formula) | 200000..207004 | 0 |
| p3_normaliser (formula) | 300000..300003 | 0 |
| p3_validation (formula) | 400000..407003 | 0 |
| all observed development seeds < development_max (500000) | — | 0 above |
| formula ranges < development_max | — | 0 above |

Phase 5 seed blocks (inclusive): final_test 900000..989004, tuning 800000..889001, timing 700000..789004, legacy 990000..990004; disjoint: True.

Trajectories: 450 final-test environments, 450 distinct trajectory fingerprints; 56 Phase 3/4 evaluation and tuning environments regenerated, 0 shared fingerprints.

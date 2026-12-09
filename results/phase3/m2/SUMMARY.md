# Phase 3 milestone 2: baselines on A3 (2026-12-09)

Full tables: [a3/comparison.md](a3/comparison.md). Every controller ran on the same 8 scenarios (speeds 3 / 30 /
60 / 120 km/h × ISD 150 / 100 m, 50 UEs, 60 s) and the same 5 evaluation seeds per scenario. Every baseline
choice was made on separate tuning seeds. Total cost = Phase 2 outcome costs per UE-minute; overall = mean of
per-scenario means ± 95 % CI.

| Controller | Total cost | vs default | Too-late | Ping-pong | HO / UE-s |
|---|---|---|---|---|---|
| Default (offset 2 dB, TTT 160 ms) | 25.73 ± 0.61 | — | 4.05 | 0.44 | 0.138 |
| Oracle static (grid per scenario) | 22.81 ± 0.68 | −11.4 % | 3.27 | 1.05 | 0.185 |
| Bayesian optimisation (per scenario) | **22.78 ± 0.62** | −11.5 % | 3.34 | 0.95 | 0.179 |
| Rule-based MRO (tuned steps) | 25.00 ± 0.65 | −2.9 % | 3.53 | 0.97 | 0.172 |
| Predictor + hand rule (tuned) | 24.62 ± 0.60 | −4.3 % | 3.52 | 1.06 | 0.175 |
| Base paper DQN, corrected (5 seeds) | 27.15 ± 0.37 | +5.5 % | 4.21 | 0.20 | 0.108 |

## Findings

1. **Static tuning per scenario is a strong baseline.** The best settings are short TTT (40 ms) with a low
   offset at 30–120 km/h, and a longer TTT (128–320 ms) at 3 km/h. They trade too-late failures for more
   ping-pongs, which is cheaper under the cost matrix. BO reaches the grid oracle's cost with 20 instead of
   54 evaluated settings. This is the bar milestone 3's agents must beat.
2. **Leakage check.** The oracle's tuning-seed costs are lower than its evaluation-seed costs in every
   scenario (the optimism of picking the best of 54), and it still beats the default on evaluation seeds in
   every scenario. Settings vary sensibly with speed. Nothing suggests leakage.
3. **Per-UE / per-cell rules gain little.** MRO and the predictor rule each recover about a quarter to a
   third of the static-tuning gain. With one rule for all scenarios they cannot reach the per-scenario
   optimum.
4. **The corrected base-paper DQN did not learn and is worse than the default.** Validation cost stayed flat
   at 25–27 over all 12 rounds for all 5 seeds. Its greedy policy is spread over high HOM (3–8 dB) and long
   TTTs, while the oracle shows that low HOM and short TTT are best. Likely causes:
   - 102 absolute actions with about 1 % of the data each;
   - noisy per-event rewards;
   - plain DQN's max over noisy, under-sampled Q-values (overestimation).

   It hands over late: fewer ping-pongs but more RLFs (4.95 vs 4.20 per UE-min). This is the faithful
   correction of their design (bugs 1–8 fixed, nothing else changed); it is reported, not tuned until it
   wins. Our milestone 3 agents use 15 relative actions starting from the default and Double DQN, which
   address these causes; whether that is enough is measured there.

## Run

`python scripts/run_baselines.py --mech a3`: tuning 12:37–14:31, base-paper training and evaluation 19:28–20:36
(paused once and resumed from checkpoints). Log: [a3/run_log.txt](a3/run_log.txt).

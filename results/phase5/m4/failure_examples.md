# M4 failure analysis: example traces

Source: `scripts/phase5_m4_failures.py` with `config/phase5_m4.yaml` (`failures`), at commit 5ac3930 plus the
uncommitted M4 scripts. Outputs:

- `failure_cases.csv`: one row per case and method, giving the cost on re-run, the M1 cost and shield counters.
- `failure_events.parquet`: every labelled handover attempt and every RLF after warm-up.
- `permutation_importance.csv`
- Figure: `paper/figures/fig_failure_cases.pdf`

The cases were chosen by rule, from the M1 per-environment means of training seed 0. No case was picked by hand.
Each case's environment was re-run for four methods: DW + shield, two-stage, BO static and the 3GPP default.
**All 20 re-runs reproduce the M1 cost exactly** (`rerun_matches_m1`).

These are single environments with one training seed. They show *how* the methods differ in a given environment;
they are not evidence of the size of an effect. M1 gives the effect sizes.

## Costs per UE-minute

| Case | Environment (seed) | DW + shield | Two-stage | BO static | 3GPP default |
|---|---|---|---|---|---|
| LTM, DW best | v120, ISD 150 m, load 0.5, Manhattan (953002) | 35.47 | 40.00 | **35.00** | 40.82 |
| LTM, DW worst | v60, ISD 200 m, load 1, Manhattan (987002) | 29.31 | 28.16 | **27.86** | 33.80 |
| CHO, DW best | v60, ISD 200 m, load 1, RWP (942000) | **17.85** | 19.49 | 19.04 | 29.78 |
| LTM, 3 km/h, DW worst vs default | v3, ISD 200 m, load 0.75, RWP (925002) | 0.33 | 0.14 | 0.14 | **0.08** |
| CHO, shield busiest | v120, ISD 100 m, load 1, RWP (933003) | 36.43 | 37.44 | **36.06** | 50.85 |

## Labelled outcomes per episode

Abbreviations: TL = too late, WC = wrong cell, PP = ping-pong, HO = handover. Avoidable RLF counts RLFs labelled
AVOIDABLE.

| Case | Method | Executed HO | TL | WC | PP | Avoidable RLF |
|---|---|---|---|---|---|---|
| LTM, DW best | DW + shield | 1032 | 258 | 49 | **164** | 261 |
| | Two-stage | 1164 | 258 | 64 | 250 | 261 |
| | BO static | 1014 | 256 | 51 | 153 | 260 |
| | 3GPP default | 846 | 316 | 68 | 118 | 320 |
| LTM, DW worst | DW + shield | 667 | 230 | 36 | **98** | 235 |
| | Two-stage | 649 | 231 | 31 | 78 | 232 |
| | BO static | 608 | 234 | 27 | 71 | 236 |
| | 3GPP default | 586 | 274 | 43 | 89 | 275 |
| CHO, DW best | DW + shield | 615 | **136** | 46 | 21 | **137** |
| | Two-stage | 584 | 152 | 42 | 24 | 156 |
| | BO static | 540 | 154 | 40 | 17 | 155 |
| | 3GPP default | 727 | 208 | 87 | 53 | 207 |
| LTM, 3 km/h | DW + shield | 119 | 1 | 0 | **6** | 1 |
| | Two-stage | 137 | 1 | 0 | 1 | 1 |
| | BO static | 117 | 1 | 0 | 1 | 1 |
| | 3GPP default | 160 | 0 | 0 | 2 | 0 |
| CHO, shield busiest | DW + shield | 800 | 291 | 98 | 6 | **289** |
| | Two-stage | 754 | 313 | 84 | 5 | 312 |
| | BO static | 848 | 270 | 115 | 15 | 270 |
| | 3GPP default | 788 | 404 | 122 | 29 | 403 |

## What the traces show

1. **On LTM, DW's gain is almost all ping-pong.**
   - In the best LTM environment, DW + shield and two-stage have the same TL (258) and the same avoidable RLFs
     (261).
   - The 4.5-point cost gap comes from 86 fewer ping-pongs and 15 fewer wrong-cell handovers.
   - Panel (b) of the figure follows one UE (UE 18). Under two-stage it has 17 ping-pongs, mostly a burst between
     two cells at 30–36 s. Under DW + shield, on the same trajectory, it has 2.
   - This fits the M1 aggregate: on LTM, DW does *not* lower avoidable RLFs vs two-stage (H2 not supported). Its
     lower cost comes from fewer ping-pongs.
   - BO static gets the same ping-pong level (153) with fixed per-scenario parameters. So in this environment, the
     learned policy matches a well-tuned static setting; it does not beat it.

2. **DW's worst LTM case is the same mechanism in reverse.**
   - At 60 km/h, full load, DW + shield makes 20 more ping-pongs than two-stage (98 vs 78) and 5 more wrong-cell
     handovers.
   - TL and avoidable RLFs are unchanged.
   - The joint policy swaps parameters more aggressively, and in some environments that churn creates ping-pongs.

3. **On CHO, the gain is in the failure type the claim targets.**
   - DW + shield has 16 fewer TL than two-stage and 19 fewer avoidable RLFs, while executing 31 more handovers.
   - This is the pattern the claim describes: fewer avoidable failures, at the price of more handovers.
   - It matches the M1 CHO result, where H2 (avoidable RLF) is supported.
   - BO static has more TL here (154) than DW + shield, but fewer ping-pongs.

4. **At 3 km/h, the learned controllers add needless handovers.**
   - The absolute costs are tiny (below 0.4 per UE-minute), so percentage gaps there are not meaningful.
   - Still, DW + shield's extra cost is six ping-pongs from two UEs. UE 6 bounces 8 → 29 → 8 → 29 within one second.
   - Slow UEs give the predictor little signal, so the joint policy's parameter changes add handovers that are not
     needed.
   - The M1 heat map shows the same: 3 km/h cells have the largest relative swings in both directions.

5. **The shield is most active in dense, fast CHO.**
   - At 120 km/h with ISD 100 m, the shield steps in on 682 of 2,885 decisions (24 %).
   - DW + shield has 23 fewer avoidable RLFs than two-stage, but 14 more wrong-cell handovers.
   - BO static is cheaper still (36.06), with even fewer avoidable RLFs (270) but more ping-pongs and wrong-cell
     handovers.
   - So even where the shield is busiest, it does not beat a scenario-tuned static setting.

## Which inputs the predictor uses (permutation importance)

Method: each feature group of the two-stage MLP (`mlp_distill_s0`) is shuffled across the Phase 2 test rows
(n = 26,125), 5 repeats. The table shows the drop in argmax macro-F1 (base 0.349).

| Feature group | Features | Macro-F1 drop (± std) |
|---|---|---|
| Serving cell (L1, L3, SINR statistics) | 21 | 0.079 ± 0.005 |
| Mechanism and parameters (ctx__) | 21 | 0.066 ± 0.005 |
| Target minus serving | 21 | 0.061 ± 0.003 |
| Target cell | 22 | 0.043 ± 0.003 |
| Neighbours 1–4 | 84 | 0.043 ± 0.003 |
| UE speed and heading | 3 | 0.009 ± 0.003 |
| Best margin | 7 | −0.001 ± 0.002 |
| Handover history | 2 | −0.002 ± 0.002 |

- The predictor relies on radio levels and on the configured mechanism and parameters.
- Handover history and the best-margin summary add nothing beyond the other groups. That is consistent with
  ping-pongs being hard to predict from the history features.
- The mechanism and parameter context matters. So the same radio state maps to a different failure risk under
  different (TTT, offset) settings. This is what lets DW's policy use the predictor's output when it chooses
  parameters.
- **Caveat:** groups are correlated (for example, target and target-minus-serving). Shuffling one group
  understates the value of information that another group also carries.

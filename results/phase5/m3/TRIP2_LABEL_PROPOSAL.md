# Phase 5 M3: NUWiNS trip2 contents and proposed label mapping (20 Dec 2026)

**Status: proposal only. No labels have been built and no experiment has been run. This
needs the user's approval, because it defines labels (spec: ask before changing labels).**

## Data read

- Source: `trip2_2023_all_df.tar.gz` (222,222,393 bytes). SHA256 matches the record.
  Boston–Chicago, May 2023.
- Loading: streamed through the restricted unpickler (`phase5/safe_pickle.py`); no other
  objects were allowed.
- Read **1,000 of 1,064 runs (94 %)**.
  - The stream stops at run 1,000 because a later run refers back to an object the
    memory-saving step had already dropped.
  - Reading the last 64 runs needs either more memory or a second pass that starts there.
    Not done yet.
- Compact table: 1,652,375 rows, 37 columns (`scripts/phase5_m3_extract_nuwins.py`). Rows are
  every 0.1 s, but the radio KPIs update about once per second.

## What is in it (1,000 runs; events counted once, from the combined LTE/NR event column)

| Item | AT&T | T-Mobile | Verizon | Total |
|---|---|---|---|---|
| LTE handovers (source → target from `Handover_LTE`) | 2,579 | 883 | 1,556 | 5,018 |
| 5G handovers (`Handover_5G`: NSA PSCell changes plus SA MCG handovers) | 2,758 | 1,915 | 1,670 | 6,343 |
| LTE handover failure | 6 | 1 | 4 | 11 |
| NR MCG handover failure (SA) | 0 | 1 | 0 | 1 |
| T310 expiry (RLF) | 3 | 0 | 1 | 4 |
| RRC re-establishment (all causes) | 27 | 16 | 41 | 84 |
| SCG failures (synchReconfigFailureSCG, SCG modification/addition failure) | 142 | 83 | 52 | 277 |

| Measurement | Availability |
|---|---|
| Serving LTE RSRP/RSRQ/SINR | per KPI sample (≈1 s) |
| Serving 5G SS-RSRP/RSRQ/SINR | per KPI sample (≈1 s) |
| 5G neighbours | top-1 present on 82 % of 5G samples; top-2 also present |
| LTE neighbours | only inside LTE measurement reports (24,132 reports, event-triggered) |
| GPS speed | about 7 % of rows |

Ping-pong (return to the source cell, same technology, same run):

| Window | Count | Share of handovers |
|---|---|---|
| 1 s (our `labeling.t_pingpong_s`) | 716 | 6.3 % |
| 5 s | 1,632 | 14.4 % |
| 15 s (window used in the NUWiNS paper) | 2,380 | 20.9 % |

## Proposed label mapping

Apply this to every handover in `Handover_LTE` and `Handover_5G`. Use our simulator's own
windows: `t_store_s = 1.0` and `t_pingpong_s = 1.0` (config/default.yaml).

| Our label | Rule on the real traces |
|---|---|
| PING_PONG | the next handover of the same technology goes back to the source cell within `t_pingpong_s` |
| TOO_EARLY | a failure (handover failure, T310 expiry, re-establishment, or SCG failure for the 5G leg) within `t_store_s` after handover completion, after which the UE is served by the **source** cell again |
| WRONG_CELL | as TOO_EARLY, but the UE is next served by a **third** cell |
| TOO_LATE | a failure *not* preceded by a handover within `t_store_s`, while a neighbour was stronger than the serving cell in the last measurement (5G top-1 neighbour, or the LTE measurement report). This is attached to the serving cell at that moment, with no handover row. |
| SUCCESS | everything else |

## Limits to state in the paper

1. **Failures are rare and mostly on the secondary (5G) leg.** There are about 100 primary-cell
   failures in total against 11,361 handovers. Real TOO_EARLY / WRONG_CELL / TOO_LATE counts
   will be in the tens. Predictor transfer can only be judged on SUCCESS vs PING_PONG with
   any power, plus SCG-leg failures as a separate, clearly labelled class.
2. **Different mechanism.** These are commercial A3/A5/B1 handovers and NSA PSCell changes,
   not CHO or LTM. M3 can test the failure-type *predictor*, not the decision-focused
   *controller*.
3. **Coarser and different inputs.** Inputs come about once per second, against 10 ms in the
   simulator. There are only the top-2 5G neighbours, and LTE neighbours come only from
   event-triggered reports. So the predictor's features must be rebuilt from the closest
   real fields:
   - serving RSRP/RSRQ/SINR
   - best-neighbour RSRP and its gap to the serving cell
   - their recent slopes
   - speed, where present

   This mapping is itself a choice to report.
4. **Partial trip.** 94 % of trip2 runs, one operator mix, one route. Trips 1, 3 and 4 were not
   downloaded.

## Proposed M3 plan once approved

1. Build labels with the rules above. Save a label table with counts per class and operator.
2. **Zero-shot:** apply the frozen Phase 5 predictor to the real features. Report macro-F1,
   per-class recall and the confusion matrix, with bootstrap CIs over runs.
3. **Fine-tune on 10 % / 25 % of runs:** split by run so that no run is in both the training
   and test sets. Use 5 split seeds, and use the same test runs for every arm.
4. **Trace-driven replay:** supporting evidence only. Replay real serving and neighbour series
   through the A3 rule with the operator's logged offsets, compare predicted with logged
   outcomes, and do not claim controller gains from it.

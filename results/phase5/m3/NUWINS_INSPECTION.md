# Phase 5 M3: inspection of the NUWiNS processed bundle (20 Dec 2026)

Source: Zenodo 10.5281/zenodo.23677824, CC BY 4.0, file `processed_bundle_medium.tar.gz`
(128,843,627 bytes), downloaded with the user's approval.

| Check | Result |
|---|---|
| SHA256 | `8d9a4a3b…a3eb`, matches the record's SHA256SUMS.txt |
| Archive paths | 32 entries under `bundle_medium/`, no absolute or `..` paths; 1.3 GB extracted |
| Pickle imports (scanned with `pickletools`, nothing executed) | only `numpy` dtype/scalar/ndarray reconstructors, `pandas` DataFrame/Index/BlockManager, `builtins.slice`, `collections.Counter` |
| Loading | restricted unpickler that allows exactly those names and nothing else |

Local copy: `data_external/nuwins/` (git-ignored; not part of the repository).

## What the bundle contains

It is the paper's **aggregate** tier, not per-handover traces:

- `events/ho_event_counts.pkl`: counts of reporting events and failures per operator. Failures:
  AT&T 1,006; Verizon 972; T-Mobile 450 (2,428 total), split into:
  - SCG failure (527 / 399 / 278)
  - "LTE HO 5G drop" (471 / 556 / 138)
  - 5G dropped (8 / 17 / 34)

  Handover-triggering events: A3 ≈ 30.9k, B1 ≈ 8.4k, A5 ≈ 3.9k.
- `diversity/measurement_report_data_trip*.pkl`, `aggressiveness/*`: the operators' A1–A6/B1/B2
  configurations (offset, hysteresis, thresholds, TTT, trigger quantity) by trip, band and
  region.
- `rsrp/rsrp_freq_dict_*.pkl`: 171 runs per operator per trip. Each run is a 1 s time
  series of **serving-cell** LTE RSRP/RSRQ, 5G SS-RSRP/RSRQ, NR frequency, technology and
  throughput bytes. There are **no neighbour measurements and no handover flags**.

## What this means for M3

- **Predictor transfer is not possible from this bundle.** The predictor needs serving and
  neighbour measurements around each handover decision, plus an outcome label.
- **Per-run merged traces** (`trip*_all_df.tar.gz`) do have these:
  - neighbour RSRP/RSRQ/SINR
  - `Handover_5G` / `Handover_LTE` flags
  - measurement reports
  - RRC signalling, from which SCG failures and drops can be located

  The smallest is **trip2** (Boston–Chicago, May 2023): 222.2 MB download, about 7.3 GB once
  unpacked, 1,064 runs.
- **Failure types in the real data**, compared with ours:

  | Real data | Closest match in our labels |
  |---|---|
  | SCG failure, 5G dropped | failure on the 5G leg (TOO_LATE-like, for NSA secondary cells) |
  | LTE HO 5G drop | a 5G leg lost at an LTE handover |
  | Ping-pong | can be derived from the serving-cell sequence and our 1 s minimum stay |
  | Too-early, wrong-cell | can be derived only if failures can be placed shortly after a handover, with the next serving cell known |

  These are NSA secondary-cell failures, not the primary-cell RLFs our simulator labels.
  Any mapping is a label change and needs the user's approval.

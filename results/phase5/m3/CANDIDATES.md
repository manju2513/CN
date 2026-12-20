# Phase 5 M3: public real-data candidates (checked 20 Dec 2026)

The IIT Madras dataset is not public yet (see AVAILABILITY.md). Nothing below has been
downloaded. Facts come from the dataset pages and papers; items marked "not stated" were
not confirmed.

| Dataset | Access | Licence | Tech / place | Size | HO events | Failure info | Fit |
|---|---|---|---|---|---|---|---|
| **NUWiNS CoNEXT'26** "Too Many Reports, Too Few Handovers" — Zenodo 10.5281/zenodo.23677824 | open, direct download | **CC BY 4.0** (Zenodo) | LTE + 5G NSA/SA, AT&T / T-Mobile / Verizon, US cross-country, XCAL Solo, 2022–24 | 17,771 runs, 16.5 M rows (1 s); paper: 48,426 HOs, 239k reporting events; 3.0 GB compressed | yes: executed-HO flags, measurement reports, A1–A6/B1/B2 events, meas config (offset, hysteresis, TTT) | partial: 5G→LTE fallbacks from SCG failure / drop discussed; no RLF or ping-pong column named | **best** |
| **Bangladesh LTE pilot** (Data in Brief 2026) — Mendeley 10.17632/n2pvmtyn2j.2 | open (per article) | **not stated** | LTE only, Dhaka, 1 operator, XCAL-M | 2,155 processed points, 331 HOs, ~79 km | yes: HO trigger label (320 ms TTT), event stats | event "Fail" count (unverified); no RLF / ping-pong | small; licence unclear |
| **Vienna 4G/5G drive test** — Zenodo 10.5281/zenodo.21372657 | open | **CC BY 4.0** | LTE + NR NSA, Vienna, 3 operators, scanner + phones | 2.9 M records, 754 MB zip, ~500 ms | **no** HO events or serving/neighbour roles | none | coverage maps only; not usable for failure prediction |
| M2HO (MobiCom'24) — github.com/GeNeLa/M2HO | open repo | **none stated** | 5G mmWave, XCAL traces | not stated | RRC messages | not stated | licence blocks reuse |
| Beyond Throughput 5G (MMSys'20) — Zenodo 3751194 | open | **none stated** | 5G NSA, Ireland, G-NetTrack | 81 MB | cell IDs only | none | no labels, no licence |
| Telco Lens (IMC'24) | **not released** (NDA) | — | — | — | — | — | not available |
| arXiv 2511.03116 (same group as NUWiNS) | "upon acceptance" | — | — | — | — | — | probably the NUWiNS deposit above (not confirmed) |

## What using the NUWiNS dataset would involve

1. **Download** (needs your OK): `processed_bundle_medium.tar.gz` (128.8 MB) to inspect first,
   then one trip, e.g. `trip2_2023_all_df.tar.gz` (222 MB), from zenodo.org records/23677824.
2. **Pickle safety:** the data ship only as Python pickles. Loading a pickle can run code, so
   I would open them in a separate folder with a restricted unpickler that only allows
   numpy/pandas classes, and check the opcode stream with `pickletools` first.
3. **Labelling decision (yours):** the dataset has no failure-type labels matching ours.
   They would have to be derived from the logs, for example:
   - ping-pong: return to the source cell within 1 s (our MTS) — the paper itself used 15 s;
   - too-late: SCG failure / RLF / re-establishment shortly after the trigger;
   - too-early / wrong-cell: failure soon after HO, back to source / to a third cell.
   These rules change the labels and so need your approval (spec: ask before changing labels).
4. **Mechanism gap:** commercial A3/A5 handovers only; no CHO or LTM. Predictor transfer
   would test the failure-type predictor on real A3 traces; the decision-focused controller
   cannot be replayed faithfully, so trace replay would stay "supporting evidence only".
5. **Granularity gap:** 1 s samples vs our 10 ms simulator steps; the predictor's input windows
   would have to be resampled, which is itself a transfer condition to report.

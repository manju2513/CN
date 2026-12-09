# sim-v2: corrected Phase 1 simulator (change log)

Date: 2026-12-08. Location on disk: `CNNP\hosim\sim_v2\` (a self-contained copy).
The original package `CNNP\hosim\hosim\`, `config\`, `scripts\` and `results\` are **not modified**.

## How to run

```
cd CNNP\hosim\sim_v2
set PYTHONPATH=.            (PowerShell: $env:PYTHONPATH=".")
python -m pytest -q tests                                   # 92 original tests, all pass
python scripts\validate_v2.py --workers 4                   # original vs corrected, writes results_v2\
python scripts\report_v2.py                                 # results_v2\VALIDATION_TABLES.md + mechanisms_v2.png
python scripts\generate_dataset.py --out results_v2\dataset --set handover.command_delivery=bler_curve ...
```

## Configurations (record of original vs corrected)

| | file | command delivery |
|---|---|---|
| original | `config/original_default.yaml` (byte copy of `CNNP\hosim\config\default.yaml`) | `per_transmission`: a command copy is decoded only if the 10 ms source SINR >= -8 dB |
| sim-v2 default | `config/default.yaml` = original + the new `handover.command_bler` keys only | unchanged (`per_transmission`) |
| **corrected** | `config/default.yaml` + `config/corrected.yaml` | `bler_curve` |

With the sim-v2 default config the results are **identical** to the original code (checked: A3 302/302,
CHO 310/310, LTM 389/389 attempts with the same time, cells and label; seeds 3 and 4).

## What changed, file by file

| # | File (line) | Change | Kind |
|---|---|---|---|
| 1 | `hosim/procedures/base.py` (L87-96, L105-111, L132-140) | New `command_delivery: bler_curve`. Each command/RRC-config transmission (every 10 ms until RLF) is decoded with probability 1 - BLER(SINR); BLER is logistic in dB through the TS 38.133 RLM anchors (Qout -8 dB -> 10 %, Qin -6 dB -> 2 %): -6 dB 2 %, -8 dB 10 %, -10.6 dB 50 %, -12 dB 77 %, -14 dB 95 %. No HARQ soft combining (conservative). | **Modelling correction** |
| 1b | `hosim/procedures/base.py` (L53) `MechanismContext.delivery_rng`; `hosim/simulator.py` (L71-72) | Named random stream `command_delivery` (does not shift mobility / shadowing / fading streams). | support |
| 1c | `hosim/config.py` (L134), `config/default.yaml` (L102-104) | Accept `bler_curve`; new keys `handover.command_bler.{qout_bler, qin_bler}`. | support |
| 2 | `hosim/simulator.py` (L73-83 tracker set-up, L176-184 RLF logging, L206-227 `_update_coverage` / `_coverage_during_failure`) | Coverage tracker: best-cell SINR (RLM-style 200 ms linear average, best over all cells). Each RLF event logs `t310_start_s`, `best_sinr_max_dB`, `best_sinr_mean_dB`, `best_cell`. Read-only, never affects decisions. | Step 6 |
| 3 | `hosim/labeling.py` (docstring L33-52, `coverage_class` L72, `label_attempts`, `label_rlfs`, `label_mro_failures` L191) | (a) RLF `coverage_class`: UNAVOIDABLE (best cell never reached Qout in [T310 start - 200 ms, RLF]), AVOIDABLE (best cell's window average >= Qout), MARGINAL (in between). (b) `trigger_lateness_s` on TOO_LATE attempts = trigger time - T310 start. (c) `label_mro_failures`: every RLF/HOF classed per TS 38.300 §15.5.2.2 (too-late / too-early / wrong-cell / no-MRO), independent of attempt bookkeeping. (d) `origin` column. Existing labels unchanged. | Step 6 / definitions |
| 4 | `hosim/procedures/base.py` (`new_attempt`, L55-63), `hosim/procedures/ltm.py` (L72) | Attempts carry `origin`: `trigger` (a real decision point) or `ltm_kept_candidates` (auto-opened after an LTM switch). Behaviour unchanged; Phase 2 can now filter. | definitions |
| 5 | `hosim/metrics.py` (docstring L23-29, L84-106) | Per-UE-minute rates for every label, attempts per UE-minute, RLF by coverage class, TOO_LATE by coverage class, median trigger lateness, MRO classes per UE-minute, LTM auto-attempt share. Ratios kept. | reporting |
| 6 | `hosim/logger.py` (`attach_labels`, L212-244) | Dataset index gains `attempt_coverage`, `attempt_origin`, `rlf_coverage` (existing columns unchanged). | dataset |
| 7 | `scripts/validate_v2.py`, `scripts/report_v2.py`, `scripts/shadowing_check_v2.py` (new) | Validation runs and tables; outputs go to `results_v2/`. | validation |
| 8 | `hosim/labeling.py` (`avoidability`, `AVOIDABILITY_CLASSES`), `hosim/simulator.py` (`_av_hist`, `_avoidability`), `config/default.yaml` (`labeling.avoidability`), `tests/test_avoidability.py`, `scripts/relabel_avoidability.py`, `scripts/avoidability_report.py` (all new in sim-v2b, 2026-12-09) | Stricter avoidability class of every RLF, logged next to the old `coverage_class` (kept for comparison; on dense grids it classes every TOO_LATE as AVOIDABLE). Other cells only (failing serving excluded), usable = RLM-averaged SINR >= Qin, deadline = T310 start - preparation: AVOIDABLE / LATE_ONSET / MARGINAL / UNAVOIDABLE, plus `avail_s` (how long the target was usable before T310 start). Read-only: no random numbers, no feedback; a replay reproduced every stored attempt label. Attempt table gains `rlf_avoidability`, `rlf_avail_s`; RLF table gains `avoidability`, `avail_s`. | label (analysis) |
| 9 | `hosim/procedures/base.py` (`pv`, `set_ue_params`, `clear_ue_params`, `set_ue_max_candidates`, `max_candidates_of`, `effective_params`), `a3.py`, `candidates.py`, `cho.py`, `ltm.py` (lookups through `pv`), `hosim/env.py` (`EventDecisionEnv`, appended; `HandoverEnv` unchanged) — Phase 3, 2026-12-09, user-approved | Optional per-UE parameter overrides (NaN = serving-cell value) and per-UE max candidates, plus an agent-free event-decision wrapper (per-UE event-triggered or per-cell periodic). Off by default: all tests pass and a replay reproduces every stored attempt label; the wrapper with no actions reproduces the plain simulator's event log. | control hook |
| 10 | `hosim/env.py` only (`EventDecisionEnv`) — Phase 3 milestone 2, 2026-12-09 | `reset(seed, params)` sets global parameters before warm-up (static baselines; `max_candidates` applied per UE); `label_poll_s <= 0` labels attempts once at the end; the end-of-episode labelling reuses `sim.results()` (cached as `final_results`) instead of labelling twice. Labels, transitions and KPIs identical (checked on A3 and CHO episodes); simulator physics untouched. | wrapper speed / baselines |

Files **byte-identical** to the original: `channel.py`, `rlf.py`, `measurement.py`, `mobility.py`, `deployment.py`,
`radio.py`, `procedures/a3.py`, `procedures/cho.py`, `procedures/candidates.py`, `dataset.py`, `env.py`, and all original tests (sim-v2b adds `tests/test_avoidability.py`; Phase 3 tests are in the repository's `tests_phase3/`).

## Deliberately NOT changed (and why)

- Path loss, LOS model, shadowing (sigma 4/7.82 dB, 10/13 m), fast fading: match TR 38.901; channel checks unchanged.
- Qout/Qin -8/-6 dB, N310 = N311 = 1, T310 = 1 s, L3 k = 4: same as TR 36.839 HetNet mobility calibration.
- Cell load 1.0, inter-site shadowing correlation 0, LOS transition 10 m, speed mix, TTT/offsets: kept; reported
  as sensitivities in `results_v2/` (load 0.75/0.5, correlation 0.5, LOS transition 30 m, L3 k = 1, all-NLOS).
- We did not force command delivery, remove channel effects or tune anything to reach a target success rate.

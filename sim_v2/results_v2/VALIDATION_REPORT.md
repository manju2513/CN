# sim-v2 validation report (Phase 1)

Date 2026-12-08. 342 simulations (50 UEs each). Full tables: `VALIDATION_TABLES.md`; raw: `mechanisms.csv`,
`load.csv`, `ablation.csv`, `sweep.csv`; figure: `mechanisms_v2.png`. Change log: `../SIM_V2_CHANGES.md`.

**original** = the simulator as it was. **corrected** = the same simulator with one modelling fix: the handover
command is decoded with a realistic probability (BLER curve) instead of "only if SINR >= -8 dB".

## 1. The problem in one paragraph

The phone loses its serving signal suddenly (about 20 dB within a few hundred milliseconds when line-of-sight
is lost), but the handover trigger reacts slowly (L3 filter ~0.3 s + TTT 160 ms + 3 dB margin + 50 ms
preparation). A3 too-late handovers are triggered a median **0.22 s after the link has already gone out of sync**
(T310 running); at that moment (A3, 60 km/h diagnostic) the L1 gap to the best neighbour is ~19 dB while the filtered L3 gap is only ~9 dB.
The command is then sent over a source link at a median -24 dB SINR. The original model made delivery impossible
below -8 dB; by the 3GPP Qout definition a transmission at -8 dB still succeeds 90 % of the time.
**No failure was a coverage hole**: in all 342 runs every RLF had a usable cell (Step 6).

## 2. Is the corrected simulator realistic?

Benchmark: TR 36.839 (3GPP HetNet mobility study), hotspot calibration with the same Qout/Qin (-8/-6 dB),
T310 = 1 s, N310 = 1, L3 k = 4, full-buffer load; Set 2 = TTT 160 ms, A3 offset 3 dB (our 2 dB + 1 dB hysteresis).

| A3, all failures (too-late + too-early + wrong-cell) | 3 km/h | 30 km/h | 60 km/h | 120 km/h |
|---|---|---|---|---|
| original | 1.6 % | 43.7 % | 52.0 % | 61.3 % |
| **corrected** | **0.3 %** | **25.1 %** | **37.2 %** | **47.2 %** |
| TR 36.839 Set 2 (HOF, average of companies) | 3.8 % | 19.3 % | 34.9 % | 49.2 % |

The corrected simulator is within a few percentage points of 3GPP's own calibration at 60 and 120 km/h and
~6 points above it at 30 km/h. This is a plausibility check, not a proof: TR 36.839 uses pico cells in a macro
network and a different HOF bookkeeping. High failure rates at speed in a dense, fully loaded small-cell layout
are expected physics; commercial networks report far lower rates because they have macro coverage, sectors,
partial load and tuned, speed-dependent parameters.

## 3. Mechanisms x speed (3 seeds; ratios per attempt, rates per UE-minute)

| | speed | success orig → corr | too-late orig → corr | RLF/UE-min orig → corr | mean SINR dB orig → corr |
|---|---|---|---|---|---|
| A3 | 30 | 0.53 → 0.71 | 0.41 → 0.22 | 4.6 → 2.6 | 4.8 → 5.4 |
| A3 | 60 | 0.43 → 0.56 | 0.44 → 0.29 | 7.5 → 5.1 | 1.8 → 2.4 |
| A3 | 120 | 0.34 → 0.48 | 0.48 → 0.33 | 10.6 → 7.6 | -2.3 → -1.5 |
| CHO | 30 / 60 / 120 | 0.58/0.47/0.39 → 0.75/0.59/0.51 | 0.29/0.36/0.40 → 0.10/0.20/0.24 | 3.6/6.3/9.3 → 1.3/3.8/5.9 | |
| LTM | 30 / 60 / 120 | 0.34/0.27/0.20 → 0.42/0.36/0.28 | 0.28/0.39/0.50 → 0.13/0.22/0.33 | 4.6/8.2/12.5 → 2.4/5.4/9.6 | |

At 3 km/h all mechanisms are ~unchanged (A3 success 0.98 → 1.00). Too-early and wrong-cell rise slightly
(A3 120 km/h wrong-cell 0.10 → 0.12): more commands now get through to a target that is itself marginal,
which is physically sensible. CHO now clearly beats A3 (its configuration is delivered earlier, on a better
link), matching the literature. LTM's PREP_RELEASED share (0.30-0.45) comes mostly from attempts that the
simulator opens automatically after every LTM switch (`origin = ltm_kept_candidates`, 33-54 % of LTM attempts);
these produce only 0.2-0.8 of LTM's 2.4-9.6 too-late per UE-minute.

## 4. The two "suspicious" results, resolved

| A3, default speed mix, 5 seeds | too-late ratio orig / corr | too-late per UE-min orig / corr |
|---|---|---|
| baseline | 0.43 / 0.28 | 5.66 / 3.82 |
| no shadowing | 0.50 / 0.28 | 5.44 / 3.25 |
| no fast fading | 0.56 / 0.32 | 7.11 / 4.30 |

* **No shadowing** never increased failures: per UE-minute they fall in both models. The ratio rose only
  because there are fewer attempts (13.2 → 11.0 per UE-minute). Counting artefact.
* **No fast fading** increased failures strongly in the original (+26 %) because short fading peaks were the
  only way a command could pass the hard -8 dB cut-off. With the corrected BLER model the effect shrinks to
  +13 % (4.30 vs 3.82, about one standard error of 0.33-0.38 per point), i.e. mostly an artefact of the
  hard threshold.

## 5. What drives failures (sensitivities, corrected model, A3, 5 seeds)

| variant | too-late per UE-min | change vs baseline |
|---|---|---|
| baseline (load 1.0) | 3.82 | – |
| load 0.75 | 3.21 | -16 % |
| load 0.5 | 2.50 | -35 % |
| inter-site shadowing correlation 0.5 | 3.42 | -11 % |
| LOS transition 30 m (instead of 10 m) | 2.81 | -27 % |
| all links NLOS (no LOS flips) | 1.89 | -51 % |
| L3 filter k = 1 (instead of 4) | 3.33 | -13 % (ping-pong 0.037 → 0.079) |
| command always delivered (ideal, not realistic) | 0.01 | -100 % |

LOS changes are the largest physical driver; load second. These are kept at their 3GPP / worst-case values
in the corrected config and reported, not tuned.

## 6. HOM / TTT sweeps (A3, 2 seeds)

Behaviour is physically consistent in both models: larger offset or TTT → more too-late, fewer ping-pongs
(e.g. 60 km/h corrected, offset 0 → 8 dB: too-late 0.22 → 0.54, ping-pong 0.11 → 0.01). TTT = 1280 ms is
non-monotonic in the too-late *ratio* (0.61 at 640 ms → 0.60 at 1280 ms, 120 km/h) because almost no attempts
are made (2.2 per UE-minute) and most RLFs then happen with no attempt at all (RLF 15.2 per UE-minute vs
too-late attempts 1.3): use RLF / MRO too-late per UE-minute for such settings.

## 7. Channel and shadowing checks

`channel.py`, `rlf.py`, `measurement.py`, `mobility.py` are byte-identical to the original, so the channel
checks (`results/m1/channel_checks.png`) are unchanged. `sanity/shadowing_check.txt` rerun: per-BS shadowing
leaves 17 of 332 attempts identical to "no shadowing" (5.1 %); the reference-code bug (common shadowing) 96.5 %.
The original code today gives exactly the same numbers; the older file in `results/sanity` (266 attempts, 4.8 %)
came from an earlier code version. Conclusion unchanged.

## 8. Step 6: avoidable vs unavoidable failures

Method (`hosim/labeling.py: coverage_class`): for every RLF, look at the window from 200 ms before T310 started
until the RLF (1.2 s). For every cell compute the SINR the UE would have had if served by it, averaged exactly
like radio link monitoring (200 ms, linear). Take the best cell at each instant.
* UNAVOIDABLE: even the best cell never reached Qout (-8 dB): no handover decision could have saved the link.
* AVOIDABLE: the best cell's average over the window was >= Qout: an ideal, timely handover would have.
* MARGINAL: in between.

Result: **avoidable 100 %** in all 342 runs (marginal 0.02 per UE-minute in one variant, unavoidable 0).
Update (sim-v2b, 2026-12-09): this rule is too lenient on dense grids (best of all cells, serving included,
against Qout). A stricter rule (`hosim/labeling.py: avoidability`; other cells, Qin, decision deadline) on the
Phase 2 datasets gives 96–97 % AVOIDABLE, ~3 % LATE_ONSET, 0 UNAVOIDABLE: `results_v2/avoidability/summary.md`.
Caveat: "avoidable" means avoidable by an ideal (oracle) decision; it does not mean any realistic A3 setting
achieves it. The median trigger lateness of too-late attempts (0.06-0.37 s after T310 start, depending on
mechanism and setting) shows how much earlier a decision would have to come; that is the opportunity a
predictor (Phase 2) and a controller (Phase 3) can address.

## 9. Step 7: what this means for Phase 2

* **Regenerate**: all Phase 2 datasets (`dataset`, `dataset_randomized`, `p2_isd100/150/200_default/rand`) with
  the corrected config, **same seeds, episodes, ISDs and parameter ranges**, into new folders, e.g.
  `sim_v2/results_v2/p2_isd150_default`, using `--set handover.command_delivery=bler_curve`. Do not overwrite
  `results/`.
* **Labels change**: too-late share drops (A3 0.43 → 0.28 at the default mix), success and wrong-cell rise,
  class balance shifts. Every dataset-dependent Phase 2 number (class counts, macro-F1, PR-AUC, recall,
  calibration, cost, M4) must be recomputed. Phase 2 code needs no change; it reads the new folder.
* **New columns** available for Phase 2: `attempt_coverage`, `attempt_origin` (filter out
  `ltm_kept_candidates` if only real decision points are wanted), `rlf_coverage`.
* **Existing Phase 2 results** (M1-M4) remain valid for the original simulator: report them as preliminary
  v1 results and as a robustness comparison (do conclusions such as "history > snapshot" survive v1 → v2?).
  The Sun et al. reference re-run (THA.csv) is unaffected.
* **Do not claim** the simulator is realistic because failures fell: the claim is (1) one modelling error
  fixed on 3GPP grounds, (2) failure rates now in the range of TR 36.839's calibration, (3) all failures
  avoidable by a timely decision.

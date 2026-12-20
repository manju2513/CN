# Modelling assumptions

One line per modelling choice: **value** and **source**. `assumption` = our own choice;
`TODO-VERIFY` = value or reference not yet checked against the spec text — check before
publishing. All values live in `config/default.yaml` unless marked *(constant)*, which
means a spec table in `hosim/constants.py`.

## General
| Item | Value | Source |
|---|---|---|
| Time step / L1 sample period | 10 ms | user requirement |
| Randomness | One root seed; independent named streams per component (crc32 of the name as SeedSequence spawn key) | assumption — lets one component be toggled without changing the others |
| Speed of light | 3.0e8 m/s *(constant)* | TR 38.901 Table 7.4.1-1, note 1 |
| Warm-up | 2 s ignored for KPIs/labels | assumption |

## Deployment
| Item | Value | Source |
|---|---|---|
| Layout | Hex lattice, 5 × 6 = 30 omni small cells, ISD 150 m (range 100–200 m) | user requirement; 6 rows because a hex lattice needs an even row count to tile a torus |
| Edge handling | Wrap-around (torus, minimum-image distances); guard-zone mode optional | assumption |
| Carrier / bandwidth / SCS | 3.5 GHz, 20 MHz, 30 kHz → 51 PRB | user requirement; TS 38.101-1 Table 5.3.2-1 |
| Tx power | 30 dBm per cell, spread evenly over 12 × 51 REs → 2.13 dBm per RE | user requirement; RSRP per RE per TS 38.215 §5.1.1 |
| BS / UE height | 10 m / 1.5 m | TR 38.901 Table 7.2-1 (UMi) |
| BS antenna gain | 5 dBi omni | TR 36.872 small-cell evaluation assumptions — TODO-VERIFY |
| UE antenna gain | 0 dBi | assumption |
| Noise | −174 dBm/Hz, NF 9 dB → −120.2 dBm per 30 kHz RE | user requirement |
| Cell load | 1.0 (full load) on every interferer; scalar or per-cell value | user requirement |

## Channel
| Item | Value | Source |
|---|---|---|
| Pathloss | UMi street canyon (default) / UMa, LOS and NLOS formulas; PL_NLOS = max(PL_LOS, PL'_NLOS) | TR 38.901 Table 7.4.1-1 |
| Breakpoint | d'_BP = 4(h_BS−1)(h_UT−1)f_c/c = 210 m for UMi at 3.5 GHz | TR 38.901 Table 7.4.1-1, note 1 |
| Minimum distance | d2D clamped to ≥ 10 m in the pathloss formulas | assumption (the formulas are specified for d2D ≥ 10 m) |
| LOS probability | UMi and UMa formulas (UMa with C'(h_UT) = 0 for h_UT ≤ 13 m) | TR 38.901 Table 7.4.2-1 |
| LOS state | Spatially consistent: per-BS Gaussian field (exponential correlation) → uniform via Φ, LOS if u < Pr_LOS(d2D) | idea from TR 38.901 §7.6.3; mapping is an assumption |
| LOS correlation distance | 50 m (UMi) | TR 38.901 Table 7.6.3.1-2 — TODO-VERIFY table number and value |
| LOS↔NLOS transition | Pathloss and shadowing blended in dB over 10 m travelled (corner effect) | assumption. Without it the RSRP stepped by 20–30 dB within 10 ms and the SINR fell to −40 dB (seen in the first M1 trace). TR 38.901 §7.6.3 has its own soft-LOS option — TODO-VERIFY whether to switch |
| Shadowing σ | UMi: LOS 4 dB, NLOS 7.82 dB; UMa: 4 / 6 dB | TR 38.901 Table 7.4.1-1 |
| Shadowing decorrelation | UMi: LOS 10 m, NLOS 13 m; UMa: 37 / 50 m | TR 38.901 Table 7.5-6 Part-1 |
| Shadowing maps | Independent per BS, separate LOS and NLOS maps; periodic FFT (circulant-embedding) field on a 2 m grid with bilinear interpolation | user requirement (fixes reference-code bug #1); generator is an assumption |
| Inter-site shadowing correlation | 0 (optional; TR 36.942 uses 0.5) | user requirement; TR 36.942 §4.5 for the option |
| Common shadowing map | `per_bs_independent: false` reproduces the reference-code bug (one map for all BS) — only for the A/B check | assumption |
| Fast fading | Complex Gaussian AR(1), ρ = max(J0(2π f_D Δt), 0); matches Jakes at lag Δt only (decays exponentially beyond) | assumption (user allowed Jakes/AR(1)) |
| Rician K (LOS links) | Mean K = 9 dB (UMi and UMa), fixed-phase LOS component | TR 38.901 Table 7.5-6 Part-1 (mean); fixed phase is an assumption |
| Frequency diversity | Power gain averaged over 4 independent branches (wideband SS-RSRP is less faded than one flat tap) | assumption |
| SINR | S_b / (Σ_{j≠b} load_j S_j + N_RE), computed for every candidate serving cell b, with fast fading on signal and interferers | assumption |

## Measurements
| Item | Value | Source |
|---|---|---|
| Quantity | SS-RSRP per RE | TS 38.215 §5.1.1 |
| Cells measured | All cells; no detection threshold | assumption |
| Measurement error | None beyond fast fading | assumption |
| L1 measurement | Linear-power sliding average of the last 40 ms of samples; LTM uses this | assumption |
| L3 filter | F_n = (1−a)F_{n−1} + a·M_n in dB, a = 1/2^(k/4), k = 4, F_0 = M_1 | TS 38.331 §5.5.3.2 |
| L3 input rate | Filter updated every 40 ms with a_eff = 1 − (1−a)^(40/200), which keeps the time constant the spec intends for its 200 ms reference rate | TS 38.331 §5.5.3.2 note (k assumes an input rate of X ms = one FR1 L1 measurement period; 200 ms per TS 38.133 §9.2.5) — TODO-VERIFY section number; adaptation rule is an assumption |
| Report interval | 240 ms | TS 38.331 ReportConfigNR value set; value is an assumption |

## Mobility
| Item | Value | Source |
|---|---|---|
| UEs | 50 | user requirement |
| Model mix | Straight line / random waypoint / Manhattan ≈ 1/3 each | assumption |
| Speeds | {3, 30, 60, 120} km/h, equal probability, constant per UE (random waypoint UEs stop during pauses) | user requirement; constant speed avoids random waypoint's speed decay |
| Random waypoint pause | Uniform 0–2 s | assumption |
| Manhattan | Block ≈ 75 m, rounded so a whole number of blocks fits the area; P(straight/left/right) = 0.5/0.25/0.25 | ETSI TR 101 112 Manhattan model style — assumption |
| Guard-zone mode | Straight line reflects at the boundary; Manhattan turns away from the boundary | assumption |

## Radio link monitoring (RLF)
| Item | Value | Source |
|---|---|---|
| RLM quantity | Serving-cell SINR (with fast fading), linear average over the evaluation window, as a stand-in for hypothetical PDCCH BLER | assumption; BLER targets 10 % / 2 % from TS 38.133 §8.1 |
| Qout / Qin | −8 dB / −6 dB | values used in the TR 36.839 HetNet mobility study — TODO-VERIFY exact table |
| Evaluation windows | Out-of-sync 200 ms, in-sync 100 ms, an indication every 10 ms | TS 38.133 §8.1 (FR1, no DRX) — TODO-VERIFY table number |
| N310 / N311 / T310 | 1 / 1 / 1000 ms; counters count consecutive indications | TS 38.331 §5.3.10.1 (counter logic); values as in TR 36.839 — TODO-VERIFY |
| RLM during execution / outage | Suspended; reset (T310 stopped, counters cleared) when execution starts and when the UE reconnects | TS 38.331 §5.3.5.5.2 (T310 stopped on reconfigurationWithSync) |
| Re-establishment | Cell = strongest L1 RSRP at the moment of failure; 300 ms outage, then connected | assumption — TODO-VERIFY outage time |
| HOF | Average (linear) target SINR over the execution/interruption window < −8 dB → HOF, then re-establishment with the same outage | TR 36.839-style — TODO-VERIFY; T304 timing not modelled |

## Legacy A3 handover
| Item | Value | Source |
|---|---|---|
| A3 condition | Mn + Ocn − Hys > Mp + Ocp + Off (entering); Mn + Ocn + Hys < Mp + Ocp + Off (leaving); Ofn = Ofp = 0 (intra-frequency) | TS 38.331 §5.5.4.4 |
| Inputs | L3-filtered SS-RSRP, evaluated every 10 ms on the latest L3 value | assumption |
| TTT | Entering condition must hold continuously for TTT, per neighbour; timer restarts when it breaks | TS 38.331 §5.5.4.1 |
| Re-triggering | A cell that fired stays in cellsTriggeredList until its leaving condition (reportAmount = 1); measurement reports are counted per firing | TS 38.331 §5.5.4.1 |
| Target choice | Strongest triggered cell (Mn + Ocn) | assumption |
| One preparation per UE | New triggers while a preparation is pending are reported but not prepared | assumption |
| Parameters | Those of the UE's serving cell (per-cell arrays; global = all cells equal) | assumption |
| Defaults | Offset 2 dB, hysteresis 1 dB, TTT 160 ms, preparation 50 ms, interruption 55 ms | assumption / TR 36.839 (preparation) — TODO-VERIFY |
| HO command delivery | `per_transmission` (default, chosen by the user after M2): one (re)transmission every 10 ms from when the command is due, decoded if the instantaneous source SINR ≥ −8 dB; retried until delivered or RLF. Alternatives for sensitivity runs: `t310_not_running` (strictest), `source_sinr_above_qout`, `always` (ideal). Shared by all mechanisms (`procedures/base.py`) | assumption: models HARQ/RLC retransmissions catching fading peaks; threshold and retransmission period are TODO-VERIFY |

## Candidate preparation (shared by CHO and LTM)
| Item | Value | Source |
|---|---|---|
| Add condition | Mn − Hys > Mp + add_offset on L3, held for add_TTT, per neighbour; cellsTriggeredList semantics as for A3 | A3-like event: assumption (the user's spec: "an A3-like event with an add offset") |
| Preparation | Target reserves resources at once; RRC configuration due after the preparation delay (50 ms), then delivered under `command_delivery` | assumption |
| Max candidates | CHO 4, LTM 4 (preparing + prepared); strongest first | spec limit is 8 (TS 38.331 maxNrofCondCells; LTM — TODO-VERIFY) |
| Release | Mn + Hys < Mp + release_offset (−3 dB) for 320 ms → released at once; release message not modelled | assumption |
| Attempt | Opens with the first preparation (ATTEMPT), ends with execution, RLF, or release of the last candidate (ATTEMPT_RELEASED → PREP_RELEASED). More preparations in the same attempt are PREP events | assumption |
| Reserved resources | Number of preparing + prepared candidates × time; reported as average reserved cells per UE | user requirement (cost metric) |

## CHO (Rel-16)
| Item | Value | Source |
|---|---|---|
| Preparation | Offset 0 dB, hysteresis 1 dB, TTT 80 ms | assumption |
| Execution | UE-evaluated on L3: Mn − 1 dB > Mp + 2 dB for 160 ms (same as A3 defaults, so the comparison isolates early command delivery); best fulfilling candidate; no command needed | TS 38.331 §5.3.5.13 (conditional reconfiguration); values are assumptions |
| After execution | All other candidates released | assumption |
| Interruption | 45 ms | TODO-VERIFY |
| CHO recovery (attemptCondReconfig) | Not modelled; config flag must stay false | assumption |

## LTM (Rel-18)
| Item | Value | Source |
|---|---|---|
| Candidate configuration | Shared add/release rules on L3 (offset 0, hysteresis 1 dB, TTT 80 ms) | assumption |
| L1 report | Every 40 ms, all UEs aligned; carries the L1 measurement (40 ms sliding average) of serving + candidates; uplink assumed received | assumption |
| Switch decision | Network-side: L1(cand) > L1(serving) + 2 dB in every report for ≥ 160 ms → best fulfilling candidate | assumption (network implementation) |
| Switch command | MAC CE due 5 ms after the decision; delivered under `command_delivery` | assumption |
| Interruption | RACH-less (early DL/UL sync, default) 10 ms; with RACH 25 ms | TODO-VERIFY |
| Subsequent LTM | After a successful switch the remaining configurations are kept and the old serving cell becomes a candidate; a new attempt opens at once | TS 38.300 §9.2.3.5 allows keeping candidate configurations — details TODO-VERIFY |

## Labels (TS 38.300 §15.5.2.2)
| Item | Value | Source |
|---|---|---|
| Attempt | The decision point is the measurement report that leads to a preparation (A3). A TTT that is broken before expiry is not an attempt, so it is never labelled (fixes reference-code bug #3) | TS 38.300 §15.5.2.2; user requirement |
| TOO_LATE | RLF in the source while the attempt is pending; re-establishment in another cell | TS 38.300 §15.5.2.2 |
| TOO_EARLY / WRONG_CELL | HOF, or RLF in the target within T_store = 1 s of completion; re-establishment in the source / in a third cell | TS 38.300 §15.5.2.2; T_store user requirement |
| PING_PONG | Return to the source within T_pp = 1 s, counted from completion to the start of the return execution | TR 36.839 (minimum time of stay) — TODO-VERIFY |
| Extra labels | `RLF_SOURCE_REEST_SOURCE`, `FAILURE_REEST_TARGET`, `PREP_RELEASED` (CHO/LTM), `PREV_HO_FAILURE` (RLF during this attempt but within T_store of the handover into the source — attributed to that earlier handover, so not double-counted), `UNRESOLVED` (window not finished at end of run) | assumption (not MRO classes) |
| Precedence | Failure > ping-pong > success | assumption |
| CHO/LTM target | The candidate actually executed | assumption |
| RLF table | Every RLF event: POST_HO / DURING_ATTEMPT / TOO_LATE_NO_HO / RLF_SAME_CELL | TS 38.300 §15.5.2.2 (too-late without a handover) |
| RLF avoidability (sim-v2b) | Phase 2 revision (2026-12-09, user-approved fix 5), analysis only (never a model input or label). For each RLF, using the RLM-style 200 ms averaged SINR of every cell other than the failing serving cell: AVOIDABLE if some cell stays >= Qin (-6 dB) from T310 start - preparation delay until T310 start + execution time; LATE_ONSET if not, but a cell is >= Qin for one execution time after that deadline; MARGINAL if some cell reached Qout (-8 dB) after the deadline; else UNAVOIDABLE. The deadline assumes a command needs the source in sync. `avail_s` = how long the target was usable before T310 start (history 2 s, `labeling.avoidability.lookback_s`). Usable level `qin` vs `qout` is a config choice. The SINR criterion is not the RSRP condition the mechanisms evaluate | assumption; Qin/Qout per TS 38.133 §8.1 (SINR mapping TODO-VERIFY) |

## KPIs
| Item | Value | Source |
|---|---|---|
| Ratios | Label counts / resolved attempts after warm-up; HOF / executions | assumption |
| Time of stay | Time between consecutive serving-cell changes (handover or re-establishment) | assumption |
| Throughput | min(0.6·log2(1+SINR), 5.55) · 20 MHz; 0 below −10 dB and during interruption/outage; one link, no scheduler | TR 36.942 Annex A (form); limits as in the Metrics section of default.yaml |

## M2 finding: high RLF rate with strict command delivery (resolved: per-retransmission delivery)
With the original strict rule (full load, ISD 150 m, Qout −8 dB, command only while T310 not running), legacy A3 gives about 9 RLFs per UE-minute and about 60 % too-late attempts at speeds of 30 km/h and above. Ablation (`scripts/ablation_m2.py`, `results/m2/ablation.csv`):
- No single channel factor (shadowing, LOS flips, fast fading, Manhattan corners, a 5× smoother shadowing map) changes this much.
- A noise-free channel gives 0 RLFs.
- Only "command always delivered" removes the RLFs.

The cause is the small margin at the cell edge in a fully loaded small-cell network: −1.5 dB at the edge, about −5 dB by the time A3 has fired. Any variation then takes the source link below Qout, and the command cannot be delivered.

## Dataset and decision windows (milestone 4)
| Item | Value | Source |
|---|---|---|
| Decision points | ATTEMPT, PREP (CHO/LTM extra candidate), LTM_SWITCH, HO_EXEC, RLF; one sample each | spec (trigger / preparation / switch command); RLF samples added for RLF-without-HO analysis |
| Window | 2 s = 200 steps of L1 RSRP, L3 RSRP, SINR, ending at and including the decision step | spec |
| Cells in window | Serving (event source) + top-4 neighbours by L3 RSRP at the decision instant; fixed for the whole window | assumption (spec says top-K = 4) |
| Storage | float16 windows (≈0.06 dB resolution in the RSRP range) in one compressed npz per episode; csv index (parquet optional) | assumption |
| Warm-up samples | Kept, flagged `in_warmup`; `window_valid_steps` < 200 means the start of the window is NaN | assumption |
| Sample label | Decision events: MRO label of their attempt (`NONE` if no attempt). RLF samples: the RLF class | assumption |
| Trajectory id | episode_id·10000 + UE; UEs in one episode share deployment and shadowing maps, so split by episode for strict independence | assumption |
| Param randomisation | Optional (`dataset.randomize_params`): one global parameter set per episode, uniform over `tuning` ranges, seeded by the episode seed | assumption (added for the Phase-2 predictor) |

## Gymnasium env (milestone 4)
| Item | Value | Source |
|---|---|---|
| Tunable parameters | A3: offset 0–8 dB, hysteresis 0–4 dB, TTT {40…1280}; CHO: prep offset −4–4, exec offset 0–8, exec TTT; LTM: candidate-add offset −4–4, LTM offset 0–8, LTM TTT {0…640} | subset of TS 38.331 IE ranges — assumption |
| Episode | Starts after `sim.warmup_s`; 60 one-second steps; truncated, never terminated | assumption |
| Outcomes in `info` | An attempt is reported once, in the interval where its label becomes final (labels other than UNRESOLVED never change; tested) | spec (fixes reference-code bug #5) |
| Reward | Negative weighted outcome rates per UE-s in the interval (too-late, too-early, wrong-cell, ping-pong, HOF, RLF, HO count, interruption+outage time); weights in `env.reward` | assumption |
| Delayed credit | Labels resolve up to max(T_store, T_pp) = 1 s after completion, so some of an action's effect lands in the next step's reward | consequence of the label rules |

## M4 finding: T310 = 1000 ms hides RLF-based too-early / wrong-cell labels when T_store = 1 s
After a completed handover RLM restarts, so the earliest RLF is at T310 = 1.0 s (measured minimum 1.00–1.01 s). With T_store = 1 s, too-early and wrong-cell labels therefore come almost only from HOFs, and LTM (10 ms interruption, kept candidates) gets 0 % too-early. Relabelling the same runs (seed 5, 60 s) with T_store 1 → 2 s moves A3 too-early 1.7 → 4.2 % and wrong-cell 6.3 → 13.1 %. Decision (user, 2026-12-07): keep the spec values T_store = 1 s and T310 = 1000 ms; the Phase-2 predictor should expect too-early/wrong-cell to be mostly HOF-driven.

# Phase 2 — failure-type prediction (settings in config/phase2.yaml)

## Samples and labels
| Item | Value | Source |
|---|---|---|
| Sample | One per handover attempt, at the ATTEMPT decision point (A3: report that triggers preparation; CHO/LTM: first candidate preparation). Later events of the same attempt (PREP, LTM_SWITCH, HO_EXEC) are not used: whether they exist depends on the outcome (most too-late attempts never reach execution), so mixing them in would leak the label | assumption |
| Classes | SUCCESS, PING_PONG, TOO_LATE, TOO_EARLY, WRONG_CELL; 3-class variant merges the three failures into FAILURE | user spec |
| Excluded labels | PREP_RELEASED, PREV_HO_FAILURE, RLF_SOURCE_REEST_SOURCE, FAILURE_REEST_TARGET, UNRESOLVED (not among the five classes) | user decision (2026-12-07): PREP_RELEASED (28.5k attempts) stays excluded; the predictor is not trained on released preparations |
| Warm-up | Attempts without a full 2 s window dropped | assumption |
| Censoring | Attempts in the last 3 s of an episode dropped: their outcome is less often resolved and the resolved ones lean towards failures | assumption |
| TOO_EARLY under LTM | ≈0 samples: a consequence of T310 = 1000 ms vs T_store = 1 s (kept by user decision, Phase 1) | Phase-1 finding |

## Leakage rules
| Item | Value | Source |
|---|---|---|
| Window | Ends at and includes the decision step; recorded from a ring buffer before any later step runs (tested in tests/test_recorder.py) | Phase 1 |
| Inputs | Window (L1/L3 RSRP, SINR of serving + top-K), speed, heading, mechanism, mechanism parameters | user spec |
| Never inputs | ids, t_s (end-of-episode bias), serving/target cell ids (cell geography is identical in every episode), mobility model (not observable), window_valid_steps, labels of earlier attempts (may resolve after the decision) | assumption |
| UE speed/heading | True simulator values (optimistic: real networks have coarse estimates); "without speed/heading" ablation planned | assumption |
| Probe | Single-column depth-4 tree per metadata column vs the same column shuffled 5× (results/phase2/m1/leakage_probe.csv). Only the UE index (not an input) scored above its shuffled copies (+0.07 macro-F1); per-UE failure rates do not replicate between train and test environments (r = −0.23, p = 0.12) and speed/mobility model are independent of the index, so it is probe noise on the rare classes, not a leak | measured |

## Splits
| Item | Value | Source |
|---|---|---|
| Group | Simulator seed (= one simulated environment). All UEs of an episode share shadowing maps and layout, and datasets that reuse a seed (Phase-1 default vs randomized both used 1000–1011) contain the same UE paths: 492 identical windows. Grouping by (source, episode) would put 158 identical windows on both sides | measured |
| Fractions | 70/15/15 train/val/test by group, allocated inside each (mechanism, ISD) stratum, seeded | user spec |
| Generalisation | Train on the training condition's train/val groups; test on held-out-condition rows from environments with no train/val row (speeds 3/30/60 → 120 km/h; ISD 150 → 100/200 m; A3 → CHO/LTM) | user spec; rule is an assumption |
| New data | Every generator batch gets its own --base-seed so no seed is reused. Phase-2 batches: ISD 150 m 30 default + 30 randomised episodes per mechanism (seeds 20000+, 30000+); ISD 100 and 200 m 5 + 5 per mechanism (40000+/41000+, 50000+/51000+); 240 episodes, 1.6 GB | assumption |

## Metrics
| Item | Value | Source |
|---|---|---|
| Cost matrix | Missing TOO_LATE 5, TOO_EARLY/WRONG_CELL 4, PING_PONG 2 (true failure predicted as SUCCESS; a true failure predicted as PING_PONG counts as missed too); false alarm on a true SUCCESS 1; confusing two non-success classes 1 | user spec; unspecified cells are an assumption |

## Models and protocol (milestone 2)
| Item | Value | Source |
|---|---|---|
| Repetitions | Test environments fixed by `seed` in config/phase2.yaml; each of the 5 seeds re-partitions the remaining environments into train/val and reseeds the model; CI = t-interval over the 5 seeds (captures training variability, not test-sampling variability) | assumption |
| Tuning | Once, on the seed-0 validation split (Optuna TPE, 20 trials, objective val macro-F1; LR: C grid); boosting rounds re-chosen per seed by early stopping on that seed's validation log-loss. The test split is never used for any choice | user spec; details assumption |
| Imbalance (M2) | Class-weighted loss/sample weights for every model; focal loss and SMOTE compared in M3 | assumption |
| Snapshot replica | Sun et al.'s feature types at the decision step: serving/target L3 RSRP, serving/target SINR, speed, direction (+ cell ids variant). HO_start_distance not available (positions not recorded). Target outside the recorded top-4 (0.2 %) → NaN | Sun et al. 2025 code (main/XGB.py, data/THA.csv) |
| History features | Per cell (serving, 4 neighbours, target) and per series (L1, L3, SINR): last, mean, min, max, std, slope over 2 s and over the last 0.5 s; target−serving and best-neighbour margin series; time since the UE's last handover execution (cap 10 s) and executions in the last 5 s, strictly before the decision | user spec; window lengths assumption |
| LR preprocessing | Median imputation and standard scaling fitted on the training split only | user spec |
| Reference check | Their recipe unchanged (scaler on all rows, SMOTE on train, XGB 500 trees depth 25) with fixed seeds; extra contiguous-row split because THA.csv has no trajectory id. Their repository is cloned outside this repo and only read, never executed | user spec |

## Sequence models, imbalance, calibration (milestone 3)
| Item | Value | Source |
|---|---|---|
| Sequence input | Last 2 s of the window, cells reordered to [serving, target, 3 others by L3], average-pooled 4× to 40 ms (50 steps × 15 channels) + a target-in-window flag; target missing from the window (0.2 %) → zeros after normalisation. Normaliser (per channel and context column) fitted on the training split | assumption |
| Context | Mechanism one-hot, all p_* parameters, speed, sin/cos heading (25 dims) through a small MLP, concatenated with the sequence embedding | user spec; encoding assumption |
| Architectures | GRU/LSTM 64 hidden, 1 layer (last state); causal TCN 32 ch, 4 levels, kernel 3; Transformer d=32, 4 heads, 2 layers (mean + last token). 20–40 k parameters, sized for CPU | assumption |
| Training | AdamW, weight decay 1e-4, batch 512, ≤ 20 epochs, early stopping on val macro-F1 (patience 4); lr from {1e-3, 3e-3} chosen on seed 0 validation, reused for seeds 1–4 | assumption |
| Imbalance | Compared: class weights (default), focal γ=2 without weights (GRU), SMOTE on train only and no re-balancing (XGB). Weights/SMOTE help argmax macro-F1, natural distribution gives better PR-AUC/NLL and lower calibrated cost | measured |
| Calibration | Per run on its validation outputs: temperature, and bias + temperature (per-class bias, undoes the prior shift from class weighting), both by NLL. Bias + temperature chosen (ECE ≤ 0.014 for every model) | assumption, measured |
| Decision | Classification metrics use argmax of the uncalibrated model (macro-F1 is the primary metric); "cost (Bayes)" uses argmin over classes of calibrated p · cost matrix | assumption |
| Best model | Highest mean validation macro-F1 among snapshot XGB, history XGB, GRU, LSTM, TCN, Transformer: history-feature XGBoost (class-weighted) | user spec (select on val) |

## Ablations, generalisation, predictor (milestone 4)
| Item | Value | Source |
|---|---|---|
| Final Task-A model | History-feature XGBoost with speed/heading added (the M2/M3 history model lacked them; it is kept as the "without speed/heading" ablation). Class weights, M2-tuned hyper-parameters, bias + temperature calibration | measured (val), assumption |
| Ablation protocol | One change at a time to the final model, 5 seeds, same splits. Window ablation recomputes the window statistics over the last w s (slope windows clipped to w); handover history (time since / count of earlier executions) is event-based and kept in every variant. K ablation: only the strongest K neighbours are reported; target features missing when the target is not among them. L1/L3 ablation drops every RSRP feature of the other layer; SINR kept | assumption |
| GRU window ablation | Same GRU and learning rate (1e-3, chosen in M3) on the last 0.2 / 0.5 / 1 / 2 s, pooled to 40 ms | assumption |
| Generalisation scoring | Held-out models scored on the main-split test environments of the held-out condition, side by side with the main (all-condition) model on the same rows; also on every held-out environment | assumption |
| Lead time | Decision → failure event: TOO_LATE = next RLF of the UE; TOO_EARLY / WRONG_CELL = RLF within T_store after the attempt's handover execution, else the execution itself (handover failure; lower bound, HOF events are not in the index); PING_PONG = the UE's next handover execution after this attempt's execution | assumption |
| Predictor package | `predictor/` needs numpy + xgboost only; re-implements the window statistics (tested equal to the training features); inputs: raw window (serving + top-4, 10 ms, ≥ 2 s) + context dict (mechanism, target column, speed, heading, parameters, optional handover history; missing optional values → "no recent handover"). Model: models/phase2_predictor (v2 data and NO class weights since the 2026-12-09 revision, chosen by the user because Phase 3 consumes probabilities: lower calibrated cost and better PR-AUC/NLL than the class-weighted M4 model; v1 class-weighted model in models/phase2_predictor_v1; seed-0 training split, early-stopped round count stored and used). predictor.json records three test numbers: argmax of the calibrated probabilities, argmax before calibration (the comparison-table definition) and the cost of decide(); consumers use the probabilities or decide() | assumption |
| LTM attempt origin | Phase 2 revision (2026-12-09, user-approved fix): tested `ctx__ltm_kept` (attempt opened automatically after an LTM switch, known at decision time) as an input, same hyper-parameters, 5 seeds. No metric changed beyond the CI on any subset, because `hist__time_since_ho_s` already identifies these attempts exactly (0.01 s vs ≥ 0.2 s for trigger-opened LTM attempts). Not shipped; `predictor` accepts an optional `attempt_origin` context key for models exported with `--origin-feature` (`scripts/phase2_origin_feature.py`) | measured |

## Task B: rolling early warning (milestone 4)
| Item | Value | Source |
|---|---|---|
| Data | Generator option `logging.periodic` (off by default; decision samples unchanged, tested): every 0.1 s, every 2nd UE, connected UEs only, 2 s window average-pooled to 40 ms. 60 LTM episodes at ISD 150 m (30 default parameters, seeds 69000–69029; 30 randomised, seeds 70100–70129; generator args --base-seed 60000/61000 with --episode-offset 9000/9100), 841 k snapshots, 1.65 GB | user decision (2026-12-08); sizes measured |
| Label | Positive if the UE's next link failure (RLF or HOF) starts within H ∈ {0.5, 1, 2} s after the snapshot (strictly after); ping-pong excluded. Snapshots whose horizon passes the end of the episode with no failure seen are censored | user decision (2026-12-08) |
| T310 subset | With T310 = 1 s, ~98 % of positives at H ≤ 1 s already have T310 running at the snapshot (the failure is under way). Results are reported on all snapshots and on "pre-T310" snapshots; `t310_running` is recorded for this split only, never an input | measured |
| Models | Snapshot XGBoost (last 40 ms step), history XGBoost (window statistics, dt 40 ms), one binary model per H; GRU with one sigmoid output per H (masked BCE, sqrt positive weighting, every 2nd snapshot for training). Context: LTM parameters, speed, heading. Calibration bias + temperature (Platt) on val; alarm threshold maximises val F1 | assumption |
| Splits | By simulator seed, 70/15/15 stratified by source (default / randomised), test fixed by `seed`, 5 re-partitions | user spec |
| Pre-T310 operating point | Phase 2 revision (2026-12-09, user-approved fix): alarm threshold maximising F1 on pre-T310 validation snapshots, one threshold applied to every snapshot (no T310 state needed at run time); calibration unchanged. Also evaluated: XGBoost trained / early-stopped / calibrated on pre-T310 snapshots only. It gave no useful gain before T310 and was much worse once T310 runs, so it was not adopted (`scripts/phase2_taskb_pre_t310.py`) | measured |

## Phase 3: RL controller with the frozen predictor (milestone 1, 2026-12-09)
| Item | Value | Source |
|---|---|---|
| Simulator | Phase 3 runs on the final simulator `sim_v2/hosim` (the editable install exposes v1; `controller/simpath.py` puts sim_v2 first and refuses a v1 import). Overrides as the v2 datasets: `command_delivery: bler_curve`; windows not recorded (Phase 3 keeps its own 2 s history) | user decision (v2 is final, 2026-12-08); `config/phase3.yaml` |
| Per-UE parameter hook | `HandoverMechanism.pv / set_ue_params / clear_ue_params / set_ue_max_candidates / effective_params` (sim_v2/hosim/procedures): optional per-UE values that take precedence over the serving cell's (NaN = cell value). Empty by default: tests pass unchanged and a replay of `results_v2/dataset` reproduces all 9,812 attempt labels. Attempts log the parameters in force for the UE | user approval (2026-12-09) |
| Main control mode | Per-UE, event-triggered (`hosim.env.EventDecisionEnv`, mode per_ue_event). Decision point = the mechanism's entering condition with the MOST permissive offset of the action set (A3: Mn − Hys > Mp + 0 dB on L3; CHO: preparation condition at prep offset −4 dB; LTM: L1(nbr) > L1(serv) + 0 dB at L1 report instants), on the rising edge and again every 0.5 s while it holds, so every possible handover is preceded by a decision. CIO is ignored in the watch condition (all CIOs are 0). Only connected UEs without a command / switch in flight are asked. The UE keeps its parameters until its next decision | user approval of the proposal (2026-12-09); 0.5 s re-decision period: assumption |
| Secondary control mode | Per-cell periodic, every 1 s (`period_s`, range 1–5 s): every cell decides; per-cell state = mean of its connected UEs' states with the cell's parameters and UE share. CHO max candidates chosen by a cell applies to the UEs it serves at that moment | user spec; aggregation: assumption |
| Actions | Discrete. A3: a3-offset change {−2..+2} dB × TTT step {−1, 0, +1} on the TS 38.331 list within 40–1280 ms (15). LTM: LTM offset change × TTT step on {0, 40, 80, 120, 160, 240, 320, 480, 640} ms (network-side TTT, multiples of the 40 ms L1 report; not an RRC value set) (15). CHO: exec-offset change {−2..+2} × prep-offset change {−1, 0, +1} dB × max candidates {1..4} (60). Offsets clipped to A3/LTM/exec [0, 8] dB, prep [−4, 4] dB; TTT stops at the list ends. A3 hysteresis is not controlled (stays 1 dB). Continuous version: absolute values in the same ranges, offsets snapped to 0.5 dB. No overrides: the action is applied after clipping only | user spec; ranges from `tuning` in sim_v2/config/default.yaml |
| Reward (per decision) | −(outcome costs) − penalties + throughput term. Outcome costs = Phase 2 `cost_matrix[true][SUCCESS]`: TOO_LATE 5, TOO_EARLY 4, WRONG_CELL 4, PING_PONG 2, SUCCESS 0. Extra labels: TOO_LATE_NO_HO 5, RLF_SOURCE_REEST_SOURCE 5, RLF_SAME_CELL 5, FAILURE_REEST_TARGET 4, PREP_RELEASED 0, PREV_HO_FAILURE 0 (charged to the earlier handover through its label), UNRESOLVED 0 (counted). Penalties: 1 per s of interruption + outage, 0.01 per measurement report, 0.02 per preparation, 0.01 per RRC reconfiguration, 0.0005 per L1 report, 0.02 per reserved cell-second; throughput weight 0 by default | user spec (costs); extra-label costs and penalty weights: assumption |
| Delayed credit | A decision owns its agent until the agent's next decision. Outcomes are charged to the decision in force when the outcome was FIXED (the attempt's HO_EXEC, or the RLF that ended it); the label may arrive later (ping-pong after T_pp, success after max(T_store, T_pp)) and the transition waits for it. RLFs within T_store of a handover into the cell are that handover's outcome (no double count). Next state = the agent's state at its next decision; gamma discounts per decision. Labels were polled every 0.1 s in milestone 1; from milestone 2 they are assigned once at the end of the episode (`label_poll_s: 0`): labels are final once assigned, so transitions and rewards are identical (checked on an episode), at less than half the run time. After the 60 s decision period the simulation runs 1.5 s more without decisions so labels resolve; anything still open is UNRESOLVED | assumption (design approved 2026-12-09) |
| Discount factor | gamma = 0.9 per decision; sensitivity {0, 0.5, 0.9, 0.99}; gamma = 0 = contextual bandit | user spec |
| State | Calibrated predictor probabilities (5; omitted in the ablation); serving / best-neighbour L3 RSRP and SINR now; their least-squares slopes over the last 0.5 s and the margin slope; speed, time since last handover (cap 10 s), handovers in the last 5 s; mechanism one-hot; controlled parameters scaled to [0, 1]; load = UEs on the serving cell / all UEs (cell load itself is fixed at 1.0). The candidate target for the predictor is the strongest neighbour (window column 1) | user spec; feature details: assumption |
| State normalisation | Mean / std (floor 1e-3) fitted once on states from training-side episodes (seeds 300000+, fixed and random policy alternating, 4 episodes per mechanism), then frozen | user spec |
| Predictors | Main: the shipped XGBoost (`models/phase2_predictor`). Differentiable: the Phase 2 weighted-CE GRU, seed 0 (`results/phase2_v2/cache/seq_runs/wce_gru_s0.pt`), bias + temperature calibration refitted on its Phase 2 validation logits, exported to `models/phase3_torch_predictor` (raw-window round trip exact; test cost 0.547). `freeze_predictor = True` in Phase 3 | user spec (report both); GRU choice: tied with TCN/LSTM on cost, simplest for joint training |
| Seeds | Training episodes 100000+, evaluation 200000+, normaliser 300000+; all disjoint from the Phase 1 / 2 dataset seeds (1000–70129) | assumption |

## Phase 3: baselines and evaluation (milestone 2, 2026-12-09)
| Item | Value | Source |
|---|---|---|
| Scenarios and seeds | 8 scenarios = speeds {3, 30, 60, 120} km/h (all UEs at one speed) × ISD {150, 100} m, 50 UEs, 60 s per episode. Evaluation seeds 200000 + 1000·scenario + e (5 per scenario, the same for every controller); tuning seeds 100000 + 1000·scenario + e (2 per scenario) for every baseline choice; agent training seeds 150000+; validation (learning curves) 400000+. Evaluation seeds are never used to choose anything | assumption; user spec (separate train / eval seeds) |
| Total cost | Phase 2 outcome costs of ALL attempts and RLFs without attempt after warm-up, per UE-minute (TOO_LATE 5, TOO_EARLY / WRONG_CELL 4, PING_PONG 2, RLF-only labels as in the reward). Independent of decision points, so it compares controllers with and without per-UE decisions | assumption |
| Confidence intervals | 95 % t-interval. Overall and per speed: mean of per-scenario means, CI from the combined per-scenario standard errors (scenario differences are not noise) | assumption |
| Default | Configured parameters throughout (A3: offset 2 dB, hysteresis 1 dB, TTT 160 ms) | sim_v2/config/default.yaml |
| Oracle static | Grid A3 offset {0..8} dB × TTT {40, 80, 160, 320, 640, 1280} ms (54 settings), best per scenario on the tuning seeds, set before warm-up. "Oracle" = scenario known, not evaluation seeds | user spec |
| Bayesian optimisation | Per scenario, GP (Matern 2.5 + white noise) on mean tuning-seed cost, expected improvement on offset 0..8 dB (0.5 dB steps) × 13 TTT values; 6 random + 14 EI settings; final = evaluated setting with the lowest posterior mean | user spec; budget: assumption |
| Rule-based MRO | Per cell, per period: late = TOO_LATE + TOO_LATE_NO_HO, early = TOO_EARLY + PING_PONG of the cell's outgoing attempts labelled in the period; if they differ: offset ∓ step and TTT ∓ steps toward the side with fewer failures; counters reset. WRONG_CELL is not counted (neighbour-specific; CIOs are not controlled). Period {1, 5} s × offset step {0.5, 1, 2} dB × TTT steps {0, 1} tuned on the tuning seeds (one setting for all scenarios); labels polled every 0.5 s for this baseline | user spec ("well-tuned steps"); rule: classic MRO counters, assumption |
| Predictor + hand rule | At each per-UE decision the Phase 2 XGBoost's cost-optimal class sets a fixed change: TOO_LATE → offset −d, TTT −s; TOO_EARLY / PING_PONG → offset +d, TTT +s; WRONG_CELL → offset +d; SUCCESS → keep. d ∈ {1, 2} dB, s ∈ {0, 1} tuned on the tuning seeds. The base paper's own HCP_choose moves the other way (predicted ping-pong / too-early resets a high HOM to 2.5 dB; predicted too-late raises a low HOM to 7.5 dB); its HOM sign convention is undocumented, so the MRO directions are used [TODO-VERIFY] | user spec; direction: assumption |
| Base paper, corrected (Sun et al.) | From their public code (external/HO, read, not run): per handover event an absolute HOM from {0, 0.5, …, 10} dB; state [serving id, target id, RSRPs, SINRs, distance, speed, direction]; XGBoost type → HCP_choose override; reward −(cumulative PP + TL + TE rates); one hidden layer of 10, RMSProp 0.01, memory 500, batch 32, target copy every 300 learns, gamma 0.6 default. Corrected version: the same per-UE decision points as our agents; state = serving / best-neighbour L3 RSRP and SINR, speed, heading (sin, cos) plus the predictor's cost-optimal class one-hot (ids and distance dropped: labels / unobservable); actions = absolute HOM 0..8 dB (0.5 dB) × TTT {40..1280} ms (102); plain DQN, one hidden layer of 64, Adam 1e-3, Huber loss, replay 200 k, batch 64, target copy every 1000 steps, gamma 0.9. Bugs fixed: (1) replay stores the action index; (2) gradient steps after every round of episodes (0.25 per transition), not once per episode; (3) per-event reward with delayed credit, not a cumulative rate; (4) gamma from config with a sensitivity study; (5) standardised states (training statistics); (6) predictor loaded once; (7) no overrides; (8) their target network is evaluated on the current state (built on the `s` placeholder), here on the next state | user spec; architecture sizes: assumption |
| Training loop (all value-based agents) | One round = 10 episodes on training scenarios drawn with a seeded RNG, run in parallel with a fixed policy snapshot; then 0.25 gradient steps per new transition once 2000 are stored; epsilon 1 → 0.05 linearly over 8 rounds; 12 rounds; greedy validation on 4 episodes every 2 rounds; checkpoint after every round (agent, optimiser, target, replay, RNG) and resume. Several runs (seeds / agents) advance side by side in one worker pool; each run's data and updates are those it would have alone | assumption |
| Speed-ups (results unchanged) | Episode-end labelling done once (the wrapper reuses `sim.results()`); the Phase 2 XGBoost history features computed with all series stacked (`controller/fastfeat.py`, installed in the running process only; bit-identical to `predictor.history_features`, tested); finished evaluation / tuning episodes cached by content hash (`results/phase3/job_cache`). An A3 episode with the predictor went from 21.8 s to 9.3 s with identical transitions, states and KPIs | measured |

## Phase 3: learned controllers (milestone 3, design, 2026-12-09)
| Item | Value | Source |
|---|---|---|
| Agents | Double DQN (dueling head, two hidden layers of 128, target network, replay, per-round gradient steps) and a contextual bandit, each with and without the predictor probabilities in the state, on A3, then LTM, then CHO; 5 training seeds each | user spec |
| Contextual bandit | Neural epsilon-greedy: the same network regresses each decision's own credited reward (gamma = 0, so no bootstrapping, target network, double or dueling). Chosen over LinUCB because the state is non-linear in the predictor probabilities and it shares the tested training pipeline; same exploration schedule as the DQN | user spec (LinUCB or neural epsilon-greedy); choice: assumption |
| Huang et al. 2023 (CHO) | Reproduced from the idea only [TODO-VERIFY against the paper]: a recurrent model predicts link failure and the CHO margin is adapted. Here the RNN is the frozen Phase 2 GRU; at each CHO decision p_fail = P(TOO_LATE); p_fail ≥ threshold → exec offset − step; otherwise + step back toward the configured exec offset (never above it); prep offset and candidates unchanged. Threshold {0.3, 0.5, 0.7} × step {1, 2} dB tuned on the tuning seeds | user spec; details: assumption, flagged |
| LTM / CHO baselines | As for A3. Oracle grid: LTM offset {0..8} dB × LTM TTT {0, 40, 80, 160, 320, 640} ms; CHO exec offset {0, 1, 2, 3, 4, 6, 8} dB × prep offset {−2, 0, 2} dB × max candidates {1, 2, 4} (63 settings, coarser than A3 to bound cost). BO: LTM offset 0..8 (0.5 dB) × 9 TTTs; CHO exec 0..8 (0.5 dB) × prep −4..4 (1 dB) × candidates 1..4. MRO / predictor rule act on the first two action dimensions (CHO: exec and prep offsets; no TTT step). The base-paper DQN is A3 only | assumption |
| Agent evaluation | Every trained seed on the first 2 evaluation seeds of each scenario (5 seeds × 2 = 10 episodes per scenario); baselines on all 5. CI over seeds × episodes | assumption (compute budget) |
| Agent training budget (2026-12-10) | lr 1e-4, 20 rounds × 10 episodes, 1-step targets, for all four agents. The learning rate is a user decision: lr 1e-4 and 1e-3 are not distinguishable in the A3 diagnosis (results/phase3/m3_diag/DIAGNOSIS.md); 3-step returns raise cost above default. A scripted policy that uses only the RL action set to steer each UE toward the oracle setting reaches 21.8 vs oracle 21.4 (default 24.8), so the action set and state are not the limit | measured; choice: user decision |
| Loss and discount of the learned controllers (2026-12-10) | Huber delta 10 for every M3 agent (delta 1 under-weights failures: mean reward −1.43, Huber-1 estimate −0.42). DQNs discount by elapsed time: gamma 0.9 per `reward.discount_ref_s` = 2 s (20 s horizon; assumption), each outcome cost discounted to the time it happened, because per-decision discounting rewards delaying handovers to get more decisions (DIAGNOSIS.md sections 4–6). Bandits (gamma 0) get only the loss fix | measured on A3; choice: user decision |
| Base-paper baseline in M3 | `base_paper_fix`: the M2 base-paper agent retrained with the same loss and discount fixes and 20 rounds, lr 1e-3 as in M2, so the comparison is fair; the M2 version is reported too | user decision |
| n-step option | `dqn.n_step` (default 1) / per-agent `n_step`: returns over each UE's chain of decisions within an episode, bootstrap discounted by gamma^n, truncated at the UE's last decision. Diagnostic only; not used in M3 | assumption |

## Phase 3: evaluation and studies (milestone 4, 2026-12-12/13)
| Item | Value | Source |
|---|---|---|
| Full evaluation | DQNs (with / without predictor) and base_paper_fix on all 5 evaluation seeds per scenario, so every controller in the main table runs the same 40 episodes per mechanism; bandits stay on 2 seeds (already worst, not re-run) | assumption (compute budget) |
| Study budget | `m4.study_seeds` = 3 training seeds per study agent, evaluated on the first `study_agent_episodes` = 2 evaluation seeds per scenario; same training settings as M3 dqn_pred otherwise | assumption (compute budget) |
| Discount study | gamma (per `reward.discount_ref_s` = 2 s) in `reward.gamma_grid` = {0, 0.5, 0.99} besides the chosen 0.9, A3 | user spec (gamma study); grid: assumption |
| Predictor study | The frozen GRU (`models/phase3_torch_predictor`) in place of XGBoost in the state, A3 | user spec |
| Generalisation splits | A3; unseen speed: train 3/30/60 km/h, test 120 km/h; unseen density: train ISD 150 m, test ISD 100 m; test on all 5 evaluation seeds of the held-out scenarios | assumption |
| Transfer A3 → LTM | Zero-shot: each of the 5 A3 dqn_pred seeds run on LTM unchanged (same action indices: offset step × TTT step). Fine-tuned: from A3 seeds 0-2, 5 more rounds on LTM, epsilon schedule started at round 8 (`eps_round_offset`, = eps_end) so it does not re-explore from scratch | assumption |
| Normaliser under transfer | `m4.transfer.normalizer: target`: a policy run or fine-tuned on another mechanism uses that mechanism's training-side state statistics. The first M4 run kept the A3 statistics; the mechanism one-hot is constant within A3 (std floor 1e-3), so LTM's one-hot became ±1000 and both transfer agents failed. That run is kept in `results/phase3/m4/bug_source_normalizer/` | bug found in M4; fix: assumption |
| Huang et al. finding | P(TOO_LATE) ≥ 0.7 on 2-10 % of CHO decisions; the policy acts on 3-15 %, but can only lower the exec offset below the default 2 dB while the best static settings use 4.5-8 dB, so it stays close to default (identical on 30 of 40 evaluation episodes). Reported as is; a variant anchored at the tuned static setting needs the user's OK | measured |
| Phase 4 gradient check | `tests_phase3/test_phase4_gradients.py`: frozen predictor gets no gradient; unfrozen gets finite non-zero gradients through probabilities → Q-network → TD + NLL loss; predictions unchanged by unfreezing | measured |
| Not run | PPO / SAC (continuous action space built, not trained) | time budget |
| Normaliser of training subsets (2026-12-13) | A run with `train_scenarios` fits its state normaliser on those scenarios only (own cache key `..._sc-<scenarios>`). The first gen_unseen_speed / gen_density run used the all-scenario normaliser, which leaked held-out feature statistics and flattered them (56.7 vs 63.8 at 120 km/h); kept in `results/phase3/m4/bug_gen_normalizer/`. Agent evaluation cache keys include the SHA-1 of the weights file | fix of an error found in the post-M4 check |

## Phase 4: joint training (milestone 1, 2026-12-13)
| Item | Value | Source |
|---|---|---|
| Framing | Main claim: joint vs two-stage under identical conditions. Both stay behind the per-scenario tuned static baselines (Phase 4 M0: 0 of 24 cells better); this is reported, no extra baseline added | user decision |
| Reference predictor | The shipped, unweighted history XGBoost (the one the Phase 3 controller used), its 5 Phase 2 seeds and partitions | assumption (the predictor the two-stage controller actually used) |
| Differentiable predictor | Option A: MLP 181 → 256 → 256 → 5 (ReLU, dropout 0.1) on the XGBoost's features; standardised with training stats, clipped to ±8σ, NaN → mean; Adam lr 1e-3, batch 512, early stopping on validation NLL (patience 8) | assumption |
| Distillation | loss = (1 − α) CE + α T² KL(teacher ‖ student), α = 0.5, T = 1; teacher = out-of-fold XGBoost (5 folds grouped by simulator seed) calibrated by bias + temperature on the reference's validation outputs | user spec (distillation); α, T, out-of-fold: assumption |
| Acceptance rule | Per metric (macro-F1, PR-AUC of each class): MLP mean over seeds ≥ reference mean − reference 95 % CI half-width; ECE after temperature scaling ≤ 0.02 | user spec; "within the CI" read as "not below the CI" |
| Controller predictor | Seed-0 distilled MLP, calibrated by bias + temperature (as the XGBoost in Phase 3) | assumption |
| Two-stage reference | Phase 3 `dqn_pred` agent and settings with the frozen seed-0 distilled MLP; 5 seeds per mechanism; stage A rounds 1–15 (shared start for every Phase 4 method), stage B resumed to round 20 | assumption (equal budget for all methods) |
| Reference vs Phase 3 controller | MLP reference minus XGBoost `dqn_pred`: LTM +0.26 (p 0.009, more ping-pongs), CHO +0.10 (n.s.), A3 −0.02 (n.s.). Joint methods are compared with the MLP reference, not with Phase 3 | measured (`results/phase4/m1/TWO_STAGE.md`) |
| Joint start and budget | DW and E2E start from the stage-A (round-15) checkpoint and run rounds 16–20 with the reference's training episode seeds and gradient steps per new transition. Scenario draws share the run's RNG with replay sampling (Phase 3 trainer), so after round 16 the drawn training scenarios differ between methods; episode seeds do not | assumption (equal budget) |
| Labelled rows | Phase 2 Task A rows of the controller predictor's split (seed 0) for the run's mechanism: train rows for the losses, validation rows for early stopping / calibration, test rows for predictor metrics | assumption |
| Controller states of labelled rows | Rebuilt from the predictor's own features (exact match to StateBuilder, tests_phase4/test_joint_features.py); cell load set to the normaliser mean (Phase 2 rows have none) | assumption |
| DW regret | Q-values of the round-15 controller: max_a Q(s_y, a) − Q(s_y, argmax_a Q(s_p, a)), s_y = state with one-hot true label; weight = 1 + κ · regret / mean regret, κ = 1. One-hot states are outside what the controller saw in training (LTM: TOO_EARLY rows get weights up to ~300–570) | user spec (practical version); κ: assumption |
| DW predictor | Fine-tuned from the M1 MLP with the M1 loss (CE + teacher KL, α 0.5) weighted per row; Adam lr 1e-4, early stopping on weighted validation NLL; bias + temperature recalibrated on validation; then frozen for rounds 16–20 | assumption |
| E2E | loss = Huber TD + λ · CE on labelled rows (batch 256), λ ∈ {0.1, 0.3, 1, 3}; predictor lr = 0.1 × controller lr, all layers; predictor probabilities of replayed transitions recomputed with gradients for transitions collected from round 16 on (stage-A transitions keep their stored probabilities, no gradient); the M1 calibration (T, b) stays fixed inside the trained predictor | user spec; storage / replay handling: assumption |
| E2E CE weighting | Unweighted CE (class-weighted moved P(SUCCESS) 0.54 → 0.31 and ECE 0.011 → 0.055 in one smoke round); class-weighted kept as an ablation | user decision 2026-12-14 |
| λ selection | λ sweep on LTM, seeds 0–2; λ chosen on the mean validation cost of the last 2 validations (never on evaluation episodes); chosen λ also on seeds 3–4 | user decision 2026-12-14 (compute plan) |
| CHO max candidates of labelled rows | Not a predictor feature; Phase 2 never randomised it (sim_v2 tuning ranges), so every row ran the simulator default 4 (config joint.rows_max_candidates) | exact (from the dataset generator) |
| ALT schedule | K = 5 cycles, one per joint round (16–20). Each cycle after the round's episodes: predictor phase of M steps, then N controller steps. N = the reference's DQN steps for the round (0.25 × new transitions); M = N, so ALT takes as many predictor steps as E2E. Batch 320 labelled rows per predictor step (= E2E's 64 replayed states + 256 CE rows); predictor lr 0.1 × controller lr (as E2E) | user spec ("compute matches E2E"); exact K / N / M split: assumption |
| ALT predictor loss | The DW loss (regret-weighted CE + teacher KL, α 0.5, κ 1) on the labelled rows; regrets recomputed with the CURRENT Q-network at the start of each cycle ("recent controller"), not on the controller's own transitions (those carry no Phase 2 failure label); bias + temperature recalibrated on validation after each phase; probabilities stored in the replay buffer recomputed for transitions with stored inputs (rounds 16+) | assumption |
| E2E on CHO / A3 | λ = the value selected on LTM validation (0.1); no per-mechanism sweep | assumption (compute) |
| Shield rules | Block LATER actions if P(TL) + P(WC) > θ_late, EARLIER ones if P(PP) + P(TE) > θ_early, on the calibrated probabilities the controller sees. Direction = effective (clipped) change of the timing parameters (A3 / LTM offset and TTT; CHO execution and preparation offsets; up = later); a mixed action is both; CHO max candidates neutral. "No change" is never blocked; fallback to it if all actions are blocked | user spec; parameter directions: assumption |
| Shield thresholds | θ = (1 − r) quantile of the risk score over the mechanism's validation rows whose class the rule does not target (target false-block rate r = 0.10), per agent from its own predictor; r ∈ {0.05, 0.1, 0.2, 0.3} swept in M4 | user spec (example value) |
| Shielded policy | Greedy = best allowed Q; exploration = uniform over allowed actions. Intervention = the unshielded choice (same random draws) would have been blocked. Shield-off evaluation through the joint rollout reproduces the normal evaluation exactly (checked) | assumption |
| Shield during training | The two-stage reference trained rounds 1–20 with the shield on (LTM, 5 seeds; same training episodes, budget, M1 predictor) vs the unshielded stage A + B. The unshielded curves have no RLF column, so training failures are compared through the training-episode cost (which includes every failure's cost) | assumption (compute) |
| Lagrangian | Not run in M3 (optional in the spec; compute) | deferred |
| Avoidable failures (M4) | RLFs per UE-minute by the sim-v2b avoidability class (AVOIDABLE / LATE_ONSET / MARGINAL / UNAVOIDABLE / UNKNOWN; labeling.avoidability), counted after warm-up in controller/rollout.run_episode (additive KPIs `rlf_av_*_per_ue_min`; no existing output changed). The older coverage_class is not used (it classes every TOO_LATE as AVOIDABLE on dense grids) | user approval 2026-12-16 (Phase 3 code change) |
| M4 study seeds | Ablations, cost variants, transfer fine-tuning, generalisation and the shield sweep use training seeds 0–2 (main comparison: 0–4); shield sweep with 2 evaluation episodes per scenario | assumption (compute; as Phase 3 M4 study_seeds) |
| Cost-matrix ablation | TOO_LATE cost 3 and 10 (default 5): reward.outcome_cost TOO_LATE and TOO_LATE_NO_HO, and the Phase 2 cost-matrix row TOO_LATE (SUCCESS / PING_PONG columns). Reference and DW fine-tuned rounds 16–20 from the shared round-15 checkpoint (trained at the default cost) and scored under their own cost; the default-trained agents also scored under each cost. Defaults unchanged | user decision 2026-12-16 (fine-tune from round 15) |
| DW in the cost ablation | Regret from the cost matrix (Bayes action under p vs the true class), not the round-15 Q-values: those were learned under the default cost and cannot see a new one. Also run at the default cost as its own comparison point | assumption |
| Generalisation | Phase 3 splits on A3: train on 3/30/60 km/h (test 120), train on ISD 150 m (test 100). Stage A (rounds 1–15) on the training scenarios only (normaliser fitted on them; validation on them), then the reference (frozen M1) and DW (regrets on the labelled rows of the training speeds / ISDs) for rounds 16–20. The M1 predictor itself was trained on every speed and ISD (shared by both methods): the test is of the controller and the joint step, not of the predictor | assumption |
| Transfer | A3-trained reference / DW on LTM: zero-shot (target-mechanism normaliser, as Phase 3) and fine-tuned 5 rounds from the final weights (epsilon schedule from round 8), each keeping its own predictor | as Phase 3 m4.transfer |
| Bootstrap | Resampling unit = evaluation environment (scenario × evaluation seed), each environment's cost averaged over the training seeds; 2000 resamples, percentile 95 % interval; reported next to the t interval, Wilcoxon signed-rank over environments, dz, and the seed-level t-test | user spec (bootstrap over evaluation environments) |
| Decision diagnostics | DW agent episodes (LTM, 120 km/h, training seed 0); at each decision the reference's greedy action on the same non-predictor state with its own M1 probabilities (both agents share the round-15 normaliser). Only DW's outcome is observed: disagreements are described, not scored counterfactually | assumption |
| M4 plots | `scripts/m4_plots.py` reads only the M4 tables. Validation cost is logged every other round, so the curves join the logged rounds. The shield-training plot compares training-episode cost, because the Phase 3 trainer logs no per-round RLFs for the reference. Palette and dpi are in `config/phase4.yaml` `m4.plots` | presentation only |
| Decision disagreement | The 86.6 % action disagreement compares two separately trained Q-networks (each also uses its own predictor), so it is mostly network divergence among near-tied actions, not the predictor. It is reported as description, not as evidence for either method | M4 diagnostics |

## Phase 5: freeze and final test set (milestone 0, 2026-12-17)

| Item | Choice | Source |
|---|---|---|
| Frozen methods | DW (best Phase 4 joint variant), DW + shield (late rule only, false-block rate 0.10), two-stage reference (frozen M1 MLP, same pipeline), no-predictor DQN (Phase 3), corrected base-paper DQN (A3), fixed 3GPP default, BO (per-scenario, re-tuned on tuning seeds), MRO, predictor rule, Huang (CHO). Grid oracle static dropped (BO >= it on every mechanism in Phase 3). Every learned method: training seeds 0–4. Exact files, SHA-256 and last-changing commits in `results/phase5/manifest.json` | user decision 2026-12-17 (reduced design, BO-only re-tuning) |
| Shield thresholds | Fixed at freeze time from each DW agent's own predictor on the Phase 2 validation rows of its mechanism (as Phase 4); early-rule threshold set to +inf (rule off) | Phase 4 recommendation |
| Final test seeds | 900000 + 1000 × scenario index + e, e < 5, for all 90 scenarios of the full factorial (the index is fixed by the factorial order, so subsets never change a scenario's seeds). Every development seed is < 500000 (checked against seeds observed in result files and against the Phase 3/4 seed formulas) | assumption |
| Other Phase 5 seed blocks | tuning 800000+ (per-scenario baselines on new scenarios, development side), timing 700000+ (M0 runtime only), legacy 990000+ (M2 base-paper scenario) | assumption |
| Trajectories | Generated from the simulator's own deployment + mobility code with each seed's named RNG streams (identical to a real episode: tested); SHA-256 fingerprints over every 10 ms step are tracked, positions at 1 s are kept in a git-ignored npz | assumption |
| Scenario factors | speed {3, 30, 60, 120, mixed = sim_v2 25 % mix}, ISD {100, 150, 200} m, interfering-cell load {0.5, 0.75, 1.0}, mobility {random waypoint, Manhattan} with every UE on that model. Training used load 1.0, ISD 100/150, one speed per scenario and the sim_v2 model mix (straight line 0.34 / RWP 0.33 / Manhattan 0.33): ISD 200, loads < 1, mixed speed and single-model mobility are all outside the training conditions | user spec; training conditions from config/phase3.yaml |
| Validation seeds in the inventory | Observed validation seeds reach 407007 (k = 0..7): about 100 cached episodes from a diagnostic run used 8 validation episodes; the main Phase 3/4 training used 4 (≈1070 cached episodes for each k = 0..3), as config/phase3.yaml says | job-cache inventory |
| Pre-registered hypotheses | H1 DW < two-stage (cost), H2 DW < two-stage (avoidable RLFs), H3a/b DW + shield < DW (avoidable RLFs / cost), H4a/b DW / DW + shield < BO (cost), H5 DW < no-predictor DQN (cost). Supported only if the Holm-corrected environment-level Wilcoxon test is significant in that direction AND the seed-level mean difference has the same sign | M0 plan, user-approved design |
| Matrix design | reduced: LTM all 90 scenarios × 3 final-test seeds; CHO and A3 the 50 core scenarios × 5 seeds | user decision 2026-12-17 |
| M1 smoke-run disclosure | The first M1 wiring check (2026-12-17 23:06) ran 26 episodes (one per method and mechanism, training seed 0) on ONE final-test environment (v3_isd100_load0.5_rwp / v3_isd150_load0.5_rwp, rank-0 seed) and 6 BO-tuning episodes per mechanism on tuning seeds. Nothing was tuned, chosen or changed from them; their outputs were deleted. The smoke mode now uses the development-side blocks 700000+ / 600000+ only | disclosure |
| Paper framing (M1 discussion) | Option A: decision-focused prediction vs two-stage as the method claim; per-scenario BO presented as an offline per-scenario tuned static reference (stated plainly as cheaper and seed-robust); seed fragility of LTM H1/H5 reported in the main text | default taken 2026-12-20 (user said "start M2" without choosing) |
| M2 sensitivity design | LTM and CHO; 30/60/120 km/h × random waypoint / Manhattan at ISD 150 m, load 1.0; 8 perturbations + nominal, all config overrides (config/phase5_m2.yaml); 5 final-test seeds of the nominal scenario, so every perturbed environment is paired with its nominal one. Methods: DW + shield, two-stage, BO. BO keeps its NOMINAL tuned settings (all methods frozen and unprepared for the perturbation) | assumption |
| M2 legacy scenario (base paper Table I) | Config-only approximation (config/phase5_m2.yaml `legacy`): 50 BSs (5 × 10 hex, ISD 150 m), 30 dBm, 3.5 GHz, BS 10 m, UE 1.5 m, −174 dBm/Hz, Qout −12 dB; log-distance exponent 3.67 → UMi all-NLOS (exponent 3.53) with 4 dB shadowing; "straight line / random move" → 50 % straight line + 50 % Manhattan; speeds 36 / 72 / 120 km/h; fast fading and the rest nominal. A3: corrected base-paper DQN, DW, DW + shield, two-stage, default; 5 legacy seeds (990000–990004) | user approval 2026-12-20 |
| M3 real data substitute | The IIT Madras dataset (arXiv 2605.12453) is not public (release "upon acceptance"). Substitute: NUWiNS CoNEXT'26 handover dataset, Zenodo 10.5281/zenodo.23677824, CC BY 4.0, trip2 only (1,000 of 1,064 runs read). Pickles loaded only through a restricted streaming unpickler (phase5/safe_pickle.py) | user approved search, download of the sample bundle and of trip2, 2026-12-20 |
| M3 real labels | Mapping in results/phase5/m3/TRIP2_LABEL_PROPOSAL.md with t_store = t_pingpong = 1 s; cell-changing 5G handovers only; failures = handover failure, T310, re-establishment, SCG failures (merged within 1 s); failures reconnecting to the target, without a stronger neighbour, or with no 5G cell within 10 s are excluded and counted | user approved 2026-12-20 |
| M3 real features | Phase 2 history features rebuilt from real 5G KPIs (phase5/realdata.py): L1 = L3 = reported SS-RSRP; neighbour/target SINR and all operator-parameter context features unavailable (NaN → scaler mean); mechanism context A3; slopes on real sample times | [assumption] |
| M4 complexity timing | Latency measured single-threaded (torch threads 1) on the development laptop (AMD Ryzen 5 5625U, Windows 11, CPU only), batch 1, 10,000 calls after 500 warm-up; end-to-end per-decision time taken from M1 episodes (median/p99 of episode means, 11 parallel processes, so an upper bound); training time = sum of curve.csv wall_s per round. | config/phase5_m4.yaml |
| M4 failure cases | Example environments chosen by fixed rules on M1 training-seed-0 environment means (absolute cost gap), not by hand; permutation importance by feature group on the Phase 2 test rows instead of SHAP. | config/phase5_m4.yaml |
| M4 reproducibility | No Makefile (make not installed); reproduce.sh quick/full in Git Bash. Quick mode spot-checks 24 final-test episodes (one per mechanism x method) against M1. | reproduce.sh |

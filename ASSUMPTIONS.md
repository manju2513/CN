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

## Radio link monitoring, handover and labels (milestone 2+; values in default.yaml, sources to be confirmed then)
See `config/default.yaml` inline tags. Planned label extensions (proposed, not yet confirmed by the user):
`CANCELLED` (trigger left before TTT expiry; not a handover attempt), `PREP_RELEASED` (CHO/LTM candidate
released without execution), `RLF_SOURCE_REEST_SOURCE` (RLF in source during a handover attempt with
re-establishment in the source), and handover-free RLFs logged as `TOO_LATE_NO_HO` / `RLF_SAME_CELL`.

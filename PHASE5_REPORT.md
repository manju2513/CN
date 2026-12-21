# Phase 5 report: final results for the journal paper

**Claim tested** (pre-registered in M0): decision-focused failure-type prediction lowers handover cost, especially
avoidable failures, for LTM (and CHO), compared with two-stage prediction and strong non-learning baselines.

**Verdict.**

- **Holds against two-stage prediction on CHO.** Cost is −4.4 %, avoidable RLFs −4.3 %, 4 of 5 training seeds.
  The gain is robust in all 8 M2 perturbations.
- **Holds only narrowly on LTM.** Cost is −1.7 %, but only 2 of 5 seeds are lower. Avoidable RLFs do *not* fall
  (+1.8 %).
- **No effect on A3** (+0.1 %, not significant).
- **Fails against per-scenario Bayesian-optimised static parameters (BO)** on every mechanism and in every
  sensitivity setting.
- **Does not transfer to real data as a classifier.**

The paper should use the "Option A" framing: decision-focused vs two-stage is the method contribution, and BO is a
static reference tuned per scenario offline, which the learned single policy does not reach.

Detailed milestone reports:

- `results/phase5/m0/` (freeze, seed check, timing)
- `results/phase5/m1/M1.md`
- `results/phase5/m2/M2.md`
- `results/phase5/m3/M3.md`
- `results/phase5/m4/failure_examples.md`
- `results/phase5/m4/complexity_stdout.txt`

## 1. What was run

| Milestone | Content | Commit |
|---|---|---|
| M0 | Methods and configs frozen (tag `phase5-freeze` = `fc31eb4`, 81 files with SHA-256 in `manifest.json`). Final-test seeds 900000+ are disjoint from every development seed. Hypotheses H1–H5 pre-registered. | `fc31eb4` |
| M1 | Final test, design "reduced": LTM 90 scenarios × 3 seeds = 270 environments; CHO and A3 50 × 5 = 250. 10 methods, learned ones × 5 training seeds, 19,980 episodes. BO re-tuned per scenario on tuning seeds (800000+) before any test episode. | `4d1514b` (run), `f6bd360` (report) |
| M2 | 8 one-at-a-time perturbations × LTM/CHO × 3 methods (5,940 episodes). Base-paper Table I scenario on A3 (config-only approximation, 315 episodes). | `4c89686` |
| M3 | Real data: the private IIT Madras set was not public. With the user's approval, the substitute was NUWiNS trip2 (Zenodo, CC BY 4.0): 2,947 5G handovers labelled. Zero-shot, fine-tuning and replay. | `5ac3930` |
| M4 | Complexity, failure traces, permutation importance, paper figures and tables, reproducibility kit, this report. | this commit |

**Statistics** (M1 and M2):

- The unit of analysis is the evaluation environment.
- A learned method's value is its mean over 5 training seeds.
- Paired Wilcoxon test with Holm correction, plus 95 % bootstrap CIs (2,000 resamples).
- Seed-level direction is reported next to every claim.

## 2. Headline numbers (for the abstract)

Costs are per UE-minute, M1 final test.

| | LTM | CHO | A3 |
|---|---|---|---|
| DW (decision-focused, joint) | 18.05 | 11.57 | 20.39 |
| Two-stage | 18.36 | 12.10 | 20.37 |
| DW vs two-stage | **−1.7 %** [−2.1, −1.3], 2/5 seeds | **−4.4 %** [−4.8, −4.0], 4/5 seeds | +0.1 %, n.s. |
| DW vs two-stage, avoidable RLF | +1.8 % (worse) | **−4.3 %**, 4/5 seeds | −4.3 % (not pre-registered) |
| DW vs 3GPP default | −17.9 % | −35.4 % | −9.3 % |
| BO static (per scenario) | **17.54** | **10.41** | **19.77** |
| DW vs BO | +2.9 % | +11.1 % | +3.2 % |

**Other headline results:**

- **Complexity.** DW adds no inference cost over two-stage: same network, 135k parameters, 0.27 MFLOP per decision,
  0.34 ms network forward. End-to-end time per decision is 2.3 ms median (shield 3.1 ms), on one CPU thread of a
  laptop.
- **Sensitivity.** The ranking BO < DW + shield < two-stage holds in 17 of 18 (setting × mechanism) cells.
- **Real data.** Zero-shot macro-F1 is 0.20, the same as always-SUCCESS. Ping-pong AUROC is 0.74–0.75.

**Suggested abstract sentence:**

> Trained end-to-end on the handover cost, the predictor lowers the cost of CHO by 4.4 % and its avoidable radio
> link failures by 4.3 % compared with a two-stage pipeline (250 unseen environments, Holm-corrected p < 10⁻²⁰ for both),
> and lowers LTM cost by 1.7 %. Per-scenario tuned static parameters remain 3–11 % cheaper.

## 3. Hypotheses

| H | Claim | LTM | CHO | A3 |
|---|---|---|---|---|
| H1 | DW < two-stage, cost | supported, fragile (2/5 seeds) | supported | not pre-registered |
| H2 | DW < two-stage, avoidable RLF | **not supported** | supported | not pre-registered |
| H3a | Shield < DW, avoidable RLF | supported (5/5) | supported (5/5) | not pre-registered |
| H3b | Shield < DW, cost | **not supported** | **not supported** | not pre-registered |
| H4a/b | DW (+ shield) < BO, cost | **not supported** | **not supported** | **not supported** |
| H5 | DW < no-predictor DQN, cost | supported, fragile (3/5) | supported | supported (5/5) |

Paper: `paper/tables/tab_hypotheses.tex`, `paper/figures/fig_hypotheses.pdf`.

## 4. M4 results

### 4.1 Complexity (`results/phase5/m4/complexity.csv`, `paper/tables/tab_complexity.tex`)

Measured on an AMD Ryzen 5 5625U, Windows 11, torch 2.15.0 CPU, one thread.

- **Network forward at batch 1:**
  - Q-network plus predictor (DW, two-stage): 0.34 ms mean, 0.8 ms p99.
  - No-predictor DQN: 0.18 ms.
  - Base-paper DQN: 0.06 ms.
- **End-to-end time per decision** in the final-test episodes (features, networks, shield):
  - DW and two-stage: 2.3–2.8 ms median, p99 of episode means 3.5–4.3 ms.
  - The shield adds about 1 ms.
  - Base-paper DQN: 6.0 ms, because its state is built per cell.
  - All of these are far below the 100 ms LTM decision period.
- **Training time per seed, wall clock on this PC:**
  - DW and two-stage about 14–15 h (they share 15 two-stage rounds; DW adds 5 joint rounds).
  - No-predictor DQN 8–19 h.
  - BO: 0.5–1.3 machine-hours of tuning episodes per scenario.
- **Memory:** process peak working set 313 MB, dominated by the Python and torch runtime. The model is 0.53 MB in
  fp32.

### 4.2 Failure analysis (`results/phase5/m4/failure_examples.md`, `paper/figures/fig_failure_cases.pdf`)

Five environments were chosen by rule, and all 20 re-runs reproduce M1 exactly.

- **LTM gains come from fewer ping-pongs.** In the best LTM environment, too-late and avoidable RLFs are identical,
  and ping-pongs drop from 250 to 164.
- **LTM losses come from more ping-pongs.** In the worst environment, ping-pongs rise from 78 to 98. The joint
  policy's parameter churn can create ping-pongs.
- **The CHO gain is in avoidable failures:** too-late events fall from 152 to 136 and avoidable RLFs from 156 to
  137.
- **At 3 km/h** the learned policies add needless handovers. Costs there are below 0.4 per UE-minute.
- **Permutation importance** (two-stage MLP, Phase 2 test): the predictor relies on serving-cell levels (macro-F1
  drop 0.079), the mechanism and parameter context (0.066) and target-minus-serving (0.061). Handover-history
  features contribute nothing.

### 4.3 Paper artefacts

- **Figures** in `paper/figures/`, one script each:
  - Shared style in `_style.py`.
  - Vector PDF at IEEE column width (3.5 in) or two-column width (7.16 in), serif 8 pt, embedded TrueType fonts.
  - Method identity is carried by marker shape, fill and gray level, so the figures read in grayscale.
  - The figures are: `fig_main_cost`, `fig_gain_heatmap`, `fig_cost_breakdown`, `fig_hypotheses`,
    `fig_sensitivity`, `fig_real_transfer`, `fig_failure_cases`.
- **Tables** in `paper/tables/`, all generated by `make_tables.py` (booktabs): `tab_main`, `tab_hypotheses`,
  `tab_sensitivity`, `tab_legacy`, `tab_real`, `tab_complexity`.

### 4.4 Reproducibility

- **`reproduce.sh quick`** ran in 13 min on this PC (`results/phase5/m4/reproduce_quick_log.txt`; every regenerated CSV and table was byte-identical to the committed one):
  - the Phase 5 tests;
  - an M1 smoke run on non-test seeds;
  - regeneration of all tables and figures;
  - a re-simulation of 24 sampled final-test episodes, one per (mechanism, method), compared KPI by KPI with M1.
    The spot check gave **24/24 identical** (`results/phase5/m4/spotcheck.csv`).
- **`reproduce.sh full`** runs every Phase 5 step (~50 h + 1 h).
- **Environment:** pinned in `requirements.txt` (pip freeze, Python 3.12.10).
- **Data:** `scripts/fetch_nuwins.py` downloads the real data with a pinned SHA-256.
- The README section "Reproducing the paper" covers the data availability statement and the Zenodo archive layout.

## 5. Contributions (as the evidence supports them)

1. **Simulator.** An open 3GPP handover simulator covering A3, CHO (Rel-16) and LTM (Rel-18) in one framework. It
   has MRO failure-type labels (too late, too early, wrong cell, ping-pong, avoidable vs late-onset RLF) and a
   Gymnasium interface. It is validated against TR 36.839 at 60/120 km/h (M2 §7).
2. **Method.** A decision-focused failure-type predictor, trained jointly with the parameter-control policy on
   the handover cost. On CHO it lowers cost and avoidable RLFs vs a two-stage pipeline, robustly across 8
   perturbations. On LTM the gain is small and seed-dependent; on A3 there is none.
3. **Benchmark.** A pre-registered, seed-disjoint benchmark with 770 unseen environments and 10 methods, including
   per-scenario tuned BO, MRO rules and two published baselines. It reports the negative results:
   - BO beats every learned method.
   - The shield trades avoidable RLFs for other failures.
   - Ping-pong-dominated low-speed and legacy scenarios favour simple settings.
4. **Real-data check.** A sim-to-real check on public drive-test data. It shows that failure-type predictors
   trained in simulation do not transfer as classifiers, while a ping-pong ranking signal does.

**Not a contribution:** a claim that learned control beats well-tuned static configuration. The data contradict
it.

## 6. Threats to validity

**Internal**

- **Seed fragility on LTM.** H1 and H5 on LTM rest on 2–3 of 5 training seeds. With n = 5 no seed-level test can be
  significant, and environment-level significance (n = 270) detects small effects.
- **Tuning leakage.** It was guarded by design:
  - Final-test seeds are disjoint from every development seed (M0 seed check).
  - BO was tuned on separate seeds.
  - Nothing was tuned in M1–M4.
  - The effect sizes match Phase 4 development numbers (LTM −1.1 vs −1.7 %, CHO −3.9 vs −4.4 %), which is
    consistent with no leakage.
- **The smoke run touched final-test environments.** 26 wiring-check episodes touched one final-test environment
  per mechanism. They were deleted and nothing was chosen from them (ASSUMPTIONS.md).
- **Unresolved outcomes.** Handovers whose outcome is unresolved at episode end (~7.6 per episode, similar across
  methods) are excluded from rates.
- **BO overfitting.** BO tuned on 2 seeds per scenario can overfit. One 3 km/h LTM cell is −285 % vs two-stage.
  This hurts BO, not the learned methods.

**Construct**

- **Cost weights.** The cost is a weighted count of failure types with weights from config/phase3.yaml. Other
  weightings could change rankings.
- **Throughput is not in the cost.** Throughput differs by < 1 Mbps between methods.
- **"Avoidable RLF"** follows our rule-based classification (`hosim/labeling.py`), not a 3GPP-defined quantity.
- **Real-data labels** are heuristic mappings from logged events. They are mostly secondary-leg (SCG) failures, so
  they are not the same construct as simulated primary-cell RLFs.

**External**

- **One simulator.** It is calibrated against TR 36.839 at 60/120 km/h but is too pessimistic at 30 km/h and too
  optimistic at 3 km/h. Absolute failure rates at low speed should not be trusted.
- **Train/test scope.** Learned policies were trained at load 1.0 and ISD 100/150 m. The test covers loads 0.5–1,
  ISD 100–250 m and 3–120 km/h, so part of the test is out of distribution by design.
- **BO's advantage depends on deployment.** BO's lead assumes the operator can tune per scenario. A single learned
  policy needs no per-scenario tuning, which the cost comparison does not credit.
- **Real data scope.** One US drive-test trip (NUWiNS trip2), commercial A3/A5/B1 mobility, 5G handovers only, no
  CHO or LTM. The base-paper and IIT Madras data were not public.
- **Legacy scenario.** It is a config-only approximation of base-paper Table I, with 5 environments per speed;
  none of its per-speed differences can reach significance.

**Conclusion**

- Holm correction is applied per mechanism and metric in the main tables, and over all 17 hypothesis rows.
- Bootstrap CIs are over environments and ignore training-seed variance. The seed-level directions are reported
  separately for that reason.

## 7. Deviations from the Phase 5 spec

All deviations were approved by the user and are recorded in ASSUMPTIONS.md.

- **Reduced design** ("Reduced, BO-only (~40 h)"): LTM uses the full 90 scenarios; CHO and A3 use the 50 core
  scenarios.
- **Legacy scenario:** a config-only approximation ("Approve approximations").
- **M3:** substitute public dataset (NUWiNS) with an approved label mapping. The originally named dataset was not
  public.
- **M3 extraction gap:** the extractor read 1,000 of 1,064 runs of trip2; the last 64 runs are unread (documented).
- **Makefile:** none (no `make` on this PC). `reproduce.sh` provides the quick and full modes.
- **SHAP:** not computed; permutation importance by feature group is used instead (the spec allows either).

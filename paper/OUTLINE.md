# Phase 6 M1: paper outline

- **Target:** IEEE Transactions on Vehicular Technology, IEEEtran journal class, double column.
- **Placeholder length:** 14 pages, including references and the appendix.
- **Story:** the revised claim in `CLAIMS.md` §1, which is pending your approval.
- **Bracketed IDs** like [C1] point to claims in `CLAIMS.md` §2.
- **Fig.** = figure, **Tab.** = table, **Alg.** = algorithm. New items are marked "(new)". Every other figure and
  table is a Phase 5 output, used as is.

## Page budget

| § | Section | Pages | Figures / tables / algorithms |
|---|---|---|---|
| — | Title, abstract (≤ 250 words), index terms | 0.4 | |
| I | Introduction | 1.1 | |
| II | Related work | 1.2 | Tab. comparison with closest works (new) |
| III | System model | 1.5 | Tab. notation (new), Fig. system diagram (new, TikZ) |
| IV | Problem formulation | 0.6 | |
| V | Proposed method | 1.8 | Alg. 1 training (new), Alg. 2 deployment (new) |
| VI | Simulation setup and calibration | 1.2 | Tab. parameters (new, from config), Tab. TR 36.839 calibration (new) |
| VII | Results | 2.6 | Tab. main, Fig. main cost, Fig. hypotheses, Fig. cost breakdown, Fig. gain heat map, Tab. joint-variant ablation (new), Fig. learning curves (new, Phase 4 curves) |
| VIII | Robustness and real data | 1.3 | Fig. sensitivity, Tab. legacy, Fig. real transfer |
| IX | Discussion | 0.8 | Fig. failure cases (could move to the appendix if space is short) |
| X | Conclusion | 0.3 | |
| — | Availability, acknowledgment, AI disclosure | 0.2 | |
| — | References (~50) | 1.4 | |
| A | Appendix: base-paper reproduction, extra tables | 0.6 | Tab. reproduction (new), Tab. complexity, Tab. sensitivity, Tab. real (detail) |
| | **Total** | **≈ 14.8** | above the placeholder; trimming plan below |

**Trimming plan if the paper runs long.** I will ask before cutting any major result.

1. Move Fig. failure cases and Tab. sensitivity to the appendix or supplementary material.
2. Merge Fig. hypotheses into Tab. main.
3. Shorten related work to its comparison table plus one paragraph per group.

## Section plan

### I. Introduction

- Why handover failures matter in dense 5G and 6G networks.
- Legacy A3, CHO (Rel-16) and LTM (Rel-18) in one paragraph.
- **The gap:**
  - Failure predictors are trained for accuracy, not for the parameter decision they inform.
  - The best-known ML handover study (the base paper) reports an accuracy we could not reproduce.
- **Contributions** (4 bullets):
  1. A corrected 3GPP simulator covering A3, CHO and LTM, with MRO labels and avoidability classes, calibrated
     against TR 36.839. [C17]
  2. Regret-weighted joint training (DW) and a predictor-based shield. [C1–C6]
  3. A pre-registered, seed-disjoint benchmark against per-scenario BO and rule baselines, with its negative
     results. [C7–C12, C15]
  4. A real-data check and a reproduction study. [C16, C18]
- Outline of the paper.

### II. Related work

The groups are (a)–(e) from the brief. The section ends with a comparison table (columns: mechanism, prediction
target, joint training, safety, real-data check) against [sun2025proactive], [huang2023efficient],
[manalastas2023hof], [hasan2025rlf], [liao2022mro], [kim2023mro], [maggi2021bo] and [yang2024offline].

### III. System model

- **Deployment:** hexagonal small-cell layout, ISD 100–250 m.
- **Channel:** TR 38.901 UMi (pathloss, LOS probability, per-BS shadowing maps, fast fading).
- **Measurements:** L1 averaging; L3 filter per TS 38.331.
- **RLF model:** Qout/Qin, N310, T310 (TS 38.331, TS 38.133).
- **Procedures:** A3; CHO preparation and execution; LTM candidate configuration and L1-report-triggered cell
  switch (TS 38.300).
- **Failure types:** TOO_LATE, TOO_EARLY, WRONG_CELL, PING_PONG, per the TS 38.300 MRO definitions.
- **RLF avoidability classes:** avoidable, late-onset, marginal, unavoidable.
- Notation table.
- System diagram: measurements → predictor → controller → shield → LTM/CHO parameters → network, with the
  joint-training gradient path (regret weights) marked.

### IV. Problem formulation

- The per-UE decision problem: choose the (offset, TTT) action at event-triggered decision points.
- The outcome cost matrix (config/phase3.yaml `reward.outcome_cost`).
- **Objective:** expected cost per UE-minute.
- **Safety constraint:** a bound on the predicted risk of later or earlier actions, enforced by the shield.

### V. Proposed method

- **Failure-type predictor:**
  - History features: 181 inputs over a 2 s window.
  - MLP [256, 256], distilled from XGBoost, with bias-temperature calibration.
- **Controller:**
  - State: 22 inputs, including predictor probabilities.
  - Actions: 15 (offset, TTT) changes.
  - Reward: delayed credit when the outcome label resolves, with an elapsed-time discount.
  - Dueling double DQN.
- **Joint training (DW):** predictor cross-entropy weighted by the controller's Q-value regret. E2E and ALT are
  given briefly as alternatives.
- **Shield:** late/early risk thresholds set on validation data.
- Alg. 1 (training) and Alg. 2 (deployment).
- **Complexity:** parameters, FLOPs, latency, against the LTM decision period. [C19]

### VI. Simulation setup and calibration

- Parameter table, generated from config/*.yaml by a script (so it holds no hand-typed numbers).
- TR 36.839 calibration table. [C17]
- **Evaluation protocol:**
  - methods frozen before the test (manifest SHA-256);
  - held-out final-test seeds;
  - 770 environments;
  - the BO re-tuning protocol;
  - statistics: environment as the unit, Wilcoxon + Holm, bootstrap CIs, and the seed-level direction.

### VII. Results

1. Main comparison: Tab. main and Fig. main cost. [C1, C3, C5, C7, C8]
2. Avoidable failures: H2 and H3a in Fig. hypotheses. [C2, C4, C6]
3. Per speed and density: Fig. gain heat map, including the 3 km/h finding. [C12]
4. Cost breakdown: Fig. cost breakdown; too-late events dominate. [C11]
5. Joint vs two-stage ablation (DW / E2E / ALT, development data): new table. [C14]
6. Shield. [C6]
7. Learning curves: new figure from the Phase 3/4 `curve.csv` files.

### VIII. Robustness and real-data validation

- Sensitivity to simulator assumptions. [C10]
- Generalization of joint training (development data). [C13]
- The legacy scenario vs the corrected base-paper DQN. [C15]
- Real-data transfer and trace replay, with their limits. [C18]

### IX. Discussion

- **Where the method helps:** CHO, where decisions about preparation and execution are hard.
- **Where it does not:** LTM ping-pong dominance, A3, and 3 km/h.
- **Why BO wins:** it has per-scenario knowledge and is tuned offline; the learned method is a single policy.
- **Deployment:**
  - Near-RT RIC (10 ms–1 s loop) for CHO parameters.
  - gNB-DU for LTM.
  - Latency of 2.3 ms vs a decision period of 100 ms or more.
- **Threats to validity:** from PHASE5_REPORT §6.

### X. Conclusion and future work

Future work: multi-cell / MARL, choosing among A3, CHO and LTM, ns-3 / 5G-LENA validation [patriciello2019lena],
and NTN.

### Appendix

- Base-paper reproduction: setup, the two splits, design differences stated neutrally. [C16]
- Complexity table.
- Sensitivity table.
- Real-data detail table.

## New figures and tables to build (milestones 2–3)

| Item | Script | Data |
|---|---|---|
| System diagram | TikZ in `paper/sections/fig_system.tex` | — |
| Notation table | hand-written symbols (no result numbers) | — |
| Parameter table | `paper/tables/make_param_table.py` (reads `config/*.yaml`) | config |
| Calibration table | `make_numbers.py` macros | VALIDATION_REPORT.md |
| Joint-variant ablation table | `paper/tables/make_tables.py` (new function) | `results/phase4/m4/main_comparisons.csv`, `generalization.csv`, `transfer.csv` |
| Learning curves | `paper/figures/fig_learning_curves.py` | `results/phase3/`, `results/phase4/` `curve.csv` |
| Reproduction table | `make_tables.py` (new function) | `results/phase2/reference_sun2025/summary.csv` |
| Related-work comparison table | hand-written (no result numbers) | — |

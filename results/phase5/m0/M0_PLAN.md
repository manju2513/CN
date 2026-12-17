# Phase 5 M0: freeze and plan

Simulator: sim_v2 corrected (`handover.command_delivery = bler_curve`). Nothing in this milestone runs an evaluation episode on the final test set.

## 1. Where Phases 3 and 4 ended (development environments)

Cost per UE-minute, lower is better. These are the 40 Phase 3/4 evaluation environments per mechanism: 8 scenarios (3/30/60/120 km/h × ISD 100/150 m) × 5 evaluation seeds, full load, sim_v2 mobility mix. Learned methods are averaged over training seeds 0–4. "DW − X" > 0 means DW is worse than X.

| Method | LTM | CHO | A3 | DW − X (LTM / CHO / A3) |
|---|---|---|---|---|
| Fixed 3GPP default | 27.44 | 20.33 | 25.73 | −4.58 / −6.20 / −2.44 |
| MRO rule | 28.02 | 21.32 | 25.00 | −5.16 / −7.18 / −1.71 |
| Predictor + hand rule | 28.95 | 21.55 | 24.62 | −6.08 / −7.42 / −1.33 |
| Huang et al. (CHO) | — | 20.34 | — | — / −6.21 / — |
| Corrected base-paper DQN (A3) | — | — | 25.67 | — / — / −2.38 |
| **Oracle static** (grid, per scenario) | 22.43 | 15.06 | 22.80 | **+0.44** / −0.92 / **+0.49** |
| **Bayesian optimisation** (per scenario) | **22.38** | **12.71** | **22.78** | **+0.49 / +1.42 / +0.51** |
| No-predictor DQN | 23.02 | 14.51 | 24.09 | −0.15 / −0.38 / −0.80 |
| Two-stage (frozen M1 MLP) | 23.13 | 14.70 | 23.35 | −0.26 / −0.56 / −0.06 |
| **DW** (best joint) | 22.87 | 14.13 | 23.29 | 0 |
| DW + shield (both rules, Phase 4) | 22.91 | 14.13 | 23.74 | −0.05 / 0.00 / −0.45 |

What the development data already says about the Phase 5 claim:

- **DW vs two-stage.** DW is better on LTM and CHO when the evaluation environments are the unit, but not when the training seed is the unit (all seed-level p ≥ 0.31). On LTM, a second two-stage run closes most of the gap.
- **DW vs strong non-learning baselines.** Per-scenario BO beats DW on all three mechanisms (+0.49 / +1.42 / +0.51). Oracle static beats DW on LTM and A3. Every learned controller also loses to them. These baselines are tuned per scenario on tuning seeds of that exact scenario, so they are not deployable as one setting, but they are the strongest non-learning comparison the spec asks for.
- **Avoidable failures.** On LTM, DW has *more* avoidable RLFs than two-stage (+0.07 per UE-minute, env p 0.003). On CHO it has fewer (−0.09), and so does the shield (−0.05 for DW).

So the claim as worded ("lowers cost, especially avoidable failures, for LTM (and CHO) compared with two-stage and strong non-learning baselines") is **not supported on the development data** in three places: against BO/oracle, for avoidable failures on LTM, and at the training-seed level. Phase 5 tests it as frozen anyway, on new environments, and will report whatever it finds. To keep the test honest, I propose to fix the hypotheses now, before any final-test episode runs (section 5).

## 2. Frozen method list (`results/phase5/manifest.json`)

| Method | What | Mechanisms | Files |
|---|---|---|---|
| `dw` | Best joint variant (Phase 4 DW, Q-value regret) | all | `results/phase4/joint/dw/<mech>/seed0..4/{final,predictor}.pt` |
| `dw_shield` | DW + shield, **late rule only**, false-block rate 0.10; thresholds fixed now from each agent's predictor (LTM ≈ 0.61, CHO ≈ 0.55, A3 ≈ 0.63) | all | same as DW |
| `two_stage` | Two-stage reference: same pipeline, frozen M1 MLP predictor | all | `results/phase4/two_stage/ref/<mech>/seed0..4/final.pt` + `results/phase4/m1/predictor/mlp_distill_s0.pt` |
| `dqn_nopred` | No-predictor DQN (Phase 3) | all | `results/phase3/m3/<mech>/dqn_nopred/seed0..4/final.pt` |
| `base_paper_fix` | Corrected base-paper DQN | A3 | `results/phase3/m3/a3/base_paper_fix/seed0..4/final.pt` |
| `default` | Fixed 3GPP parameters | all | — |
| `oracle_static` | Best fixed setting per scenario (grid, tuning seeds) | all | procedure as Phase 3; Phase 3 choices kept for reference |
| `bayes_opt` | GP-EI per scenario (tuning seeds) | all | as above |
| `mro` | Counter-based MRO rule (one global setting) | all | `results/phase3/m2/<mech>/mro_chosen.json` |
| `predictor_rule` | Predictor + hand rule (one global setting) | all | `results/phase3/m2/<mech>/prule_chosen.json` |
| `huang` | Huang et al. 2023 style | CHO | `results/phase3/m2/cho/huang_chosen.json` |

The manifest records, for every checkpoint and settings file, its SHA-256, the git commit that last changed it, the agent config and the normaliser hash. It also records the configs' hashes, the scenario list and the final-test seed list. The commit holding it is tagged `phase5-freeze`.

Not in the list (Phase 4 results, say if you want any back): E2E and ALT (both worse than DW), the both-rules shield (its early rule hurt A3 by +0.25 to +0.45), the Phase 3 XGBoost two-stage `dqn_pred` (the MLP two-stage is the like-for-like reference for DW), and the bandits (worst learned methods).

**Per-scenario baselines on new scenarios.** Oracle static and BO were tuned per (speed, ISD) at full load with the training mobility mix. None of the Phase 5 scenarios matches those conditions, so a per-scenario baseline has to be re-tuned for each evaluated scenario. This uses the same Phase 3 procedure and search space, on Phase 5 **tuning** seeds (800000+), never on final-test seeds. That is running a frozen procedure, not changing a method. Its results go into a second file, `manifest_tuning.json`, before any final-test episode runs.

## 3. Final test set

- **Seed rule:** `900000 + 1000 × scenario index + e`, e = 0..4, for all 90 scenarios of the full factorial: 450 environments, seeds 900000..989004. The scenario index comes from the factorial order, so a reduced design never changes a scenario's seeds.
- **Trajectories:** generated now with the simulator's own deployment and mobility code. A test checks that they equal what a real episode produces. Fingerprints (SHA-256 over every 10 ms step) are in `results/phase5/final_test/fingerprints.csv`.
- **Overlap check (`seed_check.md`): PASS.**
  - Zero final-test seeds are shared with any seed observed in Phase 1–4 result files: episode indexes, episode CSVs, job caches; 1000..407007.
  - Zero are inside the Phase 3/4 seed formulas: tuning, agent training, evaluation, normaliser, validation.
  - Every development seed is below 500000.
  - All 450 trajectories are distinct, and none equals any of the 56 regenerated Phase 3/4 evaluation and tuning trajectories.
- **Other Phase 5 blocks, disjoint from each other and from development:** tuning 800000+, timing 700000+ (this milestone's runtime measurement), legacy 990000+ (M2).

## 4. Evaluation matrix and runtime

Factors: speed {3, 30, 60, 120 km/h, mixed}, ISD {100, 150, 200 m}, load {0.5, 0.75, 1.0}, mobility {random waypoint, Manhattan}. That is 90 scenarios per mechanism. Mixed speed is the sim_v2 per-UE mix, 25 % at each speed. With "random waypoint" or "Manhattan", every UE uses that model.

**These are all new conditions for the learned controllers.** They were trained at full load, ISD 100/150 m, one speed per scenario, and a 34/33/33 mix of straight-line, random-waypoint and Manhattan UEs. So M1 is also a generalisation test for them. The per-scenario baselines are re-tuned for each scenario, which favours them.

### Measured runtime (`runtime_estimate.md`, `timing.csv`)

I ran 40 episodes on timing seeds: every method type, on two new-condition scenarios (120 km/h / ISD 200 m / Manhattan, and mixed speed / ISD 150 m / load 0.5 / random waypoint), all three mechanisms, 11 workers. They took 4.3 min.

- **Cost per episode:** effectively 4.0–6.9 s of machine time. MRO is the slowest (8–9 s on LTM and CHO).
- **Inference:** DW takes 2.3–3.1 ms per decision; the late-only shield adds 0.6–1.8 ms.

| Design | LTM | CHO | A3 | Final-test episodes | Eval h | Tuning h (grid + BO per scenario) | Total h |
|---|---|---|---|---|---|---|---|
| full | 90 scen × 5 | 90 × 5 | 90 × 5 | 36 450 | 53 | 55 | **108** |
| reduced | 90 × 3 | 50 × 5 | 50 × 5 | 20 750 | 30 | 39 | **69** |
| minimal | 50 × 5 | 30 × 5 | 30 × 5 | 14 650 | 22 | 22 | **44** |

The "core" subset (50 scenarios) is every speed × ISD × mobility at full load (30), plus loads 0.5 and 0.75 at ISD 150 m for every speed and both mobility models (20). "Minimal" uses only the 30 full-load scenarios for CHO and A3.

**Re-tuning per-scenario baselines costs more than the evaluation itself.** The oracle grid needs 54–63 settings × 2 tuning episodes per scenario; BO needs 20 × 2. In Phase 3, BO was at least as good as the grid oracle on every mechanism (LTM 22.38 vs 22.43, CHO 12.71 vs 15.06, A3 22.78 vs 22.80). So the grid oracle adds about 70 % of the tuning cost and no stronger baseline. Dropping it (BO stays as the per-scenario tuned static baseline):

| Design, BO-only re-tuning | Eval h | Tuning h | Total h |
|---|---|---|---|
| full | 51 | 14 | **66** |
| **reduced (recommended)** | 29 | 10 | **~40** |
| minimal | 21 | 6 | **~27** |

**Recommendation:** the reduced design with BO-only re-tuning, about 40 hours (two nights plus a day; the laptop must stay plugged in and awake). LTM, the main claim, gets the full factorial with 270 environments. CHO and A3 get the 50-scenario core with 250 environments each. That is enough for environment-level tests, and the training-seed count (5) is the limit either way.

**The trade-off:** CHO and A3 lose the interaction of load with ISD 100/200 m and with every speed. Load is still tested at ISD 150 m for every speed and both mobility models. M2 adds its sensitivity runs on top, about 3 h.

## 5. Proposed pre-registered hypotheses (fixed before M1)

| ID | Comparison | Metric | Mechanisms |
|---|---|---|---|
| H1 | DW vs two-stage | total cost | LTM, CHO (A3 reported) |
| H2 | DW vs two-stage | AVOIDABLE RLFs | LTM, CHO |
| H3 | DW + shield vs DW | AVOIDABLE RLFs and total cost | LTM, CHO |
| H4 | Best of DW / DW + shield vs the best non-learning baseline (BO or oracle static, whichever is lower per mechanism) | total cost | LTM, CHO, A3 |
| H5 | DW vs no-predictor DQN | total cost | all |

- **How each is tested:** paired on identical environments, Wilcoxon over environments with Holm correction across H1–H5 × mechanisms. Each also gets a bootstrap 95 % CI of the relative change and a seed-level test.
- **What counts as support:** a hypothesis is supported only if the Holm-corrected environment-level test is significant *and* the seed-level direction is consistent. Everything else is reported as not significant.
- **Expectation from the development data:** H1 is borderline, H2 likely fails on LTM, and H4 likely fails.

## 6. Notes for later milestones

- **M2 legacy scenario:** there is no "Table I" config in the repo. Phase 1's "legacy" means legacy A3 handover, not the base paper's scenario. The base paper's PDF and code are in `C:\cnnp\external\HO`. At M2 I would build a config overlay from its Table I and show it to you before running. Our agents would run on it zero-shot, since they were trained on the sim_v2 small-cell layout.
- **M2 sensitivities:** the per-scenario baselines keep their nominal tuning, which is the robustness question being asked. Re-tuning BO under each perturbation would hide exactly the sensitivity being tested.
- **M3 real data:** not started. M0 does not search for the dataset.

## 7. Decisions (2026-12-17, after review)

- **Design:** reduced, with BO-only per-scenario re-tuning (user). LTM: all 90 scenarios × 3 final-test seeds. CHO and A3: the 50 core scenarios × 5 seeds. About 40 h.
- **Grid oracle static:** dropped from the frozen list (user, with BO-only re-tuning). BO is the per-scenario tuned static baseline.
- **Shield variant:** late rule only, false-block rate 0.10, as proposed. The user picked the recommended option and named no change.
- **Hypotheses:** fixed in `config/phase5.yaml` `stats.hypotheses` and copied into the manifest. H4 is now split into H4a (DW vs BO) and H4b (DW + shield vs BO), so neither DW variant is picked on the test set. H3 is split into avoidable RLFs (H3a) and cost (H3b).
- **Re-freeze:** the manifest was rebuilt and the `phase5-freeze` tag moved to the commit holding it. The final-test seeds and trajectory fingerprints are unchanged.

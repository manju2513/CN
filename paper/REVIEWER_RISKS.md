# Reviewer risks: likely questions and prepared answers

Each entry lists a question a reviewer is likely to ask, how strong our current answer is, where the paper
answers it, and what we could add if it is raised. Numbers match `paper/numbers.tex`.

## 1. "Per-scenario BO beats your method everywhere. Why publish?"
- **Strength of answer:** medium.
- **Answer:** BO evaluates 20 settings on episodes of the very scenario it is tested on. Each learned controller
  is one policy trained on 8 other scenarios, so the comparison favors BO by design, and the paper says so.
  The paper's claim is about *how to train the predictor* (DW against two-stage, same budget), not that learned
  control beats tuning. A learned controller is the option when the scenario is unknown or changes too fast to
  re-tune.
- **Where:** Section IX-B; the abstract and contributions state the gap (2.9–11.1 %).
- **If pressed:** add a "BO from mixed scenarios" baseline: one static setting tuned on the training scenarios.
  This is a fairer non-learned comparison and needs about 1 day of compute.

## 2. "The LTM gain is not significant over training seeds."
- **Strength of answer:** strong (we already concede it).
- **Answer:** Correct, and the same holds for CHO (seed-level p = 0.28, 4 of 5 seeds lower). The paper says
  so. The LTM result is reported as seed-dependent (2 of 5 seeds). Hypothesis support rests on
  environment-level tests plus the seed-mean direction, and the seed direction is reported next to every claim.
- **Where:** Sections VII-B and IX-D.
- **If pressed:** train 5 more seeds for LTM and CHO (about 2 days).

## 3. "The simulator is your own. Why trust it?"
- **Strength of answer:** medium.
- **Answer:** It follows TR 38.901 (UMi, spatially consistent LOS, per-base-station shadowing) and TS 38.133 RLF
  timers. It matches the TR 36.839 calibration at high speed. It is more pessimistic at medium speed and more
  optimistic at walking speed, which the paper states. The ranking is unchanged in 17 of 18 sensitivity cells.
- **Where:** Sections III and VI-B; Table IV; Section VIII-A.
- **If pressed:** port the best and reference policies to 5G-LENA for a subset of scenarios (weeks of work;
  listed as future work).

## 4. "The costs (2/5/4/4) are arbitrary."
- **Strength of answer:** weak to medium.
- **Answer:** They reflect the relative harm of the failure types: a too-late failure means an RLF and
  re-establishment. Other weights could change the ranking, as stated under construct validity. The per-type
  breakdown (Fig. 4) lets readers apply their own weights.
- **If pressed:** re-score the existing episodes under 2–3 alternative weightings. This needs no new
  simulation, only re-analysis of the per-episode files.

## 5. "Why not differentiable decision-focused learning (SPO+, E2E)?"
- **Strength of answer:** strong.
- **Answer:** The downstream decision is a learned Q-function, not a known convex problem. E2E back-propagation
  through the TD loss is evaluated as an alternative (Table VI) and is weaker than DW on LTM and CHO.
- **Where:** Sections II-D, V-C and VII-E.

## 6. "The base paper reported 94.83 %; you got 64.1 %. Is the comparison fair to them?"
- **Strength of answer:** depends on the authors' reply.
- **Answer:** We describe it neutrally. We re-implemented their published recipe on their released data, which
  they say is partial. Our numbers do not establish what the full data would give. The design differences are
  listed as reasons for the re-implementation, not as judgments.
- **Where:** Appendix A.
- **Action before submission:** contact the authors (AUTHOR_TODO.md) and report their answer.

## 7. "Real-data results are negative. Does the method work in practice?"
- **Strength of answer:** weak (an honest limitation).
- **Answer:** No closed-loop real-network test was possible. The NUWiNS data contain only legacy handovers with
  heuristic labels. As classifiers the predictors do not transfer, but they rank ping-pongs (AUROC 0.74). The
  paper concludes that decision-focused training should be redone per deployment.
- **Where:** Section VIII-C; threats to validity.
- **If pressed:** a CHO/LTM dataset with failure labels would be needed; none is public to our knowledge.

## 8. "Is the shield useful if it does not lower cost?"
- **Strength of answer:** medium.
- **Answer:** It intervenes in 3.1/5.8/2.6 % of decisions and removes avoidable RLFs (LTM, CHO). Its cost
  effect is not significant. Operators who weight RLFs above the cost model would still value it.
- **Where:** Section VII-F.

## 9. "Test-set leakage: were hyperparameters tuned on the test scenarios?"
- **Strength of answer:** strong.
- **Answer:** Test seeds start at 900000 and development seeds are below 500000. Methods were frozen with file
  hashes before the final run. BO was tuned on separate seeds. The development and final-test effect sizes agree
  (LTM 1.1 % against 1.7 %, CHO 3.8 % against 4.4 %).
- **Where:** Sections VI-D and IX-D.

## 10. "Is it real-time capable, especially for LTM in the DU?"
- **Strength of answer:** medium.
- **Answer:** The two networks take well under 1 ms per decision on one laptop CPU thread, and the model is
  528 kB. The DU deployment is plausible but untested, as the paper states.
- **Where:** Sections V-E and IX-C; Table XII.

# Phase 4 report: joint vs two-stage training of the failure predictor and the RL controller

**Question.** In Phase 3 the controller used a frozen failure predictor (two-stage training). Does it help to train the predictor *together with* the controller, so that the predictor learns what matters for handover decisions? And does a safety shield built on the predictor make the controller safer?

**Setup.** Simulator sim_v2 corrected, 8 scenarios per mechanism (A3, LTM, CHO). Every method starts from the same two-stage checkpoint after 15 training rounds and gets the same 5 further rounds, the same 5 training seeds and the same 40 evaluation environments (scenario × evaluation seed). The reference is the two-stage controller, which keeps its predictor frozen. The joint methods are:

- **DW:** predictor loss weighted by how much each decision mattered to the controller, measured by Q-value regret.
- **E2E:** controller loss back-propagated into the predictor, plus a cross-entropy term weighted by λ = 0.1.
- **ALT:** alternating predictor and controller phases.

The shield blocks later handover actions when P(too late) + P(wrong cell) is high, and earlier ones when P(ping-pong) + P(too early) is high. Its thresholds are set so that 10 % of safe validation decisions would be blocked.

Significance is tested two ways:

- **Over evaluation environments:** bootstrap and Wilcoxon.
- **Over training seeds:** a t-test with n = 5.

Results are in `results/phase4/m4/` (`M4.md`, `summary.md`, CSV tables, `plots/`).

## Does joint training beat two-stage training?

**Not reliably.** Cost per UE-minute, lower is better:

| | A3 | LTM | CHO |
|---|---|---|---|
| Two-stage (reference) | 23.35 | 23.13 | 14.70 |
| DW (best joint method) | 23.29 (−0.06) | 22.87 (−0.26, ≈1 %) | 14.13 (−0.56, ≈4 %) |
| E2E | 23.45 (+0.10) | 23.02 (−0.10) | 14.44 (−0.26) |
| ALT | 23.57 (+0.22, worse) | 22.90 (−0.23) | 14.63 (−0.07) |

- **Where:** DW is better on LTM and CHO when the evaluation environments are the unit. The 95 % bootstrap intervals exclude zero.
- **Significance:** none of the joint methods is significant when the training seed is the unit (all p ≥ 0.31). The CHO gain comes mostly from one poor reference seed.
- **Noise floor:** a second two-stage run, differing only in how its predictor was trained, also scores 0.31 better than the reference on LTM. So the LTM gain is within run-to-run variation.
- **A3:** no joint method helps on A3.

**Where the gain comes from:**

- **LTM:** DW makes fewer ping-pongs and handovers, at the price of slightly more avoidable radio-link failures.
- **CHO and A3:** DW removes some avoidable failures (−0.09 and −0.12 per UE-minute).
- **The predictor itself barely changes:** class probabilities shift by at most 0.011, and per-class recall by at most 0.02. The change that matters is the controller trained alongside it.
- **Regret weighting:** DW only works with the controller's own Q-value regret. Weighting the predictor by the cost matrix does not help at any TOO_LATE cost (3, 5 or 10).
- **E2E settings:** no setting beats the noise floor above. This covers λ 0.1–3, the predictor learning rate, class-weighted CE, and unfreezing only the head (which removes the gain entirely). Distilling the predictor from XGBoost made no difference.

**Generalisation is worse with joint training:**

| Test | DW minus two-stage |
|---|---|
| Unseen speed (trained at 3–60 km/h, tested at 120 km/h) | +7.4 |
| Unseen density (cell spacing 150 → 100 m) | +1.2 |
| Transfer A3 → LTM, zero-shot | +3.5 |
| Transfer A3 → LTM, after 5 rounds of fine-tuning | +0.5 |

All four are significant over environments, but not over the 3 training seeds. Tuning the predictor to the controller's training situations makes it less robust outside them.

**Compute:** joint training adds no measurable training time (within ±1 % per round, dominated by simulation) and no inference time (about 2.5 ms per decision).

## What does the shield add?

- **CHO:** the shield reduces avoidable radio-link failures with no cost penalty. For DW the reduction is −0.05 per UE-minute, and all 5 seeds improve (p 0.0009). This is the most consistent result in Phase 4.
- **LTM:** cost is unchanged or slightly better (−0.11 for the reference).
- **A3:** it costs +0.25 to +0.45. The "too early" rule fires on about a quarter of A3 decisions and pushes handovers late.
- **Looser thresholds make every mechanism worse:** with 30 % false blocks, A3 cost rises by about 2 per UE-minute.
- **The late-only shield** changes about 3 % of decisions and is cost-neutral everywhere.
- **Training with the shield on** gave the same final policy as training without it.
- **Recommendation:** use the late rule only, at ≤ 10 % false blocks.

## Limitations

- **Sample size:** 5 training seeds (3 for the ablation, cost, transfer and generalisation studies) are too few to separate effects of 1–4 % from seed variation. Seed-level tests have low power.
- **Training budget:** joint training ran only 5 rounds, starting from a two-stage checkpoint. Longer joint training, or joint training from scratch, was not tested.
- **λ choice:** λ was chosen on LTM validation and reused for CHO and A3. On LTM test, λ 0.3 happened to be better, and was not re-picked.
- **Avoidability:** these scenarios contain almost only avoidable failures (≈97 %). The avoidable/unavoidable split therefore says little here.
- **Decision diagnostics:** only the DW agent's own outcome is observed. When the two agents disagree (87 % of decisions, mostly because of separately trained networks), we cannot say whose choice was better.
- **Scope:** simulator results only (sim_v2: 30 small cells, one channel model). No real-network data.

**Bottom line:** two-stage training is as good as joint training in this setting, and it generalises and transfers better. If joint training is used, DW is the variant to use. The shield's late rule is a cheap way to remove some avoidable failures on CHO; its early rule should be dropped.

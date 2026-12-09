"""Phase 3 baselines, all run through controller.evaluate (same scenarios, seeds and metrics).

static          fixed parameters: configured defaults, oracle static (grid search per scenario on tuning seeds),
                Bayesian optimisation of static parameters per scenario
mro             counter-based rule MRO per cell (late vs early counts -> offset / TTT step)
predictor_rule  the Phase 2 predictor's cost-optimal class -> fixed parameter change (corrected base-paper idea)
base_paper      Sun et al. DQN on A3 (absolute HOM / TTT actions, their state), bugs 1-8 fixed
"""

import controller  # noqa: F401  (binds hosim to sim_v2)

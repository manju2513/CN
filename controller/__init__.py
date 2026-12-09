"""Phase 3: RL controller that tunes handover parameters using the frozen Phase 2 failure-type predictor.

Modules
  simpath    puts the final simulator (sim_v2/hosim) first on sys.path; import this package before `hosim`
  config     config/phase3.yaml loader
  predictors frozen predictors: the shipped XGBoost (numpy) and the Phase 2 GRU as a torch nn.Module
  state      state builder (predictor probabilities + measurement summary + context) and its normaliser
  actions    discrete (index <-> parameter change, clipped) and continuous (absolute values) action spaces
  credit     delayed credit assignment: a transition gets its reward when its outcomes are final
  replay     replay buffer (stores action INDICES; raw predictor inputs kept for Phase 4)
"""

from controller import simpath  # noqa: F401  (must run before any `hosim` import)

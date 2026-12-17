"""Phase 5: final evaluation of frozen methods (no new methods, no tuning on the final test set).

Modules
  config   config/phase5.yaml loader
  matrix   the evaluation matrix: scenarios (speed x ISD x load x mobility), their simulator overrides, designs
  seeds    final-test / tuning / timing seed blocks, the development seed inventory and the overlap check
  traj     UE trajectories of an environment from the simulator's own mobility model (fingerprints)
"""

from controller import simpath  # noqa: F401  (binds `hosim` to sim_v2 before anything imports it)

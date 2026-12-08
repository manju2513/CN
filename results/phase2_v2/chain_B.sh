#!/bin/bash
# Queue B: M4 parts that need only M2's outputs (features, tuned hyper-parameters) or the Task B data
set -e
source results/phase2_v2/chain_common.sh
step m4_ablations scripts/phase2_ablations.py $C
step m4_generalization scripts/phase2_generalization.py $C
step m4_taskb scripts/phase2_taskb.py $C
echo "$(date '+%m-%d %H:%M:%S') queue B finished" | tee -a $L/steps.txt

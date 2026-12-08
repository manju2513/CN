#!/bin/bash
# Queue A: M3, then GRU window / generalisation runs (need v2's GRU lr from M3), then the final M4 steps
set -e
source results/phase2_v2/chain_common.sh
step m3_seq scripts/phase2_sequence.py $C --archs gru lstm tcn transformer
step m3_xgb scripts/phase2_imbalance_xgb.py $C
step m3_focal scripts/phase2_sequence.py $C --archs gru --loss focal --tag focal
step m3_report scripts/phase2_m3_report.py $C
LR=$($P -c "import json; print(json.load(open('results/phase2_v2/cache/seq_runs/wce_gru_lr.json'))['lr'])")
echo "GRU lr from v2 M3: $LR" | tee -a $L/steps.txt
for w in 0.2 0.5 1.0; do step m4_gru_w$w scripts/phase2_sequence.py $C --archs gru --window $w --lr $LR --tag w$w; done
for g in unseen_speed density mechanism; do step m4_gru_gen_$g scripts/phase2_sequence.py $C --archs gru --gen $g --lr $LR --tag gen$g; done
echo "$(date '+%m-%d %H:%M:%S') queue A waiting for queue B" | tee -a $L/steps.txt
wait_for m4_ablations; wait_for m4_generalization; wait_for m4_taskb
step m4_export scripts/phase2_export_predictor.py $C --out results/phase2_v2/predictor
step m4_report scripts/phase2_m4_report.py $C
echo "ALL DONE" | tee -a $L/steps.txt

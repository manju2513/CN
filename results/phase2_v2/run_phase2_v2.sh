#!/bin/bash
# Phase 2 v2: same scripts and order as v1, pointed at config/phase2_v2.yaml (run from hosim/).
# Each step's scripts skip runs that already exist, so the chain can be restarted.
set -e
P=".venv/Scripts/python.exe -u -W ignore"
C="--config config/phase2_v2.yaml"
L=results/phase2_v2/logs
step() { name=$1; shift; if grep -q "done  $name\$" $L/steps.txt 2>/dev/null; then echo "skip $name (done)"; return; fi; echo "$(date '+%m-%d %H:%M:%S') start $name: $*" | tee -a $L/steps.txt; $P "$@" > $L/$name.log 2>&1; echo "$(date '+%m-%d %H:%M:%S') done  $name" | tee -a $L/steps.txt; }
# M1
step m1_inspect scripts/phase2_inspect.py $C
# M2
step m2_baselines scripts/phase2_baselines.py $C
step m2_diagnostics scripts/phase2_m2_diagnostics.py $C
# M3
step m3_seq scripts/phase2_sequence.py $C --archs gru lstm tcn transformer
step m3_xgb scripts/phase2_imbalance_xgb.py $C
step m3_focal scripts/phase2_sequence.py $C --archs gru --loss focal --tag focal
step m3_report scripts/phase2_m3_report.py $C
# M4 (GRU learning rate = the one v2's M3 chose for GRU, as in v1)
step m4_ablations scripts/phase2_ablations.py $C
LR=$($P -c "import json; print(json.load(open('results/phase2_v2/cache/seq_runs/wce_gru_lr.json'))['lr'])")
echo "GRU lr from v2 M3: $LR" | tee -a $L/steps.txt
for w in 0.2 0.5 1.0; do step m4_gru_w$w scripts/phase2_sequence.py $C --archs gru --window $w --lr $LR --tag w$w; done
for g in unseen_speed density mechanism; do step m4_gru_gen_$g scripts/phase2_sequence.py $C --archs gru --gen $g --lr $LR --tag gen$g; done
step m4_generalization scripts/phase2_generalization.py $C
step m4_taskb scripts/phase2_taskb.py $C
step m4_export scripts/phase2_export_predictor.py $C --out results/phase2_v2/predictor
step m4_report scripts/phase2_m4_report.py $C
echo "ALL DONE" | tee -a $L/steps.txt

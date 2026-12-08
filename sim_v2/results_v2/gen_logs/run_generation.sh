#!/bin/bash
# v2 dataset regeneration (run from sim_v2/). Same arguments as v1 + bler_curve command delivery.
set -e
export PYTHONPATH=.
G="../.venv/Scripts/python.exe -u -W ignore scripts/generate_dataset.py"
B="--set handover.command_delivery=bler_curve"
L=results_v2/gen_logs
run() { name=$1; shift; echo "$(date +%H:%M:%S) start $name: $G $B $*" | tee -a $L/commands.txt; $G $B "$@" --out results_v2/$name > $L/$name.txt 2>&1; echo "$(date +%H:%M:%S) done $name" | tee -a $L/commands.txt; }
run dataset
run dataset_randomized --randomize
run p2_isd150_default --episodes 30 --base-seed 20000 --episode-offset 0
run p2_isd150_rand --episodes 30 --randomize --base-seed 30000 --episode-offset 0
run p2_isd100_default --episodes 5 --base-seed 40000 --set deployment.inter_site_distance_m=100
run p2_isd100_rand --episodes 5 --randomize --base-seed 41000 --set deployment.inter_site_distance_m=100
run p2_isd200_default --episodes 5 --base-seed 50000 --set deployment.inter_site_distance_m=200
run p2_isd200_rand --episodes 5 --randomize --base-seed 51000 --set deployment.inter_site_distance_m=200
TB="--episodes 30 --workers 6 --set dataset.mechanisms=[ltm] --set deployment.inter_site_distance_m=150 --set logging.periodic.interval_s=0.1 --set logging.periodic.ue_stride=2 --set logging.periodic.start_s=2.0"
run p2_taskb_default $TB --base-seed 60000 --episode-offset 9000
run p2_taskb_rand $TB --randomize --base-seed 61000 --episode-offset 9100
echo ALL DONE | tee -a $L/commands.txt

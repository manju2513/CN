# shared helpers for the two parallel v2 queues (run from hosim/)
P=".venv/Scripts/python.exe -u -W ignore"
C="--config config/phase2_v2.yaml"
L=results/phase2_v2/logs
done_() { grep -q "done  $1\$" $L/steps.txt 2>/dev/null; }
step() { name=$1; shift; if done_ $name; then echo "skip $name (done)"; return; fi; echo "$(date '+%m-%d %H:%M:%S') start $name: $*" | tee -a $L/steps.txt; $P "$@" > $L/$name.log 2>&1; echo "$(date '+%m-%d %H:%M:%S') done  $name" | tee -a $L/steps.txt; }
wait_for() { until done_ $1; do sleep 60; done; }

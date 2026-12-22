#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs models figures
exec 8>logs/submit.lock
flock -n 8 || exit 1
if [[ -s logs/task.ids ]]; then cat logs/task.ids; echo "Already submitted. Check squeue --me."; exit 1; fi
python3 scripts/reuse.py "${PILOT_DIR:-$HOME/Programming/figure6_pilot}"
submit() {
  local job
  job=$(sbatch --parsable --job-name=fig6-task --partition="$1" --array="$2" --time=03:00:00 --output='logs/task-%A_%a.log' slurm/train.sbatch full 12)
  echo "$1 ${job%%;*}" >> logs/task.ids
  echo "${job%%;*}"
}
normal=$(submit mit_normal_gpu 0-23%2)
spare=$(submit mit_preemptable 24-92%6)
nohup bash slurm/fill_normal.sh "$normal" "$spare" >logs/slots.log 2>&1 </dev/null 8>&- &
report=$(sbatch --parsable --dependency="afterok:$normal:$spare" --kill-on-invalid-dep=yes --output='logs/report-%j.log' slurm/evaluate.sbatch full)
echo "report $report" >> logs/task.ids
cat logs/task.ids

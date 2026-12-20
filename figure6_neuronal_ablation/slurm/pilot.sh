#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs models figures
test -s results/rat0314.npz
test "$(wc -l < manifests/pilot.csv)" -eq 197
if [[ -s logs/pilot.ids && ${RESUME:-0} != 1 ]]; then
  echo 'Previously submitted. Check squeue --me and use RESUME=1 only after jobs finish.'; exit 1
fi
arr=$(sbatch --parsable --array=0-13%2 --output='logs/pilot-%A_%a.log' slurm/train.sbatch pilot 7)
echo "Training $arr" | tee -a logs/pilot.ids
report=$(sbatch --parsable --dependency="afterok:${arr%%;*}" --kill-on-invalid-dep=yes --output='logs/report-%j.log' slurm/evaluate.sbatch pilot)
echo "Report $report" | tee -a logs/pilot.ids

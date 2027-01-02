#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$HOME/.conda/envs/ratinabox/bin/python"
[[ -x "$py" && -s "$HOME/Programming/figure6_3coordinates/manifests/full.csv" ]]
cmd="srun $py -u scripts/context_matched.py"
cpu=(--partition=mit_normal --cpus-per-task=2 --mem=12G --time=01:00:00)
probe=$(sbatch --parsable "${cpu[@]}" -J ctx-probe -o ctx-probe-%j.log --wrap="$cmd probe")
echo "Probe $probe"
if [[ ${1:-} == probe-only ]]; then exit 0; fi
train=$(sbatch --parsable --dependency=afterok:"$probe" --partition=mit_normal_gpu --gres=gpu:1 --mem=16G --cpus-per-task=4 --time=06:00:00 --array=0-14%2 -J ctx-fit -o ctx-fit-%A_%a.log --wrap="$cmd train --index \$SLURM_ARRAY_TASK_ID")
echo "Fits $train"
sbatch "${cpu[@]}" --dependency=afterok:"$train" -J ctx-report -o ctx-report-%j.log --wrap="$cmd report"

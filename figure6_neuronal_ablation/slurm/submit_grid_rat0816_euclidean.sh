#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
batch=figure6_neuronal_ablation/slurm/grid_rat0816_euclidean.sbatch
normal=$(sbatch --parsable --array=0-1%2 --job-name=0816-euc-norm \
    --output='grid-0816-euc-normal-%A_%a.log' "$batch")
echo "Normal array ${normal%%;*}"
if (( ${PREEMPT_WORKERS:-6} > 0 )); then
    workers=${PREEMPT_WORKERS:-6}
    spare=$(sbatch --parsable --partition=mit_preemptable --array="0-$((workers-1))%$workers" \
        --job-name=0816-euc-pre --output='grid-0816-euc-pre-%A_%a.log' "$batch")
    echo "Preemptable array ${spare%%;*}"
fi

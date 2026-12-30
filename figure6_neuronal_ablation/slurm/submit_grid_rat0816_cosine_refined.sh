#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
batch=figure6_neuronal_ablation/slurm/grid_rat0816_cosine_refined.sbatch
normal=$(sbatch --parsable --array=0-1%2 --job-name=0816-cos-normal \
    --output='grid-0816-cos-normal-%A_%a.log' "$batch")
echo "Normal array ${normal%%;*}"
workers=${PREEMPT_WORKERS:-6}
if (( workers > 0 )); then
    spare=$(sbatch --parsable --partition=mit_preemptable --array="0-$((workers-1))%$workers" \
        --job-name=0816-cos-pre --output='grid-0816-cos-pre-%A_%a.log' "$batch")
    echo "Preemptable array ${spare%%;*}"
fi

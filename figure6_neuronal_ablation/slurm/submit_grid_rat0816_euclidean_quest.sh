#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
batch=figure6_neuronal_ablation/slurm/grid_rat0816_euclidean_quest.sbatch
normal=$(sbatch --parsable --array=0-7%8 --job-name=0816-euc-normal \
    --output='grid-0816-euc-normal-%A_%a.log' "$batch")
echo "Gengpu array ${normal%%;*}"
buyin=$(sbatch --parsable --account=b1227 --qos=buyin --partition=b1227 \
    --array=0-1%2 --job-name=0816-euc-buyin \
    --output='grid-0816-euc-buyin-%A_%a.log' "$batch")
echo "b1227 array ${buyin%%;*}"

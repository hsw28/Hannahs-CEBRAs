#!/bin/bash
#SBATCH --job-name=ctr-bench
#SBATCH --account=b1227
#SBATCH --partition=b1227
#SBATCH --qos=buyin
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/p32072/%u/cebra_h100/logs/bench-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base="/projects/p32072/$USER/cebra_h100"
export TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/cache" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTORCH_JIT
nvidia-smi --query-gpu=name,driver_version --format=csv
"$base/env/bin/python" -u figure6_neuronal_ablation/scripts/benchmark_centered.py /projects/p32072/data_eyeblink

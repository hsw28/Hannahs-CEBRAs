#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-3%2
#SBATCH --job-name=0816-diagnostic
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"
DATA="${DATA:-$HOME/Programming/data_eyeblink}"
OUT="${DIAGNOSTIC_OUT:-$DATA/grid_rat0816_cosine_diagnostic_3d}"
srun "$PYTHON" -u figure6_neuronal_ablation/scripts/diagnose_rat0816_cosine.py \
    --index "$SLURM_ARRAY_TASK_ID" --data "$DATA" --out "$OUT"

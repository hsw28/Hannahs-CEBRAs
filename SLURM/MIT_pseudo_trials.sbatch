#!/bin/bash
#SBATCH --job-name=pseudo-CSUS5
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=pseudo-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun "$HOME/.conda/envs/ratinabox/bin/python" -u scripts/pseudo_trials.py \
  --out "$HOME/Programming/context_forward_matched_3d/pseudo_trials" --reps 200

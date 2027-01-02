#!/bin/bash
#SBATCH --job-name=boundary-check
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=boundary-check-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"
DATA="${DATA:-$HOME/Programming/data_eyeblink}"
MODELS="${MODELS:-$DATA/figure4_heldout_models_3d}"
OUT="${OUT:-$DATA/concatenation_boundary_3d}"
srun "$PYTHON" -u scripts/concatenation_boundary_sensitivity.py \
  --data "$DATA" --models "$MODELS" --out "$OUT" \
  --rats 0816 0314 --sessions An B1 --dimension 3 --runs 1 --shuffle-repeats 3

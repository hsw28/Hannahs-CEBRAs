#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=offset1-r3
#SBATCH --output=offset1-r3-%j.log
set -euo pipefail
if [[ -f "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation/scripts/offset1_rat3.py" ]]; then
    cd "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation"
else
    cd "$SLURM_SUBMIT_DIR"
fi
test -s results/rat0313.npz
test -f scripts/offset1_rat3.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"
srun "$PYTHON" -u scripts/offset1_rat3.py

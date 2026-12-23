#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --job-name=window-r5
#SBATCH --output=window-r5-%j.log
set -euo pipefail
if [[ -f "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation/scripts/window_rat3.py" ]]; then
    cd "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation"
else
    cd "$SLURM_SUBMIT_DIR"
fi

test -f scripts/window_rat3.py || { echo "Missing scripts/window_rat3.py"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"
srun "$PYTHON" -u scripts/window_rat3.py --rat rat0816 --offset "${1:-5}"

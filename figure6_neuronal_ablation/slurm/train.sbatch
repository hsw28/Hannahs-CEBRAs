#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --job-name=fig6-pilot
#SBATCH --requeue
set -eo pipefail
module purge
module load miniforge
source activate ratinabox
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
srun python -u scripts/train.py --scope "$1" --index "$SLURM_ARRAY_TASK_ID" --pairs "$2"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --job-name=cebra-ablation
set -eo pipefail
module purge
module load miniforge
source activate ratinabox
exec bash "$SLURM_SUBMIT_DIR/ranked_neuronal_ablation/worker.sh" "$@"

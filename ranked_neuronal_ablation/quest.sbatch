#!/bin/bash
#SBATCH --account=p32472
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --job-name=cebra-ablation
set -eo pipefail
module purge
eval "$(conda shell.bash hook)"
conda activate ratinabox
exec bash "$SLURM_SUBMIT_DIR/ranked_neuronal_ablation/worker.sh" "$@"

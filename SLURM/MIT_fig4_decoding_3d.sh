#!/bin/bash
#SBATCH --job-name=fig4-3d-score
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=fig4-3d-score-%j.log
set -eo pipefail
module purge
module load miniforge
source activate ratinabox
set -u
repo="$HOME/Programming/Hannahs-CEBRAs"
data="$HOME/Programming/data_eyeblink"
models="${OUTPUT_DIR:-$data/figure4_heldout_models_3d}"
scores="$repo/outputs/figure4f_heldout_pca_lda_cebra_3d"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$repo"
srun python -u figure4f_heldout_embedding_comparison.py \
    --dimension 3 --data-root "$models" --neural-root "$data" \
    --output-dir "$scores" --shuffles 25 --seed 20261214 --logreg-c 0.1
python -u scripts/figure4_heldout_decoding_contrasts.py --input-dir "$scores"

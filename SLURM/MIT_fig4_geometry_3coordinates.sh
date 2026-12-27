#!/bin/bash
#SBATCH --job-name=fig4-geom-3coord
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=fig4-geometry-3coord-%j.log
set -eo pipefail
module purge
module load miniforge
source activate ratinabox
set -u
repo="$HOME/Programming/Hannahs-CEBRAs"
models="${OUTPUT_DIR:-$HOME/Programming/data_eyeblink/figure4_heldout_models_3d}"
cd "$repo"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u scripts/cross_rat_csus5_geometry_heldout.py \
    --data-root "$models" --dimension 3 \
    --output-dir outputs/figure4d_geometry_3coordinates

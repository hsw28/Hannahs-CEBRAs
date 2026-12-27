#!/bin/bash
#SBATCH --job-name=fig3c-3coord
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=fig3c-3coord-%j.log
set -eo pipefail
module purge
module load miniforge
source activate ratinabox
set -u
cd "$HOME/Programming/Hannahs-CEBRAs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u scripts/figure3c_geometry_3coordinates.py \
    --data-root "${OUTPUT_DIR:-$HOME/Programming/data_eyeblink/figure4_heldout_models_3d}" \
    --output-dir outputs/figure3c_geometry_3coordinates

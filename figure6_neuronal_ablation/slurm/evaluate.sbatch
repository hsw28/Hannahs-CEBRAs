#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --job-name=fig6-summary
set -eo pipefail
module purge
module load miniforge
source activate ratinabox
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p figures
python scripts/evaluate.py "$1"
if [[ "$1" == pilot ]]; then python scripts/pilot_report.py; fi
python scripts/curves.py "$1"

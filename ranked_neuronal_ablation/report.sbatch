#!/bin/bash
#SBATCH --job-name=cebra-ablation-report
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -eo pipefail
site=$1
shift
module purge
case "$site" in
    quest)
        eval "$(conda shell.bash hook)"
        conda activate ratinabox
        ;;
    orcd)
        module load miniforge
        source activate ratinabox
        ;;
    *)
        echo "Unknown cluster $site" >&2
        exit 2
        ;;
esac
set -u
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# The launcher passes --data, --out and --config in this order.
python -u ranked_neuronal_ablation/analyze.py "$@" --activity
python -u ranked_neuronal_ablation/figures.py --out "$4"

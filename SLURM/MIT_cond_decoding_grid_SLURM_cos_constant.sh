#!/bin/bash
# Submit from the repository root with: sbatch SLURM/MIT_cond_decoding_grid_SLURM_cos_constant.sh
# One array task per rat; at most two run concurrently under the standard 2-GPU limit.
# Preemptable jobs may be stopped; completed parameter rows are flushed to CSV and
# skipped on rerun. A running parameter set is repeated if interrupted mid-fit.
#SBATCH --job-name=MIT-cond-cos
#SBATCH --partition=mit_preemptable
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=36:00:00
#SBATCH --requeue
#SBATCH --array=0-4%4
#SBATCH --output=logs/MIT-cond-cos-%A_%a.out

set -euo pipefail
REPO="$HOME/Programming/Hannahs-CEBRAs"
DATA_ROOT="$HOME/Programming/data_eyeblink"
RATS=(0222 0307 0313 314 0816)
RAT="${RATS[$SLURM_ARRAY_TASK_ID]}"
DATA="$DATA_ROOT/rat${RAT}/cebra_variables"

mkdir -p "$REPO/logs"
for f in traceAnB1_An.mat traceAnB1_B1.mat eyeblinkAn.mat eyeblinkB1.mat; do
    if [[ ! -f "$DATA/$f" ]]; then
        echo "Missing required input: $DATA/$f" >&2
        exit 1
    fi
done

module load miniforge
source activate ratinabox
cd "$REPO"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

python -u scripts/MIT_cond_decoding_AvsB_grid_cos_constant.py \
  "$DATA/traceAnB1_An.mat" \
  "$DATA/traceAnB1_B1.mat" \
  "$DATA/eyeblinkAn.mat" \
  "$DATA/eyeblinkB1.mat" \
  5 0 \
  --learning_rate 0.0025,0.005,0.01 \
  --min_temperature 0.000000001,1.0,1.67,2.5,4.0 \
  --max_iterations 40000,70000,100000 \
  --repeats 2 \
  --output "$DATA/conditioning_grid_cos_constant_MIT.csv"

#!/bin/bash
# Three-rat array on Engaging's preemptable GPU partition.
# Completed repeats are checkpointed; a preempted/requeued task resumes them.
# Submit from the repository root with sbatch this file.
#SBATCH --job-name=MIT-nt-pre
#SBATCH --partition=mit_preemptable
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --array=0-2%3
#SBATCH --output=MIT-nt-pre-%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu

set -euo pipefail
REPO_DIR="$HOME/Programming/Hannahs-CEBRAs"
DATA_ROOT="$HOME/Programming/data_eyeblink"
RATS=(0313 0314 0816)
RAT="${RATS[$SLURM_ARRAY_TASK_ID]}"

case "$RAT" in
    0314) RAT_FOLDER=314 ;;
    *) RAT_FOLDER="$RAT" ;;
esac
DATA_DIR="$DATA_ROOT/rat${RAT_FOLDER}/cebra_variables"
# Keep the corrected ordered-label run separate from the earlier shuffled-label
# output so checkpoint/resume cannot mix incompatible analyses.
OUTPUT_DIR="$DATA_DIR/nontask_heldout_MIT_ordered50"

for session in An B1; do
    for f in "trace${session}.mat" "eyeblink${session}.mat"; do
        [[ -f "$DATA_DIR/$f" ]] || { echo "Missing input: $DATA_DIR/$f" >&2; exit 1; }
    done
    if [[ ! -f "$DATA_DIR/pos${session}.mat" && ! -f "$DATA_DIR/Pos${session}.mat" ]]; then
        echo "Missing position input for $session in $DATA_DIR" >&2
        exit 1
    fi
done

module purge
module load miniforge
source activate ratinabox
cd "$REPO_DIR"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job: ${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; rat=$RAT; data=$DATA_DIR; started=$(date)"
srun python -u "$REPO_DIR/scripts/MIT_cond_nontask_heldout.py" \
    --rat "$RAT" --data-dir "$DATA_DIR" --output "$OUTPUT_DIR" \
    --repeats "${REPEATS:-20}"
echo "Finished: $(date)"

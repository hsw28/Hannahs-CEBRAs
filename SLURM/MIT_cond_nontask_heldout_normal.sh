#!/bin/bash
# One six-hour continuation segment on mit_normal_gpu per submission.
# It resumes from the preemptable run's checkpoint/output directory.
# Examples from the repo root:
#   sbatch --export=ALL,RAT=0314 SLURM/MIT_cond_nontask_heldout_normal.sh
#   sbatch --export=ALL,RAT=0816 SLURM/MIT_cond_nontask_heldout_normal.sh
#SBATCH --job-name=MIT-nt-normal
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=MIT-nt-normal-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu

set -euo pipefail
REPO_DIR="$HOME/Programming/Hannahs-CEBRAs"
DATA_ROOT="$HOME/Programming/data_eyeblink"
RAT="${RAT:-0222}"
case "$RAT" in
    0222|0307|0313|0816) RAT_FOLDER="$RAT" ;;
    0314) RAT_FOLDER=314 ;;
    *) echo "Unsupported RAT=$RAT; use 0222, 0307, 0313, 0314, or 0816" >&2; exit 2 ;;
esac
DATA_DIR="$DATA_ROOT/rat${RAT_FOLDER}/cebra_variables"
# Resume only the corrected ordered-label run; do not mix with the old
# shuffled-label checkpoint in nontask_heldout_MIT_preemptable.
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

echo "Job: ${SLURM_JOB_ID}; rat=$RAT; data=$DATA_DIR; resume_output=$OUTPUT_DIR; started=$(date)"
srun python -u "$REPO_DIR/scripts/MIT_cond_nontask_heldout.py" \
    --rat "$RAT" --data-dir "$DATA_DIR" --output "$OUTPUT_DIR" \
    --repeats "${REPEATS:-20}"
echo "Finished: $(date)"

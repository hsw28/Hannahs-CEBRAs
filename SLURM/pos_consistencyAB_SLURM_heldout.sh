#!/bin/bash
#SBATCH --account=b1227
#SBATCH --partition=b1227
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=1-2
#SBATCH --mem=12GB
#SBATCH --time=24:00:00
#SBATCH --job-name=pos_consistencyAB_heldout
#SBATCH --output=pos_consistencyAB_heldout.%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu

# can run like sbatch /home/hsw967/Programming/Hannahs-CEBRAs/SLURM/pos_consistencyAB_SLURM_heldout.sh set0222

# Submit from ONE animal's data directory, e.g.:
# sbatch /home/hsw967/Programming/Hannahs-CEBRAs/SLURM/pos_consistencyAB_SLURM_heldout.sh set0222
# Override hours BEFORE the script path (SLURM handles this directly):
# sbatch --time=48:00:00 /home/hsw967/Programming/Hannahs-CEBRAs/SLURM/pos_consistencyAB_SLURM_heldout.sh set0816
# Resume ONLY group 1, using its exact timestamped result folder (not the job parent):
# sbatch --array=1 --time=12:00:00 /home/hsw967/Programming/Hannahs-CEBRAs/SLURM/pos_consistencyAB_SLURM_heldout.sh set0816 --resume-from /path/to/set0816_group1_dim3_TIMESTAMP
# Or automatically find that animal/group/dimension under ./position_consistency_results_heldout:
# sbatch --array=1 --time=24:00:00 /home/hsw967/Programming/Hannahs-CEBRAs/SLURM/pos_consistencyAB_SLURM_heldout.sh set0816 --resume-from auto
# Multiple matching result folders require an explicit path; no newest-folder guessing.
# Resume only after the previous job has stopped. Completed runs are reused;
# interrupted fits restart from their seed (no within-fit optimizer checkpoints).
# Reuse original input files, preprocessing flags, dimension, seed and iterations.
# Valid animals: set0222, set0307, set0313, set0314, set0816.
# Array task 1 runs parameter group 1; task 2 runs group 2 (no duplicate runs).
# Each task: 20 fits each for An, B1, An_shuffled, B1_shuffled; default dimension 3.
# Saves train and test embeddings per run, and the lowest-training-loss weights.
# The final half of the original frames is held out by default.
# Additional Python options can follow the animal, e.g. --dimensions 2 3 5 7 10.
# A dimension sweep runs sequentially within each task and may need more walltime.
# To run one parameter group only, submit with sbatch --array=1 (or --array=2).
# Optional environment overrides: REPO_DIR, DATA_DIR, TRACE_AN, TRACE_B1,
# POS_AN, POS_B1, OUTPUT_DIR. Relative input overrides are relative to DATA_DIR.

set -eo pipefail

parameter_set_name="${1:-}"
case "$parameter_set_name" in
    set0222|set0307|set0313|set0314|set0816) ;;
    *) echo "Usage: sbatch $0 set0222|set0307|set0313|set0314|set0816 [Python options]" >&2; exit 2 ;;
esac
shift
parameter_group="${SLURM_ARRAY_TASK_ID:?Submit with sbatch as an array job}"
case "$parameter_group" in
    1|2) ;;
    *) echo "Array task must be 1 or 2 (parameter group)." >&2; exit 2 ;;
esac

REPO_DIR="${REPO_DIR:-/home/hsw967/Programming/Hannahs-CEBRAs}"
DATA_DIR="${DATA_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$DATA_DIR"
TRACE_AN="${TRACE_AN:-traceAnB1_An.mat}"
TRACE_B1="${TRACE_B1:-traceAnB1_B1.mat}"
# Existing cluster scripts use posAn/posB1; also accept PosAn/PosB1.
if [[ -z "${POS_AN:-}" ]]; then
    POS_AN=posAn.mat
    [[ -f "$POS_AN" ]] || POS_AN=PosAn.mat
fi
if [[ -z "${POS_B1:-}" ]]; then
    POS_B1=posB1.mat
    [[ -f "$POS_B1" ]] || POS_B1=PosB1.mat
fi
for input in "$TRACE_AN" "$TRACE_B1" "$POS_AN" "$POS_B1"; do
    [[ -f "$input" ]] || { echo "Missing input: $DATA_DIR/$input" >&2; exit 2; }
done
[[ -f "$REPO_DIR/scripts/pos_consistencyAB_script_heldout.py" ]] || {
    echo "Missing position consistency runner in $REPO_DIR" >&2; exit 2;
}
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_DIR/position_consistency_results_heldout/job_${SLURM_ARRAY_JOB_ID}_${parameter_set_name}/group_${parameter_group}}"

module purge
eval "$(conda shell.bash hook)"
conda activate ratinabox
export PYTHONPATH="$REPO_DIR:$REPO_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

echo "Animal: $parameter_set_name; parameter group: $parameter_group; data: $DATA_DIR"
echo "Output: $OUTPUT_DIR"
POSITION_ANIMAL="$parameter_set_name"
source "$REPO_DIR/SLURM/position_heldout_resume.sh"
position_run_python "$REPO_DIR/scripts/pos_consistencyAB_script_heldout.py" \
    "$TRACE_AN" "$TRACE_B1" "$POS_AN" "$POS_B1" \
    --iterations 20 \
    --dimensions 3 \
    --seed 42 \
    --device cuda \
    --output-dir "$OUTPUT_DIR" \
    "${position_resume_args[@]}" \
    "$@" \
    --parameter_set_name "$parameter_set_name" \
    --parameter-group "$parameter_group"

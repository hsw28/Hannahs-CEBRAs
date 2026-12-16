#!/bin/bash
#SBATCH --account=b1227
#SBATCH --partition=b1227
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=12GB
#SBATCH --time=24:00:00
#SBATCH --job-name=pos_consistencyAA_heldout
#SBATCH --output=pos_consistencyAA_heldout.%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu

# Submit from ONE animal's cebra_variables directory. Group 2 by default, no array:
# sbatch /home/hsw967/Programming/Hannahs-CEBRAs/SLURM/pos_consistencyAA_SLURM_heldout.sh set0222
# For group 1: append --parameter-group 1 to the sbatch command.
# Defaults: traceA1An_A1.mat, posA1.mat/PosA1.mat, and find matching-group results
# under position_consistency_results_heldout. Job IDs and timestamps are not required.
# Multiple matching results trigger a clear error instead of choosing silently.
# Optional environment overrides: REPO_DIR, DATA_DIR, OUTPUT_DIR,
# REFERENCE_AN_DIR, TRACE_ANMINUS1, POS_ANMINUS1.
# Additional Python flags may follow the animal (e.g. --reference-an DIR).
# Legacy form remains supported: animal REFERENCE_DIR TRACE.mat POS.mat [flags].
# Each run trains An-1 real/shuffled only (20 fits each), reusing held-out An.
# Resume with --resume-from /exact/result/folder or --resume-from auto.

set -eo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch $0 set0222|set0307|set0313|set0314|set0816 [Python options]" >&2
    exit 2
fi
animal="$1"
shift
reference_an="${REFERENCE_AN_DIR:-position_consistency_results_heldout}"
trace_previous="${TRACE_ANMINUS1:-traceA1An_A1.mat}"
pos_previous="${POS_ANMINUS1:-}"
if [[ $# -gt 0 && "$1" != --* ]]; then
    if [[ $# -lt 3 ]]; then
        echo "Legacy overrides require REFERENCE_DIR TRACE.mat POS.mat together." >&2
        exit 2
    fi
    reference_an="$1"
    trace_previous="$2"
    pos_previous="$3"
    shift 3
fi
case "$animal" in
    set0222|set0307|set0313|set0314|set0816) ;;
    *) echo "Unknown animal: $animal" >&2; exit 2 ;;
esac
REPO_DIR="${REPO_DIR:-/home/hsw967/Programming/Hannahs-CEBRAs}"
DATA_DIR="${DATA_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$DATA_DIR"
# Match the AB runner: accept either capitalization unless explicitly overridden.
if [[ -z "$pos_previous" ]]; then
    pos_previous=posA1.mat
    [[ -f "$pos_previous" ]] || pos_previous=PosA1.mat
fi
for input in "$trace_previous" "$pos_previous"; do
    [[ -f "$input" ]] || { echo "Missing An-1 input: $input (relative to $DATA_DIR)" >&2; exit 2; }
done
[[ -f "$REPO_DIR/scripts/pos_consistencyAA_script_heldout.py" && -f "$REPO_DIR/pos_consistency_heldout.py" ]] || {
    echo "Missing An-1 runner/module in $REPO_DIR" >&2; exit 2;
}
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_DIR/position_consistency_AA_results_heldout/job_${SLURM_JOB_ID}_${animal}}"
module purge
eval "$(conda shell.bash hook)"
conda activate ratinabox
export PYTHONPATH="$REPO_DIR:$REPO_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
echo "Animal: $animal; parameter group selected by Python options (default 2); existing An: $reference_an"
echo "An-1 trace: $trace_previous; position: $pos_previous; output: $OUTPUT_DIR"
POSITION_ANIMAL="$animal"
source "$REPO_DIR/SLURM/position_heldout_resume.sh"
position_run_python "$REPO_DIR/scripts/pos_consistencyAA_script_heldout.py" \
    "$trace_previous" "$pos_previous" \
    --iterations 20 --dimension 3 --device cuda \
    --output-dir "$OUTPUT_DIR" --reference-an "$reference_an" "${position_resume_args[@]}" "$@" \
    --parameter_set_name "$animal"

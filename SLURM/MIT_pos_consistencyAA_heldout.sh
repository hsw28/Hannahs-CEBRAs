#!/bin/bash
# MIT held-out position consistency, An-1 versus An.
# Submit with a dependency on the corresponding AB job.
#SBATCH --job-name=MIT-pos-AA-held
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=MIT-pos-AA-held-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu

set -eo pipefail
animal="${1:-}"; shift || true
case "$animal" in set0222|set0307|set0313|set0314|set0816) ;; *) echo "Missing/invalid animal" >&2; exit 2 ;; esac
rat="${RAT:-${animal#set}}"
case "$rat" in 0222|0307|0313|0816) folder="$rat" ;; 0314|314) rat=0314; folder=314 ;; *) echo "Unsupported RAT=$rat" >&2; exit 2 ;; esac
repo="${REPO_DIR:-$HOME/Programming/Hannahs-CEBRAs}"
data="${DATA_DIR:-$HOME/Programming/data_eyeblink/rat${folder}/cebra_variables}"
cd "$data"
trace="${TRACE_ANMINUS1:-traceA1An_A1.mat}"
pos="${POS_ANMINUS1:-posA1.mat}"
[[ -f "$pos" ]] || pos=PosA1.mat
for f in "$trace" "$pos"; do [[ -f "$f" ]] || { echo "Missing $data/$f" >&2; exit 2; }; done
reference="${REFERENCE_AN_DIR:-$data/position_consistency_results_heldout}"
OUTPUT_DIR="${OUTPUT_DIR:-$data/position_consistency_AA_results_heldout/job_${SLURM_JOB_ID}_${animal}}"
module purge
module load miniforge
source activate ratinabox
export PYTHONUNBUFFERED=1 PYTHONPATH="$repo:$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
POSITION_ANIMAL="$animal"
source "$repo/SLURM/position_heldout_resume.sh"
position_run_python "$repo/scripts/pos_consistencyAA_script_heldout.py" \
  "$trace" "$pos" --iterations 20 --dimension 3 --device cuda --output-dir "$OUTPUT_DIR" \
  --reference-an "$reference" "${position_resume_args[@]}" "$@" --parameter_set_name "$animal"

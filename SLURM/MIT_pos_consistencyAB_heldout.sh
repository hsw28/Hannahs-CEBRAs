#!/bin/bash
# MIT held-out position consistency, An versus B1.
# Submit one rat at a time with --array=2, selecting mit_normal_gpu or
# mit_preemptable_gpu on the sbatch command line.
#SBATCH --job-name=MIT-pos-AB-held
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=MIT-pos-AB-held-%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu

set -eo pipefail
animal="${1:-}"; shift || true
case "$animal" in set0222|set0307|set0313|set0314|set0816) ;; *) echo "Usage: sbatch ... --export=ALL,RAT=0222 $0 set0222 [options]" >&2; exit 2 ;; esac
group="${SLURM_ARRAY_TASK_ID:?Submit with --array=2}"
[[ "$group" == 1 || "$group" == 2 ]] || { echo "Use --array=1 or --array=2" >&2; exit 2; }
rat="${RAT:-${animal#set}}"
case "$rat" in 0222|0307|0313|0816) folder="$rat" ;; 0314|314) rat=0314; folder=314 ;; *) echo "Unsupported RAT=$rat" >&2; exit 2 ;; esac
repo="${REPO_DIR:-$HOME/Programming/Hannahs-CEBRAs}"
data="${DATA_DIR:-$HOME/Programming/data_eyeblink/rat${folder}/cebra_variables}"
cd "$data"
trace_an="${TRACE_AN:-traceAnB1_An.mat}"; trace_b1="${TRACE_B1:-traceAnB1_B1.mat}"
pos_an="${POS_AN:-posAn.mat}"; [[ -f "$pos_an" ]] || pos_an=PosAn.mat
pos_b1="${POS_B1:-posB1.mat}"; [[ -f "$pos_b1" ]] || pos_b1=PosB1.mat
for f in "$trace_an" "$trace_b1" "$pos_an" "$pos_b1"; do [[ -f "$f" ]] || { echo "Missing $data/$f" >&2; exit 2; }; done
OUTPUT_DIR="${OUTPUT_DIR:-$data/position_consistency_results_heldout/job_${SLURM_ARRAY_JOB_ID}_${animal}/group_${group}}"
module purge
module load miniforge
source activate ratinabox
export PYTHONUNBUFFERED=1 PYTHONPATH="$repo:$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
POSITION_ANIMAL="$animal"
source "$repo/SLURM/position_heldout_resume.sh"
position_run_python "$repo/scripts/pos_consistencyAB_script_heldout.py" \
  "$trace_an" "$trace_b1" "$pos_an" "$pos_b1" --iterations 20 --dimensions 3 --seed 42 \
  --device cuda --output-dir "$OUTPUT_DIR" "${position_resume_args[@]}" "$@" \
  --parameter_set_name "$animal" --parameter-group "$group"

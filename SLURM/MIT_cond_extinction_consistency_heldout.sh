#!/bin/bash
# MIT version of the held-out An–extinction consistency array.
# Submit from any directory on ORCD; inputs and outputs are in $HOME/Programming.
# Note: the Python analysis currently writes results only after all repeats finish.
# If a preemptable job is interrupted, requeueing restarts that rat from the beginning.
#SBATCH --job-name=MIT-ext-held
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --array=0-2%3
#SBATCH --output=MIT-ext-held-%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu

set -eo pipefail
module purge
module load miniforge
source activate ratinabox
set -u

rats=(0222 0313 314)
rat_folder=${rats[$SLURM_ARRAY_TASK_ID]}
rat=$rat_folder
[[ "$rat" == "314" ]] && rat=0314

repo="$HOME/Programming/Hannahs-CEBRAs"
data="$HOME/Programming/data_eyeblink/rat${rat_folder}/cebra_variables"
output=${OUTPUT_DIR:-"$HOME/Programming/data_eyeblink/extinction_consistency_heldout_MIT"}

for f in traceAn.mat eyeblinkAn.mat traceExt.mat eyeblinkExt.mat; do
    [[ -f "$data/$f" ]] || { echo "Missing input: $data/$f" >&2; exit 1; }
done

cd "$repo"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
echo "job=$SLURM_JOB_ID rat=$rat data=$data output=$output started=$(date)"
srun python -u "$repo/scripts/cond_extinction_consistency_heldout.py" \
    --rat "$rat" --data-dir "$data" --output "$output" \
    --repeats "${REPEATS:-20}" "$@"
echo "finished=$(date)"

#!/bin/bash
#SBATCH --job-name=fig4-3d-fit
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-4%2
#SBATCH --output=fig4-3d-fit-%A_%a.log
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
set -eo pipefail
module purge
module load miniforge
source activate ratinabox
set -u

rats=(0222 0307 0313 314 0816)
rat_folder=${rats[$SLURM_ARRAY_TASK_ID]}
rat=$rat_folder
[[ "$rat" == 314 ]] && rat=0314
repo="$HOME/Programming/Hannahs-CEBRAs"
data="$HOME/Programming/data_eyeblink/rat${rat_folder}/cebra_variables"
output="${OUTPUT_DIR:-$HOME/Programming/data_eyeblink/figure4_heldout_models_3d}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

requeue_fit() {
    task_id="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    echo "Requeueing $task_id. Completed fits will be reused."
    scontrol requeue "$task_id"
    exit 0
}
trap requeue_fit USR1
cd "$repo"
echo "rat=$rat dimension=3 data=$data output=$output"
srun python -u "$repo/scripts/cond_consistency_across_rats_heldout.py" \
    --rat "$rat" --data-dir "$data" --output-dir "$output" \
    --divisions 5 --dimensions 3 --iterations 20 --train-fraction 0.5 &
step_pid=$!
set +e
wait "$step_pid"
rc=$?
set -e
exit "$rc"

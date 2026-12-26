#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --job-name=grid-r5-xfer
#SBATCH --array=0-1%2
#SBATCH --output=grid-r5-xfer-%A_%a.log
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
set -euo pipefail

if [[ -f "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation/scripts/grid_forward_transfer_rat0816.py" ]]; then
    cd "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation"
else
    cd "$SLURM_SUBMIT_DIR"
fi

test -f scripts/grid_forward_transfer_rat0816.py || { echo "Missing grid search script"; exit 1; }
profile="${1:-standard}"
case "$profile" in
    standard|extended|rat0816_3d) rat=rat0816 ;;
    rat0314|rat0314_3d) rat=rat0314 ;;
    *) echo "Unknown grid profile: $profile"; exit 1 ;;
esac
DATA="${DATA:-$HOME/Programming/data_eyeblink}"
rat_folder="$rat"
if [[ "$rat" == rat0314 ]]; then rat_folder=rat314; fi
test -f "$DATA/$rat_folder/cebra_variables/traceAnB1_An.mat" || {
    echo "Missing $rat A(n) source data under $DATA"; exit 1;
}
test -f "$DATA/$rat_folder/cebra_variables/traceAnB1_B1.mat" || {
    echo "Missing $rat B(1) source data under $DATA"; exit 1;
}
export DATA OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"

requeue_grid_task() {
    task_id="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    echo "Requeueing task ${task_id}; completed fits are checkpointed."
    scontrol requeue "$task_id"
    exit 0
}

# The warning also covers a fit still running near the six-hour limit.
trap requeue_grid_task USR1
set +e
srun "$PYTHON" -u scripts/grid_forward_transfer_rat0816.py \
    --profile "$profile" --shard "$SLURM_ARRAY_TASK_ID" --shards 2 --chunk-seconds 21600 &
step_pid=$!
wait "$step_pid"
rc=$?
set -e
if [[ $rc -eq 75 ]]; then
    requeue_grid_task
fi
exit "$rc"

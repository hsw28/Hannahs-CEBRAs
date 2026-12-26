#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --job-name=grid-3d-shared
#SBATCH --array=0-1%2
#SBATCH --output=grid-3d-shared-%A_%a.log
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
set -euo pipefail

if [[ -f "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation/scripts/grid_forward_transfer_rat0816.py" ]]; then
    cd "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation"
else
    cd "$SLURM_SUBMIT_DIR"
fi

profile="${1:?Pass rat0816_3d or rat0314_3d}"
case "$profile" in
    rat0816_3d) rat_folder=rat0816 ;;
    rat0314_3d) rat_folder=rat314 ;;
    *) echo "Unknown profile: $profile"; exit 1 ;;
esac
DATA="${DATA:-$HOME/Programming/data_eyeblink}"
for session in An B1; do
    test -f "$DATA/$rat_folder/cebra_variables/traceAnB1_${session}.mat" || {
        echo "Missing $rat_folder $session data under $DATA"; exit 1;
    }
done
export DATA OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"

requeue_shared_task() {
    task_id="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    echo "Requeueing $task_id; completed fits are checkpointed."
    scontrol requeue "$task_id"
    exit 0
}
trap requeue_shared_task USR1
set +e
srun "$PYTHON" -u scripts/grid_forward_transfer_rat0816.py \
    --profile "$profile" --shared-queue --chunk-seconds 21600 &
step_pid=$!
wait "$step_pid"
rc=$?
set -e
if [[ $rc -eq 75 ]]; then
    requeue_shared_task
fi
if [[ $rc -eq 0 && "${SLURM_JOB_PARTITION:-}" == mit_normal_gpu && -n "${GRID_PREEMPT_ARRAY_ID:-}" ]]; then
    # The grid is complete. Cancel only preemptable tasks still waiting.
    while read -r task_id; do
        [[ -n "$task_id" ]] && scancel "$task_id" || true
    done < <(squeue -r -h -j "$GRID_PREEMPT_ARRAY_ID" -t PENDING -o '%i' || true)
fi
exit "$rc"

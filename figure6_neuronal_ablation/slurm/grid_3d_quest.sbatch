#!/bin/bash
#SBATCH --partition=gengpu
#SBATCH --account=p32472
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --job-name=grid3d-quest
#SBATCH --output=grid3d-quest-%A_%a.log
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
if [[ -f figure6_neuronal_ablation/scripts/grid_forward_transfer_rat0816.py ]]; then
    cd figure6_neuronal_ablation
fi
DATA="${DATA:-/projects/p32072/data_eyeblink}"
GRID_ROOT="${GRID_ROOT:-$DATA/figure6_grid_3d_quest}"
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"
profile="${GRID_PROFILE:?Submit with submit_grid_3d_quest.sh}"
shards="${GRID_SHARDS:-8}"
index="${SLURM_ARRAY_TASK_ID:?}"
if [[ "$profile" == both ]]; then
    if (( index < shards )); then
        profile=rat0816_3d
    else
        profile=rat0314_3d
        index=$((index - shards))
    fi
fi
case "$profile" in
    rat0816_3d) rat=rat0816 ;;
    rat0314_3d)
        rat=rat0314
        if [[ ! -d "$DATA/$rat/cebra_variables" ]]; then rat=rat314; fi
        ;;
    *) echo "Unknown profile $profile" >&2; exit 1 ;;
esac
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 1; }
for session in An B1; do
    [[ -f "$DATA/$rat/cebra_variables/traceAnB1_${session}.mat" ]] || {
        echo "Missing $DATA/$rat/cebra_variables/traceAnB1_${session}.mat" >&2
        exit 1
    }
done
mkdir -p "$GRID_ROOT"
export DATA OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
requeue_task() {
    echo "Requeueing ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; completed fits are saved."
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}
trap requeue_task USR1
set +e
srun "$PYTHON" -u scripts/grid_forward_transfer_rat0816.py \
    --profile "$profile" --out "$GRID_ROOT/$profile" \
    --shard "$index" --shards "$shards" --chunk-seconds 151200 &
step=$!
wait "$step"
rc=$?
set -e
if (( rc == 75 )); then requeue_task; fi
exit "$rc"

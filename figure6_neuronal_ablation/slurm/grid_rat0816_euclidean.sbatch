#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
set -euo pipefail

if [[ -f "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation/scripts/grid_rat0816_euclidean.py" ]]; then
    cd "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation"
else
    cd "$SLURM_SUBMIT_DIR"
fi
export DATA="${DATA:-$HOME/Programming/data_eyeblink}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"
requeue_grid() {
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}
trap requeue_grid USR1
set +e
srun "$PYTHON" -u scripts/grid_rat0816_euclidean.py --stage "${EUCLIDEAN_STAGE:-initial}" --chunk-seconds 21600 &
step=$!
wait "$step"
rc=$?
set -e
if (( rc == 75 )); then requeue_grid; fi
exit "$rc"

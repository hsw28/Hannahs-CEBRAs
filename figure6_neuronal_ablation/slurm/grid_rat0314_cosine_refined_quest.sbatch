#!/bin/bash
#SBATCH --partition=gengpu
#SBATCH --account=p32072
#SBATCH --qos=normal
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail

if [[ -f "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation/scripts/grid_rat0314_cosine_refined.py" ]]; then
    cd "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation"
else
    cd "$SLURM_SUBMIT_DIR"
fi
export DATA="${DATA:-/projects/p32072/data_eyeblink}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT="${COSINE_0314_OUT:-$DATA/figure6_grid_cosine_quest/rat0314_3d_refined}"
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"
requeue_grid() {
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}
trap requeue_grid USR1
set +e
srun "$PYTHON" -u scripts/grid_rat0314_cosine_refined.py --out "$OUT" --chunk-seconds 151200 &
step=$!
wait "$step"
rc=$?
set -e
if (( rc == 75 )); then requeue_grid; fi
exit "$rc"

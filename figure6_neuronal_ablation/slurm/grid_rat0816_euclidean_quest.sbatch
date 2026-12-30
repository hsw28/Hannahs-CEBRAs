#!/bin/bash
#SBATCH --partition=gengpu
#SBATCH --account=p32072
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail

if [[ -f "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation/scripts/grid_rat0816_euclidean.py" ]]; then
    cd "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation"
else
    cd "$SLURM_SUBMIT_DIR"
fi
export DATA="${DATA:-/projects/p32072/data_eyeblink}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
stage="${EUCLIDEAN_STAGE:-initial}"
suffix=""
if [[ "$stage" == followup ]]; then suffix="_followup"; fi
OUT="${EUCLIDEAN_OUT:-$DATA/figure6_grid_euclidean_quest/rat0816_3d$suffix}"
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 1; }
requeue_grid() {
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}
trap requeue_grid USR1
set +e
srun "$PYTHON" -u scripts/grid_rat0816_euclidean.py --stage "$stage" --out "$OUT" --chunk-seconds 151200 &
step=$!
wait "$step"
rc=$?
set -e
if (( rc == 75 )); then requeue_grid; fi
exit "$rc"

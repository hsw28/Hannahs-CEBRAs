#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --job-name=grid-r5-xfer
#SBATCH --output=grid-r5-xfer-%j.log
#SBATCH --requeue
set -euo pipefail

if [[ -f "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation/scripts/grid_forward_transfer_rat0816.py" ]]; then
    cd "$SLURM_SUBMIT_DIR/figure6_neuronal_ablation"
else
    cd "$SLURM_SUBMIT_DIR"
fi

test -f scripts/grid_forward_transfer_rat0816.py || { echo "Missing grid search script"; exit 1; }
DATA="${DATA:-$HOME/Programming/data_eyeblink}"
test -f "$DATA/rat0816/cebra_variables/traceAnB1_An.mat" || {
    echo "Missing rat0816 A(n) source data under $DATA"; exit 1;
}
test -f "$DATA/rat0816/cebra_variables/traceAnB1_B1.mat" || {
    echo "Missing rat0816 B(1) source data under $DATA"; exit 1;
}
export DATA OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}"

# Each Python run stops between completed fits after five hours, leaving one
# hour for Slurm to requeue this same job. Per-fit JSON checkpoints are durable.
while true; do
    set +e
    srun "$PYTHON" -u scripts/grid_forward_transfer_rat0816.py --chunk-seconds 18000
    rc=$?
    set -e
    if [[ $rc -eq 0 ]]; then
        break
    elif [[ $rc -eq 75 ]]; then
        echo "Requeueing job ${SLURM_JOB_ID}; completed fits are checkpointed."
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    else
        exit "$rc"
    fi
done

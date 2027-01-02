#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x-%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root="$HOME/Programming/data_eyeblink"
if [[ $1 == quest ]]; then
    root=/projects/p32072/data_eyeblink
    # Older Quest TorchScript NVRTC cannot compile for Hopper.
    if [[ ${3:-} == h100 ]]; then
        hroot="/projects/p32072/$USER/cebra_h100"
        export CENTERED_H100=1 CENTERED_PYTHON="$hroot/env/bin/python"
        export PYTHONNOUSERSITE=1 TMPDIR="$hroot/tmp" XDG_CACHE_HOME="$hroot/cache"
        unset PYTORCH_JIT
    else
        export PYTORCH_JIT=0
    fi
fi
nvidia-smi --query-gpu=name,driver_version --format=csv
count=1
if [[ ${CENTERED_H100:-0} == 1 ]]; then
    count=4
fi
echo "Launching $count independent fit workers on one GPU"
pids=()
checkpoint_workers() {
    local pid
    for pid in "${pids[@]}"; do
        kill -USR1 "$pid" 2>/dev/null || true
    done
}
trap checkpoint_workers USR1
for ((i=0; i<count; i++)); do
    CENTERED_SLOT="$i" "${CENTERED_PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}" -u \
        figure6_neuronal_ablation/scripts/centered_screen.py "$1" "$root" \
        --seconds "$(($2*3600-420))" &
    pids+=("$!")
done
failed=0
resume=0
for pid in "${pids[@]}"; do
    rc=0
    wait "$pid" || rc=$?
    # A trapped USR1 interrupts bash wait before the child finishes saving.
    if (( rc > 128 )) && kill -0 "$pid" 2>/dev/null; then
        rc=0
        wait "$pid" || rc=$?
    fi
    echo "Worker $pid exited $rc"
    if (( rc == 75 )); then
        resume=1
    elif (( rc != 0 )); then
        failed=$rc
    fi
done
if (( failed )); then exit "$failed"; fi
if (( resume )); then
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
fi

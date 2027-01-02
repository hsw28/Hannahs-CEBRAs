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
worker=''
trap 'if [[ -n $worker ]]; then kill -USR1 "$worker" || true; fi' USR1
"${CENTERED_PYTHON:-$HOME/.conda/envs/ratinabox/bin/python}" -u \
    figure6_neuronal_ablation/scripts/centered_screen.py "$1" "$root" \
    --seconds "$(($2*3600-420))" &
worker=$!
set +e
wait "$worker"
rc=$?
if (( rc > 128 )) && kill -0 "$worker" 2>/dev/null; then
    wait "$worker"
    rc=$?
fi
set -e
if (( rc == 75 )); then
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
else
    exit "$rc"
fi

#!/bin/bash
set -euo pipefail
phase=$1
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "job=$SLURM_JOB_ID index=$SLURM_ARRAY_TASK_ID phase=$phase"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c 'from importlib.metadata import version; print("CEBRA", version("cebra"), "Torch", version("torch"))'
srun python -u "ranked_neuronal_ablation/$phase.py" "$@" --index "$SLURM_ARRAY_TASK_ID"

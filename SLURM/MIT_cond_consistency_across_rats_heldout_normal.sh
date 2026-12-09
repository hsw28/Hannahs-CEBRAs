#!/bin/bash
# MIT normal-GPU version of the held-out Figure 4 model/embedding array.
# Override DIVISIONS=2 or DIVISIONS=5 at submission time.
#SBATCH --job-name=MIT-fig4-held
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-4%2
#SBATCH --output=MIT-fig4-held-%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu

set -eo pipefail
module purge
module load miniforge
source activate ratinabox
set -u

rats=(0222 0307 0313 314 0816)
rat_folder=${rats[$SLURM_ARRAY_TASK_ID]}
rat=$rat_folder
[[ "$rat" == "314" ]] && rat=0314

repo="$HOME/Programming/Hannahs-CEBRAs"
data="$HOME/Programming/data_eyeblink/rat${rat_folder}/cebra_variables"
output=${OUTPUT_DIR:-"$HOME/Programming/data_eyeblink/figure4_heldout_models_MIT"}
divisions=${DIVISIONS:-5}

export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

for session in A1 An B1 B2; do
    [[ -f "$data/trace${session}.mat" ]] || { echo "Missing trace${session}.mat in $data" >&2; exit 1; }
    [[ -f "$data/eyeblink${session}.mat" ]] || { echo "Missing eyeblink${session}.mat in $data" >&2; exit 1; }
done

cd "$repo"
echo "job=$SLURM_JOB_ID rat=$rat divisions=$divisions data=$data output=$output started=$(date)"
srun python -u "$repo/scripts/cond_consistency_across_rats_heldout.py" \
    --rat "$rat" --data-dir "$data" --output-dir "$output" \
    --divisions "$divisions" --dimensions 2 5 10 \
    --iterations "${ITERATIONS:-20}" --train-fraction 0.5
echo "finished=$(date)"

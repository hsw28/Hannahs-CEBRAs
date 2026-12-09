#!/bin/bash
# Held-out Figure 4 model/embedding generation for all five rats.
# Override DIVISIONS=2 or DIVISIONS=5 at submission time.
#SBATCH --account=b1227
#SBATCH --partition=b1227
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-4%2
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --job-name=fig4-heldout
#SBATCH --output=fig4-heldout.%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL,ARRAY_TASKS
#SBATCH --mail-user=hsw@northwestern.edu

set -eo pipefail
module purge
eval "$(conda shell.bash hook)"
conda activate ratinabox
set -u

rats=(0222 0307 0313 314 0816)
rat_folder=${rats[$SLURM_ARRAY_TASK_ID]}
rat=$rat_folder
[[ "$rat" == "314" ]] && rat=0314
repo=/home/hsw967/Programming/Hannahs-CEBRAs
data=/projects/p32072/data_eyeblink/rat${rat_folder}/cebra_variables
output=${OUTPUT_DIR:-/projects/p32072/data_eyeblink/figure4_heldout_models}
divisions=${DIVISIONS:-5}

export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

for session in A1 An B1 B2; do
  [[ -f "$data/trace${session}.mat" ]] || { echo "Missing trace${session}.mat" >&2; exit 1; }
  [[ -f "$data/eyeblink${session}.mat" ]] || { echo "Missing eyeblink${session}.mat" >&2; exit 1; }
done

cd "$repo"
srun python -u "$repo/scripts/cond_consistency_across_rats_heldout.py" \
  --rat "$rat" --data-dir "$data" --output-dir "$output" \
  --divisions "$divisions" --dimensions 2 5 10 \
  --iterations "${ITERATIONS:-20}" --train-fraction 0.5

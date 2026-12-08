#!/bin/bash
# Held-out A(n)-extinction consistency: randomized 50/50 complete-trial split.
# Submit from any directory; inputs and outputs are on the project filesystem.
#SBATCH --account=b1227
#SBATCH --partition=b1227
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-2%2
#SBATCH --mem=10GB
#SBATCH --time=24:00:00
#SBATCH --job-name=cebra_ext_held
#SBATCH --output=cebra_ext_held.%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL,ARRAY_TASKS
#SBATCH --mail-user=hsw@northwestern.edu

set -eo pipefail
module purge
eval "$(conda shell.bash hook)"
conda activate ratinabox
set -u

rats=(0222 0313 314)
rat_folder=${rats[$SLURM_ARRAY_TASK_ID]}
rat=$rat_folder
[[ "$rat" == "314" ]] && rat=0314
repo=/home/hsw967/Programming/Hannahs-CEBRAs
data=/projects/p32072/data_eyeblink/rat${rat_folder}/cebra_variables
output=${OUTPUT_DIR:-/projects/p32072/data_eyeblink/extinction_consistency_heldout_5div}

export OMP_NUM_THREADS=1
python -u "$repo/scripts/cond_extinction_consistency_heldout.py" \
  --rat "$rat" --data-dir "$data" --output "$output" \
  --repeats "${REPEATS:-20}" "$@"

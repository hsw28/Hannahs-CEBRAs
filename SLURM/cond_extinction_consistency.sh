#!/bin/bash
#SBATCH --account=b1227
#SBATCH --partition=b1227
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-2%2
#SBATCH --mem=10GB
#SBATCH --time=18:00:00
#SBATCH --job-name=cebra_extinction
#SBATCH --output=cebra_extinction.%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL,ARRAY_TASKS
#SBATCH --mail-user=hsw@northwestern.edu

# Conda activation hooks may read unset variables (e.g. MKL_INTERFACE_LAYER).
set -eo pipefail
module purge
eval "$(conda shell.bash hook)"
conda activate ratinabox
set -u
rats=(0222 0313 314)
rat_folder=${rats[$SLURM_ARRAY_TASK_ID]}
rat=$rat_folder
if [[ "$rat" == "314" ]]; then
  rat=0314
fi
repo=/home/hsw967/Programming/Hannahs-CEBRAs
output=${OUTPUT_DIR:-/projects/p32072/data_eyeblink/extinction_consistency_5div}
export OMP_NUM_THREADS=1
python "$repo/scripts/cond_extinction_consistency.py" \
  --rat "$rat" --data-dir "/projects/p32072/data_eyeblink/rat${rat_folder}/cebra_variables" \
  --output "$output" --repeats "${REPEATS:-20}" "$@"

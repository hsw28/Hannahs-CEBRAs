#!/bin/bash
#SBATCH --account=b1227
#SBATCH --partition=b1227
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-4%2
#SBATCH --mem=12GB
#SBATCH --time=24:00:00
#SBATCH --job-name=cond_nontask
#SBATCH --output=cond_nontask.%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL,ARRAY_TASKS
#SBATCH --mail-user=hsw@northwestern.edu
set -eo pipefail
module purge
eval "$(conda shell.bash hook)"
conda activate ratinabox
set -u
rats=(0222 0307 0313 0314 0816)
rat=${rats[$SLURM_ARRAY_TASK_ID]}
folder=$rat
if [[ "$rat" == 0314 ]]; then folder=314; fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
repo=/home/hsw967/Programming/Hannahs-CEBRAs
python "$repo/scripts/cond_nontask_consistency.py" \
  --rat "$rat" --data-dir "/projects/p32072/data_eyeblink/rat${folder}/cebra_variables" \
  --output "${OUTPUT_DIR:-/projects/p32072/data_eyeblink/cond_nontask_consistency}" \
  --repeats "${REPEATS:-20}" --draws "${DRAWS:-1}" "$@"

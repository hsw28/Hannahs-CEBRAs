#!/bin/bash
#SBATCH --account=p32472
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0
#SBATCH --mem=12GB
#SBATCH --time=48:00:00
#SBATCH --job-name=cond3a_0313_5
#SBATCH --output=cond3a_heldout.%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu
set -eo pipefail
module purge; eval "$(conda shell.bash hook)"; conda activate ratinabox
set -u
export PYTHONPATH="/home/hsw967/Programming/Hannahs-CEBRAs:/home/hsw967/Programming/Hannahs-CEBRAs/scripts"
cd "$SLURM_SUBMIT_DIR"
python -u /home/hsw967/Programming/Hannahs-CEBRAs/scripts/cond_consistencyAB_saved_script4_dims_heldout.py ./traceA1.mat ./traceAn.mat ./traceB1.mat ./traceB2.mat ./eyeblinkA1.mat ./eyeblinkAn.mat ./eyeblinkB1.mat ./eyeblinkB2.mat 5 0 --iterations 20 --parameter_set_name set0313 --output-dir ./consistency_heldout_CSUS5

#!/bin/bash
#SBATCH --job-name=MIT-held-0313-2
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --output=MIT-held-0313-2-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hsw@northwestern.edu
RAT_FOLDER=0313; PARAM_SET=set0313; DIVISIONS=2
source "$HOME/Programming/Hannahs-CEBRAs/SLURM/MIT_cond_consistencyAB_saved_script4_dims_heldout_run.sh"

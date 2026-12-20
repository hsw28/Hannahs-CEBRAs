#!/bin/bash
set -eu
cd "$(dirname "$0")"
export COPYFILE_DISABLE=1
tar -czf fig6-pilot.tar.gz config.json scripts/{train,common,evaluate,summarize,plots,curves,pilot_report}.py slurm/pilot.sh slurm/*.sbatch results/rat0314.npz manifests/{pilot,partitions}.csv removal_subsets/pilot.csv statistics/{pilot_matching,fig3_reference,cost}.csv

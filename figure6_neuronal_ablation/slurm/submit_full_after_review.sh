#!/bin/bash
# Submit one reviewed range only. IDs are indices into the full pair manifest.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FIRST:?Specify first pair index}" "${LAST:?Specify last pair index}"
mkdir -p logs models
pairs=$(( $(wc -l < manifests/full.csv) / 2 ))
(( FIRST>=0 && FIRST<=LAST && LAST<pairs && LAST-FIRST<100 ))
sbatch --parsable --array="$FIRST-$LAST%2" --output='logs/full-%A_%a.log' slurm/train.sbatch full 1

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
fit=$(sbatch --parsable SLURM/MIT_fig4_heldout_3d.sh)
fit="${fit%%;*}"
score=$(sbatch --parsable --dependency="afterok:$fit" SLURM/MIT_fig4_decoding_3d.sh)
echo "3D model array: $fit"
echo "3D decoding: ${score%%;*} (starts after all model tasks succeed)"

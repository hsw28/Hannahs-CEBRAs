#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
profile="${1:-rat0314_3d}"
concurrency="${2:-8}"
shards="${GRID_SHARDS:-8}"
[[ "$concurrency" =~ ^[1-9][0-9]*$ && "$shards" =~ ^[1-9][0-9]*$ ]] || {
    echo "Concurrency and shard count must be positive integers." >&2; exit 1;
}
case "$profile" in
    rat0816_3d|rat0314_3d) tasks=$shards ;;
    both) tasks=$((2 * shards)) ;;
    *) echo "Usage: $0 {rat0816_3d|rat0314_3d|both} [concurrency]" >&2; exit 1 ;;
esac
export GRID_PROFILE="$profile" GRID_SHARDS="$shards"
sbatch --export=ALL --array="0-$((tasks - 1))%$concurrency" \
    figure6_neuronal_ablation/slurm/grid_3d_quest.sbatch

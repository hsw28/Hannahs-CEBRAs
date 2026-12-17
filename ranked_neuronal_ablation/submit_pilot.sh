#!/bin/bash
# Run from the repository root in the existing ratinabox environment.
set -euo pipefail
cluster=${1:?Specify orcd or quest}
data=${2:?Specify the absolute data_eyeblink directory}
out=${3:?Specify a new absolute result directory}
case "$cluster" in
    orcd|quest) ;;
    *) echo "Unknown cluster $cluster" >&2; exit 2 ;;
esac
[[ "$out" = /* && "$data" = /* ]]
mkdir -p "$out/logs"
base=ranked_neuronal_ablation
args=(--data "$data" --out "$out" --config "$base/pilot.json")
python "$base/features.py" "${args[@]}"
count=$(python "$base/ablate.py" "${args[@]}" --activity --count)
rank=$(sbatch --parsable --array=0 --output="$out/logs/rank-%A_%a.log" \
    "$base/$cluster.sbatch" rank "${args[@]}")
ablate=$(sbatch --parsable --dependency="afterok:${rank%%;*}" --array="0-$((count-1))%8" \
    --output="$out/logs/ablate-%A_%a.log" "$base/$cluster.sbatch" ablate "${args[@]}" --activity)
printf 'Ranking job %s\nAblation job %s\n' "$rank" "$ablate" | tee "$out/job_ids.txt"

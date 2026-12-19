#!/bin/bash
# Run on MIT after pulling the repository and copying the verified CSV.
set -euo pipefail
cd "$(dirname "$0")/.."
data="$HOME/Programming/data_eyeblink"
out="$data/ranked_ablation_fig2_orcd"
if [[ -s "$out/job_ids.txt" ]]; then
    echo "Already submitted jobs in $out. Check squeue --me before resubmitting." >&2
    cat "$out/job_ids.txt"
    exit 1
fi
export PROTOCOL=fig2
unset RESUME_ABLATION COMPANION_MAT FIG2_FEATURES
bash ranked_neuronal_ablation/submit_full.sh orcd "$data" "$out" 2 6
array=$(awk '$1=="grouped_ablation" && $2=="secondary" {print $3}' "$out/job_ids.txt" | cut -d';' -f1)
[[ "$array" =~ ^[0-9]+$ ]]
nohup bash ranked_neuronal_ablation/watch_mit_slots.sh "$array" > "$out/logs/slots.log" 2>&1 </dev/null &
echo "Slot monitor PID $! — log in $out/logs/slots.log"

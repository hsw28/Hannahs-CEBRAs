#!/bin/bash
# Run on MIT login node with nohup. Manages pending tasks of one Figure 4 array.
set -euo pipefail
array=${1:?Usage: fig4_fill_partitions.sh ARRAY_ID [STATE_DIR]}
[[ "$array" =~ ^[0-9]+$ ]] || { echo "Invalid array ID" >&2; exit 2; }
state=${2:-$HOME/Programming/data_eyeblink/figure4_heldout_models_3d/slots}
mkdir -p "$state"
exec 9>"$state/$array.lock"
flock -n 9 || { echo "Monitor already running for $array"; exit 1; }

throttle_set=0
errors=0
while true; do
    if ! queue=$(squeue -r -h -j "$array" -o '%i|%P|%T'); then
        errors=$((errors+1))
        (( errors < 5 )) || { echo "Repeated squeue errors; stopping"; exit 1; }
        sleep 45
        continue
    fi
    errors=0
    [[ -n "$queue" ]] || { echo "$(date) Array has no active tasks"; break; }
    normal_active=0
    normal_pending=()
    preempt_pending=()
    while IFS='|' read -r id partition status; do
        [[ "$id" == "${array}_"* ]] || continue
        if [[ "$partition" == mit_normal_gpu ]]; then
            if [[ "$status" == PENDING ]]; then
                normal_pending+=("$id")
            else
                normal_active=$((normal_active+1))
            fi
        elif [[ "$partition" == mit_preemptable && "$status" == PENDING ]]; then
            preempt_pending+=("$id")
        fi
    done <<< "$queue"
    normal_count=$((normal_active+${#normal_pending[@]}))
    # Move excess pending normal tasks first, preserving running work.
    for id in "${normal_pending[@]}"; do
        (( normal_count > 2 )) || break
        if scontrol update JobId="$id" Partition=mit_preemptable; then
            echo "$(date) $id -> preemptable"
            normal_count=$((normal_count-1))
        fi
    done
    for id in "${preempt_pending[@]}"; do
        (( normal_count < 2 )) || break
        if scontrol update JobId="$id" Partition=mit_normal_gpu; then
            echo "$(date) $id -> normal"
            normal_count=$((normal_count+1))
        fi
    done
    # Enable parallelism across partitions only after excess normal tasks
    # have been moved. Site QOS limits still apply.
    if (( throttle_set == 0 && normal_count <= 2 )); then
        scontrol update JobId="$array" ArrayTaskThrottle=5
        throttle_set=1
    fi
    echo "$(date) normal active/queued=$normal_count preemptable pending=${#preempt_pending[@]}"
    sleep 45
done

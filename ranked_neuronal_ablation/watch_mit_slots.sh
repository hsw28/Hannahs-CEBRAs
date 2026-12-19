#!/bin/bash
# Promote pending tasks of one ablation array when normal GPU slots are free.
set -euo pipefail
array=${1:?Specify the MIT preemptable ablation array job ID}
normal_slots=${NORMAL_SLOTS:-2}
preemptable_slots=${PREEMPTABLE_SLOTS:-6}
poll_seconds=${POLL_SECONDS:-60}
walltime=${ABLATION_WALLTIME:-03:00:00}

if [[ ! "$array" =~ ^[0-9]+$ || ! "$normal_slots" =~ ^[1-9][0-9]*$ ||
      ! "$preemptable_slots" =~ ^[1-9][0-9]*$ || ! "$poll_seconds" =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a numeric array ID, positive slot counts and polling interval." >&2
    exit 2
fi

lock_dir="$HOME/.cache/cebra-ablation"
mkdir -p "$lock_dir"
exec 9>"$lock_dir/mit-normal-slots-$array.lock"
if ! flock -n 9; then
    echo "A monitor for array $array is already running." >&2
    exit 1
fi

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

log "Monitoring array $array, normal GPU slots=$normal_slots, interval=${poll_seconds}s"
# The original array can now span two allocations. Its shared throttle must
# allow both the normal and preemptable slots to be used simultaneously.
if ! scontrol update JobId="$array" ArrayTaskThrottle="$((normal_slots+preemptable_slots))"; then
    log "Could not update shared array throttle; will continue checking the queue."
fi

while true; do
    if ! queue=$(squeue --me -r -h -o '%i|%P|%T|%r'); then
        log "Queue query failed; retrying."
        sleep "$poll_seconds"
        continue
    fi

    # Count the user's occupied and schedulable normal GPU slots, irrespective of
    # which analysis owns them. Dependencies and held jobs cannot fill a slot.
    # Only pending candidates in the specified ablation array are ever moved.
    status=$(awk -F'|' -v array="$array" -v slots="$normal_slots" '
        function eligible(reason) {
            return reason ~ /^(Priority|Resources|JobArrayTaskLimit|None|QOS|Assoc|Max)/
        }
        {
            for (i=1; i<=NF; i++) gsub(/^[[:space:]]+|[[:space:]]+$/, "", $i)
            id=$1; partition=$2; state=$3; reason=$4
            gsub(/[()]/, "", reason)
            watched_job=(id == array || id ~ ("^" array "_[0-9]+$"))
            if (watched_job) watched++
            if (partition == "mit_normal_gpu" &&
                (state ~ /^(RUNNING|CONFIGURING|COMPLETING|SUSPENDED)$/ ||
                 (state == "PENDING" && eligible(reason)))) normal++
            if (watched_job && partition == "mit_preemptable" &&
                state == "PENDING" && eligible(reason)) candidate[++pending]=id
        }
        END {
            needed=slots-normal
            for (i=1; i<=pending && i<=needed; i++)
                ids=ids (ids ? "," : "") candidate[i]
            printf "%d|%d|%d|%s\n", watched, normal, pending, ids
        }
    ' <<< "$queue")
    IFS='|' read -r watched normal pending promote <<< "$status"

    if (( watched == 0 )); then
        log "No remaining tasks from array $array; monitor finished."
        break
    fi
    if [[ -n "$promote" ]]; then
        log "Normal occupied/eligible=$normal; preemptable pending=$pending; moving $promote"
        if scontrol update JobId="$promote" Partition=mit_normal_gpu TimeLimit="$walltime"; then
            log "Moved $promote to mit_normal_gpu."
        else
            log "Partition update failed; will check again after the polling interval."
        fi
    else
        log "Normal occupied/eligible=$normal; preemptable pending=$pending; no move needed."
    fi
    sleep "$poll_seconds"
done

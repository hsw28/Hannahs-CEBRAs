#!/bin/bash
set -euo pipefail

array="${1:?Usage: fill_quest_buyin.sh ARRAY_ID [SLOTS]}"
slots="${2:-2}"
[[ "$array" =~ ^[0-9]+$ && "$slots" =~ ^[1-9][0-9]*$ ]] || exit 2
state_dir="$HOME/.cache/quest-grid-buyin"
mkdir -p "$state_dir"
exec 9>"$state_dir/$array.lock"
flock -n 9 || { echo "Monitor already running for $array"; exit 1; }

while true; do
    if ! queue=$(squeue --me -r -h -o '%i|%P|%T'); then
        echo "$(date) squeue failed; retrying"
        sleep 60
        continue
    fi
    assigned=0
    found=0
    candidates=()
    while IFS='|' read -r id partition state; do
        [[ -n "$id" ]] || continue
        # Count other running buy-in jobs against the two available slots.
        if [[ "$partition" == b1227 && "$state" != PENDING ]]; then
            assigned=$((assigned + 1))
        fi
        [[ "$id" == "${array}_"* ]] || continue
        found=$((found + 1))
        if [[ "$partition" == b1227 && "$state" == PENDING ]]; then
            assigned=$((assigned + 1))
        elif [[ "$partition" == gengpu && "$state" == PENDING ]]; then
            candidates+=("$id")
        fi
    done <<< "$queue"
    if (( found == 0 )); then
        echo "$(date) Array $array has no active or pending tasks; stopping."
        break
    fi
    echo "$(date) b1227 running/assigned=$assigned; eligible gengpu tasks=${#candidates[@]}"
    for id in "${candidates[@]}"; do
        (( assigned < slots )) || break
        # Recheck immediately before updating a pending task.
        current=$(squeue -r -h -j "$id" -o '%P|%T' 2>/dev/null || true)
        [[ "$current" == 'gengpu|PENDING' ]] || continue
        if scontrol update JobId="$id" Account=b1227 QOS=buyin Partition=b1227; then
            echo "$(date) Moved $id to b1227"
            assigned=$((assigned + 1))
        else
            echo "$(date) Could not move $id"
        fi
    done
    sleep 60
done

#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
exec 9>logs/fill.lock
flock -n 9 || exit 1
normal=$1
spare=$2
while true; do
  if ! q=$(squeue --me -r -h -o '%i %P %T'); then sleep 60; continue; fi
  occupied=0; waiting=0; active=0; first=0; candidates=()
  while read -r id part state; do
    if [[ "$part" == mit_normal_gpu ]]; then
      occupied=$((occupied+1))
      if [[ "$id" == "${normal}_"* ]]; then first=$((first+1)); fi
    elif [[ "$id" == "${spare}_"* && "$part" == mit_preemptable ]]; then
      if [[ "$state" == PENDING ]]; then candidates+=("$id"); waiting=$((waiting+1)); else active=$((active+1)); fi
    fi
  done <<< "$q"
  echo "$(date) normal queued or active=$occupied, preemptable pending=$waiting active=$active"
  if (( waiting+active==0 )); then break; fi
  if (( occupied<2 && waiting>0 )); then
    for id in "${candidates[@]}"; do
      if scontrol update JobId="$id" Partition=mit_normal_gpu; then
        echo "Returned $id to normal"; occupied=$((occupied+1))
      fi
      if (( occupied>=2 )); then break; fi
    done
  fi
  sleep 45
done

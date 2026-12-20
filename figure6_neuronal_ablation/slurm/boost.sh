#!/bin/bash
# One-time spillover of up to six pending tasks, then maintain a normal queue.
set -e
cd "$(dirname "$0")/.."
id=$(awk '$1=="Training"{print $2}' logs/pilot.ids | tail -1)
[[ "$id" =~ ^[0-9]+$ ]] || exit 2
exec 9>"logs/boost-$id.lock"
flock -n 9 || exit 1
first=1
while true; do
  if ! q=$(squeue --me -r -h -o '%i %P %T'); then sleep 30; continue; fi
  normal=(); spare=(); active=0; running=0
  while read -r job part state; do
    [[ "$job" =~ ^${id}_[0-9]+$ ]] || continue
    case "$part/$state" in
      mit_normal_gpu/PENDING) normal+=("$job");;
      mit_normal_gpu/*) active=$((active+1));;
      mit_preemptable/PENDING) spare+=("$job");;
      mit_preemptable/*) running=$((running+1));;
    esac
  done <<< "$q"
  echo "$(date) normal active=$active pending=${#normal[@]} preemptable active=$running pending=${#spare[@]}"
  if (( first && running == 0 && ${#spare[@]} == 0 )); then
    first=0
    moved=0
    for job in $(printf '%s\n' "${normal[@]}" | sort -t_ -k2,2nr); do
      (( moved < 6 && active+${#normal[@]}-moved > 4 )) || break
      if scontrol update JobId="$job" Partition=mit_preemptable; then
        echo "Moved $job to preemptable"; moved=$((moved+1))
      fi
    done
    if (( moved )); then
      scontrol update JobId="$id" ArrayTaskThrottle=$((2+moved)) || echo 'Throttle unchanged'
      sleep 30; continue
    fi
  fi
  first=0
  need=$((4-active-${#normal[@]}))
  for job in "${spare[@]}"; do
    (( need>0 )) || break
    if scontrol update JobId="$job" Partition=mit_normal_gpu; then
      echo "Returned $job to normal"; need=$((need-1))
    fi
  done
  if (( running==0 && ${#spare[@]}==0 )); then
    if (( active+${#normal[@]} )); then
      scontrol update JobId="$id" ArrayTaskThrottle=2 || { sleep 30; continue; }
    fi
    echo 'No preemptable tasks left'; exit 0
  fi
  sleep 30
done

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
batch=figure6_neuronal_ablation/slurm/centered_screen.sbatch
submit() {
    local name=$1 count=$2 partition=$3 gpu=$4 hours=$5
    shift 5
    echo "Submitting $name ($count workers)"
    sbatch --job-name="ctr-$name" --array="0-$((count-1))%$count" \
        --partition="$partition" --gres="gpu:$gpu:1" --time="$hours:00:00" \
        "$@" "$batch" "$site" "$hours" "$gpu"
}
site=${1:-}
if [[ ${2:-} == --fresh-250k ]]; then
    export CENTERED_FRESH_250K=1
elif [[ -n ${2:-} ]]; then
    echo 'Expected --fresh-250k' >&2; exit 2
fi
if [[ $site == quest-h100 ]]; then
    site=quest
    hroot="/projects/p32072/$USER/cebra_h100"
    [[ -x "$hroot/env/bin/python" ]] || { echo "Missing H100 Python" >&2; exit 1; }
    mkdir -p "$hroot"/{logs,tmp,cache}
    for group in 1 2; do
        submit "buyH$group" 2 b1227 h100 48 --account=b1227 --qos=buyin \
            --output="$hroot/logs/%x-%A_%a.log"
    done
    exit 0
fi
case "$site" in
    mit)
        submit normal 2 mit_normal_gpu l40s 6
        if (( ${PREEMPT_WORKERS:-6} > 0 )); then
            submit pre "${PREEMPT_WORKERS:-6}" mit_preemptable l40s 3
        fi ;;
    quest)
        if [[ ${CENTERED_FRESH_250K:-0} == 1 ]]; then
            bash figure6_neuronal_ablation/slurm/submit_centered_screen.sh quest-h100 --fresh-250k
        fi
        sinfo -p b1227 -N -o '%N %G' || true
        submit gen 8 gengpu a100 48 --account=p32072 --qos=normal
        submit buyA 2 b1227 a100 48 --account=b1227 --qos=buyin
        if [[ ${CENTERED_FRESH_250K:-0} != 1 ]]; then
            submit buyH 2 b1227 h100 48 --account=b1227 --qos=buyin
        fi ;;
    *) echo 'Expected mit, quest or quest-h100' >&2; exit 2 ;;
esac

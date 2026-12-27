#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
batch=figure6_neuronal_ablation/slurm/grid_forward_transfer_shared.sbatch
preempt_workers="${PREEMPT_WORKERS:-6}"
[[ "$preempt_workers" =~ ^[0-9]+$ ]] || { echo "Invalid PREEMPT_WORKERS"; exit 1; }

if [[ -n "${GRID_AFTEROK:-}" && ! "$GRID_AFTEROK" =~ ^[0-9]+(:[0-9]+)*$ ]]; then
    echo "GRID_AFTEROK must contain colon-separated Slurm job IDs without empty entries." >&2
    exit 1
fi

submit_profile() {
    local profile="$1" dependency="${2:-}" spare_id="" normal_id
    local -a dependencies=()
    if [[ -n "$dependency" ]]; then
        dependencies+=(--dependency="afterok:$dependency")
    fi
    if (( preempt_workers > 0 )); then
        spare_id=$(sbatch --parsable --partition=mit_preemptable \
            --array="0-$((preempt_workers - 1))%$preempt_workers" \
            --job-name="$profile-pre" --output="grid-${profile}-pre-%A_%a.log" \
            "${dependencies[@]}" "$batch" "$profile")
        spare_id="${spare_id%%;*}"
    fi
    if ! normal_id=$(GRID_PREEMPT_ARRAY_ID="$spare_id" sbatch --parsable --export=ALL \
        --partition=mit_normal_gpu --array=0-1%2 \
        --job-name="$profile-normal" --output="grid-${profile}-normal-%A_%a.log" \
        "${dependencies[@]}" "$batch" "$profile"); then
        if [[ -n "$spare_id" ]]; then scancel "$spare_id"; fi
        return 1
    fi
    printf '%s\n' "${normal_id%%;*}"
}

normal_0816=$(submit_profile rat0816_3d "${GRID_AFTEROK:-}")
normal_0314=$(submit_profile rat0314_3d "$normal_0816")
echo "rat0816 normal array: $normal_0816"
echo "rat0314 normal array: $normal_0314 (starts after rat0816 completes)"

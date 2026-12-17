#!/bin/bash
# Run from the repository root on the selected cluster.
set -euo pipefail
cluster=${1:?Specify orcd or quest}
data=${2:?Specify the absolute data_eyeblink directory}
out=${3:?Specify the absolute result directory}
limit=${4:-8}
secondary_limit=${5:-0}
primary=()
secondary=()
case "$cluster" in
    orcd)
        cpu=(--partition=mit_normal)
        primary=(--partition=mit_normal_gpu --time=06:00:00)
        secondary=(--partition="${SECONDARY_PARTITION:-mit_preemptable_gpu}")
        ;;
    quest)
        cpu=(--partition=normal --account="${PRIMARY_ACCOUNT:-p32472}")
        primary=(--partition=gengpu --account="${PRIMARY_ACCOUNT:-p32472}")
        secondary=(--partition="${SECONDARY_PARTITION:-b1227}"
                   --account="${SECONDARY_ACCOUNT:-b1227}")
        ;;
    *) echo "Unknown cluster $cluster" >&2; exit 2 ;;
esac
[[ "$out" = /* && "$data" = /* && "$limit" =~ ^[1-9][0-9]*$ &&
   "$secondary_limit" =~ ^(0|[1-9][0-9]*)$ ]] || {
    echo "Expected absolute paths and integer GPU limits" >&2
    exit 2
}
if [[ "$cluster" == orcd && -n "${PRIMARY_ACCOUNT:-}" ]]; then
    primary+=(--account="$PRIMARY_ACCOUNT")
    cpu+=(--account="$PRIMARY_ACCOUNT")
fi
if [[ "$cluster" == orcd && -n "${SECONDARY_ACCOUNT:-}" ]]; then
    secondary+=(--account="$SECONDARY_ACCOUNT")
fi
if [[ "${CONDA_DEFAULT_ENV:-}" != ratinabox ]] || ! command -v python >/dev/null; then
    if [[ "$cluster" == orcd ]]; then
        if ! command -v conda >/dev/null; then
            module load miniforge
        fi
    fi
    if ! command -v conda >/dev/null; then
        echo "Conda is unavailable. Load the cluster's Conda module and rerun." >&2
        exit 1
    fi
    # Conda activation hooks may expect unset shell variables.
    set +u
    eval "$(conda shell.bash hook)"
    conda activate ratinabox
    set -u
fi
if ! command -v python >/dev/null; then
    echo "Python is unavailable after activating ratinabox." >&2
    exit 1
fi
printf 'Preflight Python %s (%s)\n' "$(command -v python)" "${CONDA_DEFAULT_ENV:-unreported environment}"
if ! python -c 'import h5py'; then
    echo "The companion MAT files require h5py. In the ratinabox environment, run:" >&2
    echo "  conda install -n ratinabox --freeze-installed h5py" >&2
    exit 1
fi
base=ranked_neuronal_ablation
mkdir -p "$out/logs"
run_config="$out/config.json"
if [[ -f "$run_config" ]]; then
    cmp -s "$base/full.json" "$run_config" || {
        echo "Configuration changed. Use a new output directory or restore $run_config." >&2
        exit 2
    }
else
    cp "$base/full.json" "$run_config"
fi
args=(--data "$data" --out "$out" --config "$run_config")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$base/features.py" "${args[@]}"
rats=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["rats"]))' "$run_config")
count=$(python "$base/ablate.py" "${args[@]}" --activity --count)
submit_gpu() {
    local phase=$1 lane=$2 indices=$3 cap=$4 job
    local -a phase_args=()
    if [[ "$phase" == ablate ]]; then phase_args=(--activity); fi
    shift 4
    job=$(sbatch --parsable --array="$indices%$cap" \
        --output="$out/logs/$phase-$lane-%A_%a.log" "$@" \
        "$base/$cluster.sbatch" "$phase" "${args[@]}" ${phase_args[@]+"${phase_args[@]}"}) || return
    printf '%s %s %s\n' "$phase" "$lane" "$job" | tee -a "$out/job_ids.txt" >&2
    printf '%s' "${job%%;*}"
}

# Interleave the ablation indices across allocations so both receive a mix
# of animals and removal fractions in proportion to their slot counts.
lane_ranges() {
    local first=$1 width=$2 stride=$3 last delimiter=""
    while (( first < count )); do
        last=$((first+width-1))
        if (( last >= count )); then
            last=$((count-1))
        fi
        printf '%s%d-%d' "$delimiter" "$first" "$last"
        delimiter=,
        first=$((first+stride))
    done
}

if (( secondary_limit > 0 )); then
    # Keep at least one ranking task on each allocation.
    rank_cut=$(( rats-secondary_limit ))
    if (( rank_cut < limit )); then rank_cut=$limit; fi
    if (( rank_cut >= rats )); then rank_cut=$((rats-1)); fi
    rank1=$(submit_gpu rank primary "0-$((rank_cut-1))" "$limit" "${primary[@]}")
    rank2=$(submit_gpu rank secondary "$rank_cut-$((rats-1))" "$secondary_limit" "${secondary[@]}")
    ranking_dependency="$rank1:$rank2"
else
    ranking_dependency=$(submit_gpu rank primary "0-$((rats-1))" "$limit" "${primary[@]}")
fi

dependency=(--dependency="afterok:$ranking_dependency" --kill-on-invalid-dep=yes)
if (( secondary_limit > 0 )); then
    slots=$((limit+secondary_limit))
    ablate1=$(submit_gpu ablate primary "$(lane_ranges 0 "$limit" "$slots")" \
        "$limit" "${primary[@]}" "${dependency[@]}")
    ablate2=$(submit_gpu ablate secondary "$(lane_ranges "$limit" "$secondary_limit" "$slots")" \
        "$secondary_limit" "${secondary[@]}" "${dependency[@]}")
    ablation_dependency="$ablate1:$ablate2"
else
    ablation_dependency=$(submit_gpu ablate primary "0-$((count-1))" "$limit" \
        "${primary[@]}" "${dependency[@]}")
fi

report=$(sbatch --parsable "${cpu[@]}" --dependency="afterok:$ablation_dependency" \
    --kill-on-invalid-dep=yes --output="$out/logs/report-%j.log" "$base/report.sbatch" \
    "$cluster" "${args[@]}")
printf 'Analysis and figures %s\n' "$report" | tee -a "$out/job_ids.txt"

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
        primary=(--partition=mit_normal_gpu)
        rank_walltime=${RANK_WALLTIME:-01:00:00}
        ablation_walltime=${ABLATION_WALLTIME:-03:00:00}
        secondary=(--partition="${SECONDARY_PARTITION:-mit_preemptable}")
        ;;
    quest)
        cpu=(--partition=normal --account="${PRIMARY_ACCOUNT:-p32472}")
        primary=(--partition=gengpu --account="${PRIMARY_ACCOUNT:-p32472}")
        rank_walltime=${RANK_WALLTIME:-02:00:00}
        ablation_walltime=${ABLATION_WALLTIME:-06:00:00}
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
feature_source=()
companion="${COMPANION_MAT:-$data/tebc_paper_data3.mat}"
config_source=ranked_neuronal_ablation/full.json
verified="$data/ranked_ablation_cell_features.csv"
if [[ "${PROTOCOL:-}" == fig2 ]]; then
    config_source=ranked_neuronal_ablation/fig2.json
    verified="${FIG2_FEATURES:-$data/ranked_ablation_fig2_features.csv}"
fi
if [[ -z "${COMPANION_MAT:-}" && -f "$verified" ]]; then
    feature_source=(--verified-features "$verified")
elif [[ -f "$companion" ]]; then
    if ! python -c 'import h5py'; then
        echo "The companion MAT file requires h5py. Run:" >&2
        echo "  conda install -n ratinabox --freeze-installed h5py" >&2
        echo "Alternatively, copy the verified export to $verified." >&2
        exit 1
    fi
    feature_source=(--companion "$companion")
else
    echo "Missing companion MAT file: $companion" >&2
    echo "Set COMPANION_MAT to its path or copy the verified export to $verified." >&2
    exit 1
fi
base=ranked_neuronal_ablation
mkdir -p "$out/logs"
run_config="$out/config.json"
if [[ -f "$run_config" ]]; then
    cmp -s "$config_source" "$run_config" || {
        echo "Configuration changed. Use a new output directory or restore $run_config." >&2
        exit 2
    }
else
    cp "$config_source" "$run_config"
fi
args=(--data "$data" --out "$out" --config "$run_config")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$base/features.py" "${args[@]}" "${feature_source[@]}"
rats=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["rats"]))' "$run_config")
plan=$(mktemp "$out/ablation-plan.XXXXXX")
counts=$(python "$base/grouped_ablation.py" "${args[@]}" --plan "$plan" --make-plan \
    --primary-limit "$limit" --secondary-limit "$secondary_limit" \
    --group-size "${GROUP_SIZE:-10}")
read -r count primary_count secondary_count <<< "$counts"
printf 'Ablation conditions: %s; primary Slurm tasks: %s; secondary Slurm tasks: %s\n' \
    "$count" "$primary_count" "$secondary_count"
printf 'GPU wall times: ranking %s; grouped ablation %s\n' "$rank_walltime" "$ablation_walltime"
submit_gpu() {
    local phase=$1 lane=$2 indices=$3 cap=$4 job walltime=$rank_walltime
    local -a phase_args=()
    if [[ "$phase" == grouped_ablation ]]; then
        phase_args=(--plan "$plan")
        walltime=$ablation_walltime
    fi
    shift 4
    job=$(sbatch --parsable --array="$indices%$cap" --time="$walltime" \
        --output="$out/logs/$phase-$lane-%A_%a.log" "$@" \
        "$base/$cluster.sbatch" "$phase" "${args[@]}" ${phase_args[@]+"${phase_args[@]}"}) || return
    printf '%s %s %s\n' "$phase" "$lane" "$job" | tee -a "$out/job_ids.txt" >&2
    printf '%s' "${job%%;*}"
}

# Existing rankings can be reused after the original ranking jobs have finished.
if [[ "${RESUME_ABLATION:-0}" == 1 ]]; then
    python - "$run_config" "$out" <<'PY_CHECK'
import json
import sys
from pathlib import Path
cfg = json.load(open(sys.argv[1]))
out = Path(sys.argv[2])
for rat in cfg["rats"]:
    if not (out / rat / "ranking" / "ranking0.csv").is_file():
        sys.exit(f"Missing completed ranking for {rat}")
print("All ranking files present; resuming ablations.")
PY_CHECK
    dependency=()
else
    ranking_dependency=$(submit_gpu rank primary "0-$((rats-1))" "$limit" "${primary[@]}")
    dependency=(--dependency="afterok:$ranking_dependency" --kill-on-invalid-dep=yes)
fi

ablate1=$(submit_gpu grouped_ablation primary "0-$((primary_count-1))" \
    "$limit" "${primary[@]}" ${dependency[@]+"${dependency[@]}"})
if (( secondary_count > 0 )); then
    ablate2=$(submit_gpu grouped_ablation secondary \
        "$primary_count-$((primary_count+secondary_count-1))" \
        "$secondary_limit" "${secondary[@]}" ${dependency[@]+"${dependency[@]}"})
    ablation_dependency="$ablate1:$ablate2"
else
    ablation_dependency="$ablate1"
fi

report=$(sbatch --parsable "${cpu[@]}" --dependency="afterok:$ablation_dependency" \
    --kill-on-invalid-dep=yes --output="$out/logs/report-%j.log" "$base/report.sbatch" \
    "$cluster" "${args[@]}")
printf 'Analysis and figures %s\n' "$report" | tee -a "$out/job_ids.txt"

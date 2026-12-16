# Shared SLURM requeue handling for held-out position jobs.
# SLURM keeps the job ID when requeuing. Results live on shared storage.
position_resume_args=()
position_run_directory="$OUTPUT_DIR"
mkdir -p "$position_run_directory"
shopt -s nullglob
position_manifests=("$position_run_directory"/"${POSITION_ANIMAL}"_group*_dim*/manifest.json)
shopt -u nullglob
if (( ${#position_manifests[@]} )); then
    position_resume_args=(--resume-from auto --resume-search-root "$position_run_directory")
fi

position_child=""
position_requeue() {
    trap '' USR1
    echo "Time limit approaching. Stopping the current fit and requeuing ${SLURM_JOB_ID}."
    if [[ -n "$position_child" ]]; then
        kill "$position_child" 2>/dev/null || true
        wait "$position_child" 2>/dev/null || true
    fi
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}
trap position_requeue USR1

position_run_python() {
    python "$@" &
    position_child=$!
    local status=0
    wait "$position_child" || status=$?
    position_child=""
    return "$status"
}

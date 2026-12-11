#!/bin/bash
set -euo pipefail
REPO="$HOME/Programming/Hannahs-CEBRAs"
DATA="$HOME/Programming/data_eyeblink/rat${RAT_FOLDER}/cebra_variables"
# Keep the corrected randomized 50/50 results separate from older MIT runs,
# which used a chronological 75/25 split.
OUT="$DATA/consistency_heldout_MIT_CSUS${DIVISIONS}_random50"

for f in traceA1.mat traceAn.mat traceB1.mat traceB2.mat eyeblinkA1.mat eyeblinkAn.mat eyeblinkB1.mat eyeblinkB2.mat; do
    [[ -f "$DATA/$f" ]] || { echo "Missing input: $DATA/$f" >&2; exit 1; }
done

module purge
module load miniforge
source activate ratinabox
cd "$REPO"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "job=$SLURM_JOB_ID rat=$RAT_FOLDER set=$PARAM_SET divisions=$DIVISIONS data=$DATA started=$(date)"
srun python -u "$REPO/scripts/MIT_cond_consistencyAB_saved_script4_dims_heldout.py" \
  "$DATA/traceA1.mat" "$DATA/traceAn.mat" "$DATA/traceB1.mat" "$DATA/traceB2.mat" \
  "$DATA/eyeblinkA1.mat" "$DATA/eyeblinkAn.mat" "$DATA/eyeblinkB1.mat" "$DATA/eyeblinkB2.mat" \
  "$DIVISIONS" 0 --iterations 20 --parameter_set_name "$PARAM_SET" --output-dir "$OUT"
echo "finished=$(date)"

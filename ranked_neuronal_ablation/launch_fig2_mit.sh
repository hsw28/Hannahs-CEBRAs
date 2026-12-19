#!/bin/bash
# Run on the Mac. Upload an isolated code snapshot and submit once.
set -euo pipefail
cd "$(dirname "$0")/.."
base=ranked_neuronal_ablation
features=outputs/$base/ranked_ablation_fig2_features.csv
[[ $(wc -l < "$features") -eq 661 ]]
export COPYFILE_DISABLE=1
tar -czf - consistency.py cond_consistencyAB_saved4_dims_heldout.py \
  "$base"/*.py "$base"/*.sh "$base"/*.sbatch "$base"/fig2.json "$features" |
ssh hsw@orcd-login.mit.edu 'bash -lc '\'' 
set -eo pipefail
data="$HOME/Programming/data_eyeblink"
out="$data/ranked_ablation_fig2_orcd"
mkdir "$out"
mkdir "$out/code"
cd "$out/code"
tar -xzf -
export PROTOCOL=fig2 FIG2_FEATURES="$PWD/outputs/ranked_neuronal_ablation/ranked_ablation_fig2_features.csv"
bash ranked_neuronal_ablation/submit_full.sh orcd "$data" "$out" 2 6
array=$(awk "/^grouped_ablation secondary / {print \$3}" "$out/job_ids.txt" | cut -d";" -f1)
nohup bash ranked_neuronal_ablation/watch_mit_slots.sh "$array" > "$out/logs/slots.log" 2>&1 </dev/null &
echo "Output $out"
'\'''

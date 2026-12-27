#!/bin/bash
# Run from the repository on MIT. Inputs come from the completed task-only run.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source_run=${FIG6_SOURCE:-$HOME/Programming/figure6_task_only}
dest=${FIG6_3COORD_DIR:-$HOME/Programming/figure6_3coordinates}
for f in config.json manifests/full.csv removal_subsets/full.csv; do
    [[ -s "$source_run/$f" ]] || { echo "Missing $source_run/$f" >&2; exit 1; }
done
for rat in rat0222 rat0307 rat0313 rat0314 rat0816; do
    [[ -s "$source_run/results/$rat.npz" ]] || { echo "Missing input $rat.npz" >&2; exit 1; }
done
[[ ! -e "$dest" ]] || { echo "$dest already exists. Resume its jobs or choose a new directory." >&2; exit 1; }
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
cp -R "$repo/figure6_neuronal_ablation/scripts" "$repo/figure6_neuronal_ablation/slurm" "$dest/"
cp -R "$source_run/manifests" "$source_run/removal_subsets" "$dest/"
mkdir -p "$dest/statistics" "$dest/rankings"
# The task-only bundle contains frozen manifests and inputs. Rankings are
# optional for fitting and curve reports, but useful for additional panels.
if [[ -d "$source_run/statistics" ]]; then cp -R "$source_run/statistics/." "$dest/statistics/"; fi
if [[ -d "$source_run/rankings" ]]; then cp -R "$source_run/rankings/." "$dest/rankings/"; fi
cp "$source_run/config.json" "$dest/"
mkdir -p "$dest/results" "$dest/logs" "$dest/models" "$dest/figures"
for rat in rat0222 rat0307 rat0313 rat0314 rat0816; do
    cp "$source_run/results/$rat.npz" "$dest/results/"
done
cd "$dest"
export CEBRA_OUTPUT_COORDINATES=3
# The manifest has two session rows per pair and each array task handles 12 pairs.
rows=$(( $(wc -l < manifests/full.csv) - 1 ))
tasks=$(( (rows + 23) / 24 ))
(( tasks > 0 )) || { echo "Empty manifest" >&2; exit 1; }
normal_tasks=$(( tasks < 24 ? tasks : 24 ))
normal=$(sbatch --parsable --export=ALL --job-name=fig6-3coord --array="0-$((normal_tasks-1))%2" \
    --time=03:00:00 --output='logs/task-%A_%a.log' slurm/train.sbatch full 12)
normal=${normal%%;*}
echo "mit_normal_gpu $normal" > logs/task.ids
deps=$normal
if (( tasks > normal_tasks )); then
    spare=$(sbatch --parsable --export=ALL --job-name=fig6-3coord --partition=mit_preemptable \
        --array="$normal_tasks-$((tasks-1))%6" --time=03:00:00 \
        --output='logs/task-%A_%a.log' slurm/train.sbatch full 12)
    spare=${spare%%;*}
    echo "mit_preemptable $spare" >> logs/task.ids
    deps="$normal:$spare"
    nohup bash slurm/fill_normal.sh "$normal" "$spare" >logs/slots.log 2>&1 </dev/null &
fi
report=$(sbatch --parsable --export=ALL --dependency="afterok:$deps" --kill-on-invalid-dep=yes \
    --output='logs/report-%j.log' slurm/evaluate.sbatch full)
echo "report ${report%%;*}" >> logs/task.ids
cat logs/task.ids

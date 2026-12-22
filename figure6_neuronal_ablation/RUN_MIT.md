# Figure 6 • MIT ORCD pilot

From the Mac, upload the prepared archive once. It includes the rat 4 traces and registered trial arrays, so use the private MIT account. No public Git data commit is needed.

```bash
cd ~/Programming/Hannahs-CEBRAs/figure6_neuronal_ablation
scp fig6-pilot.tar.gz hsw@orcd-login.mit.edu:Programming/
```

On MIT, launch from a fresh directory. The subshell stops if the folder exists.

```bash
(
  set -e
  cd ~/Programming
  mkdir -m 700 figure6_pilot
  cd figure6_pilot
  tar -xzf ../fig6-pilot.tar.gz
  bash slurm/pilot.sh
)
squeue --me
```

Only the rat0314 pilot is submitted. Two normal GPUs at a time, 14 array tasks, seven model pairs per task, 90 minutes requested each. A dependent CPU job computes the pilot summary and plots. The estimates are based on the previous MIT fits. The three-iteration Mac test exercised both context modes with local CEBRA. Production MIT CEBRA 0.6.1 and its dataset interface still need verification. Check the first log for progress.

```bash
cd ~/Programming/figure6_pilot
cat logs/pilot.ids
find models -name done.json | wc -l
tail -n 15 logs/pilot-*.log
```

Expect 196 completion files. For interrupted jobs, wait until the previous array is inactive, review the failure logs, then use `RESUME=1 bash slurm/pilot.sh` from this directory. Verified checkpoints skip training. For a report-only retry use `sbatch --output=logs/report-%j.log slurm/evaluate.sbatch pilot`.

After the report finishes, retrieve results on the Mac.

```bash
cd ~/Programming/Hannahs-CEBRAs/figure6_neuronal_ablation
rsync -avP hsw@orcd-login.mit.edu:Programming/figure6_pilot/results/pilot/ results/pilot/
rsync -avP hsw@orcd-login.mit.edu:Programming/figure6_pilot/figures/ figures/
```

Regenerate plots with `python scripts/curves.py pilot`. For a workbook including pilot CSVs use `python scripts/workbook.py pilot` in an environment with openpyxl. Only the full data produce across-rat inference.

## Full analysis remains on hold

Review the pilot first. No full manifest or extra rat data are included in this archive. The full script deliberately accepts a bounded range only. Use the same model directory to reuse verified matches. The full plan uses 1,234 pairs. Determine bundling and array caps from the pilot before submitting further work. Evaluate completed full fits with `sbatch slurm/evaluate.sbatch full`. No automatic full submission occurs.

## Active five-rat run • task-only protocol

The new task-only plan supersedes the mixed-context full launch above. Run `bash launch_task_only.sh` locally from figure6_neuronal_ablation with the private figure6-task-only.tar.gz present. Regenerate that archive if necessary with `python3 scripts/task_bundle.py`. The mixed design remains available locally for sensitivity analyses. Continuous-context pilot fits are excluded from the primary schedule, all primary curves, and all primary comparisons. The underlying complete trial split, task-phase ranking and two-dimensional architecture stay fixed. The known boundary cue and the pilot reversal must accompany interpretation. Selection of the task-only protocol followed review of the rat 4 pilot. Report this as exploratory and examine robustness to excluding that animal.

The archive contains the task-only filtered manifests under the names full.csv. It creates a new MIT directory, ~/Programming/figure6_task_only. Training uses 93 array tasks over two lanes, 24 normal at concurrency 2 and 69 preemptable at concurrency 6. Pending work returns to normal as space opens, subject to scheduler limits. A 3-hour limit applies per task. The report depends on both arrays succeeding. Historical estimate ~79 additional GPU hours with verified pilot reuse. The old pilot stays untouched.

If the login shell cannot find sbatch, sign in normally, change to the new folder and run `bash slurm/task_only.sh` only after confirming logs/task.ids is absent or empty. Check `cat logs/task.ids`, `squeue --me`, `tail logs/slots.log`, and `find models -name done.json | wc -l`. The count includes imported checkpoints. Expect 2,228 and a completed report. For transfer from the Mac, run from the Figure 6 directory:

```bash
rsync -avP hsw@orcd-login.mit.edu:Programming/figure6_task_only/results/full/ results/full/
rsync -avP hsw@orcd-login.mit.edu:Programming/figure6_task_only/figures/ figures/
```

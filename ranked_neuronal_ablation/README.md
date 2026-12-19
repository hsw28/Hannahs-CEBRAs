# Ranked neuronal ablation

The rat0314 pilot uses two model seeds, three nested random orders, ten permutations per neuron per fold, and removal fractions 0%, 25%, 50%, and 75%. Ranking repeat 0 fixes the ablation order. A second independent five-fold partition and initialization sequence measures ranking reproducibility. The pilot launcher includes the highest non-task event-rate control. The activity-matched control is configured by `activity_matched_subsets`. It is disabled in the pilot and uses three nested orders per animal in the full run.

## Inputs and preflight

| Rat | Registered cells | Complete A(n) trials | Complete B(1) trials | A(n) place cells among registered |
|---|---:|---:|---:|---:|
| rat0222 | 108 | 50 | 50 | 34 |
| rat0307 | 30 | 50 | 50 | 1 |
| rat0313 | 67 | 50 | 50 | 19 |
| rat0314 | 263 | 50 | 49 | 12 |
| rat0816 | 192 | 49 | 49 | 33 |

- `d42.docx` in the manuscript revision directory identifies the Fig. 2 registered-cell and Fig. 3 geometry analyses. `cond_compare5.py` and `cond_compare_iterations5_dim_grid.py` use the Fig. 2 exports `traceAnB1_An.mat` and `traceAnB1_B1.mat`. The original registered row order is preserved through feature selection. Exact full-trace matching supplies unique 1-based session cell indices. The existing exports supply the registration criteria operationally. This audit did not reconstruct registration from the original images.
- `cond_consistencyAB_saved4_dims_heldout.py` and its Slurm driver supply the offset10 architecture, per-rat hyperparameters, complete 1–10 label-run rule, and existing 50/50 trial assignments with A(n) seed 1001 and B(1) seed 1002. The Fig. 2 decoder convention is `CSUS_score5.py`'s fixed 32-neighbor cosine classifier. The original Fig. 2 pipeline used 75/25 training and evaluated the full B(1) target session. Revised Fig. 3 used all cells for independently fitted sessions. Neither original output is a matched ablation baseline.
- `matlab/plot_figure3_heldout.m` computes the Spearman correlation of the ten upper-triangle Euclidean centroid distances. The ablation code implements its population-SD scaling with the five **training** centroids in each session so scale estimation is independent of evaluation. It records raw centroid distances and RMS within-epoch dispersion, plus the standardized distance vectors. The reference script also reproduces the legacy scaling from the saved held-out embeddings.
- Each complete trial contains ten imaging frames. CEBRA 0.4 normally allows a convolutional window to cross a concatenated trial boundary. The adapter edge-pads each trial independently during both training and inference, and excludes boundary differences from the time-delta sampler. The original input traces require no fitted normalization. These changes, the restricted Fig. 3 population, and the outer partition differences are relevant when comparing the regenerated 0% baseline to historical outputs.
- `tebc_paper_data3.mat` contains A(n) `Ca_traces`, `MI_noCSUS15`, `MI_noCSUS15_shuff`, `Ca_peaks`, `Ca_ts`, `CS_times`, and `mod`. Companion and Fig. 2 A(n) source matrices matched exactly for all five animals. Place-cell classification follows `epochModulation_venn.m`'s shuffle percentile >0.95 criterion. Saved legacy task-modulation p-values are descriptive only. Rates are calculated from event times using the companion `plotRateMaskSummary.m`'s CS-to-2-s task window, with all such windows excluded from non-task exposure and only training CS windows included in task exposure. These are session-average event rates in Hz, with no spatial or running-speed restriction. Task-window event rates cover the companion conditioning window, which is longer than the modeled ten-frame segment. Missing MI or shuffle thresholds remain missing.

## Attribution and independence

Local CEBRA is 0.4.0. The [attribution API](https://cebra.ai/docs/api/pytorch/attribution.html) arrived in 0.6.0 and attributes PyTorch model outputs to inputs. In principle a loadable legacy encoder can be studied with generic attribution tools as an independently trained network. Encoder-coordinate attribution is a different target from balanced decoding accuracy. An end-to-end gradient method would require a differentiable readout or surrogate for the existing cosine kNN, and would still need independent folds. The [Unified CEBRA preprint](https://infoscience.epfl.ch/entities/publication/143faf3a-db8a-44b2-a67e-ecd5577c0a9d/preprintdetails) uses a shared label to combine recordings at training and inference. Its pooled estimator does not carry over to the present fits. No saved checkpoint was verified to have the exact registered input order, trial-local convolution, and inner training trials needed to reuse it for ranking.

Ranking uses only A(n) outer training data. Each inner validation neuron is independently shifted by 1–9 frames within each trial, then scored through the fitted encoder and decoder. Negative scores are retained. The model is checkpointed before perturbation scoring, and results resume at fold boundaries. Random orders are nested and reused across model initialization seeds. Activity-matched orders preserve the number of removed neurons from each of five event-rate strata at every prefix. Evaluation reuses the A(n) model for decoding and geometry, within each seed and removal condition. B(1) training is used solely for the independent geometry model. Baseline fits are shared across all strategies.

## Pilot on ORCD or Quest

Run from the checkout root on the cluster with the existing `ratinabox` environment active. Both launchers use the same analysis. The ORCD template follows the repository's `mit_preemptable` and miniforge conventions. The Quest template follows the existing `gengpu` A100 job configuration.

```bash
DATA="$HOME/Programming/data_eyeblink"
OUT="$DATA/ranked_ablation_pilot_orcd"
bash ranked_neuronal_ablation/submit_pilot.sh orcd "$DATA" "$OUT"
```

The launcher submits the ranking job and a dependent 38-task ablation array. Pilot outputs include per-fit weights and embeddings, row-level permutation scores, ranking repeat agreement, session trial start frames and IDs, and the condition manifest. Re-submitting against the same output directory resumes completed folds and conditions. Use separate output directories for different configurations and clusters.

After the array completes:

```bash
python ranked_neuronal_ablation/analyze.py --data "$DATA" --out "$OUT" --activity
python ranked_neuronal_ablation/figures.py --out "$OUT"
python ranked_neuronal_ablation/reference.py --data "$DATA" --out "$OUT"
python ranked_neuronal_ablation/forecast.py --data "$DATA" --out "$OUT" --activity
```

Rat-level means average repetitions and seeds first. Curve areas are normalized by the shared range of nominal removal fractions. Rat-level paired t tests use Student-t confidence intervals and Holm correction by outcome across the three primary comparisons. The activity comparisons are secondary. An undefined geometry correlation is flagged and propagated to the corresponding animal curve area. With one rat, report descriptive effects only. `historical_rat0314.csv` contains available 2D Fig. 2 dimension-grid and Fig. 3 checkpoint references with source paths. Compare these descriptively alongside the pilot 0% rows in `manifest.csv`. The 100 local 2D decoding grid rows average 0.655 within A(n) and 0.355 for B(1) transfer. The 20 local Fig. 3 geometry checkpoint pairs average 0.873. The matched restricted-neuron baseline is generated afresh by the pilot.

Rat-level trajectories in the figures use a fixed palette (rat1/rat0222 blue, rat2/rat0307 orange, rat3/rat0313 yellow, rat4/rat0314 purple, rat5/rat0816 green). The rat-equal mean is black. Removal-strategy curves use their respective strategy colors. SVG labels are saved as editable text.

## Five-rat submission

Use one cluster for the complete run. The launcher activates `ratinabox` if needed, snapshots the configuration, verifies the companion inputs, submits the ranking array, and schedules the ablation array and CPU report job with success dependencies. The fourth and fifth arguments cap concurrent GPU tasks on the primary and secondary allocations. Omit the fifth argument for a single-allocation run. All ranking tasks run on the primary GPU allocation. With two allocations, the ranking array must finish before the two disjoint ablation arrays start. Each Slurm task processes at most ten conditions sequentially by default, reducing the number of submitted jobs to respect submission quotas. Set `GROUP_SIZE` to change this grouping. MIT wall-time defaults are one hour for ranking and three hours for grouped ablation, based on the observed approximately 20-minute ranking runs on MIT. Quest defaults are two and six hours respectively pending measured timing. Override these with `RANK_WALLTIME` and `ABLATION_WALLTIME` if necessary. The CPU report waits for both ablation arrays.

```bash
# MIT ORCD
module load miniforge
source activate ratinabox
cd "$HOME/Programming/Hannahs-CEBRAs"
DATA="$HOME/Programming/data_eyeblink"
bash ranked_neuronal_ablation/submit_full.sh orcd "$DATA" "$DATA/ranked_ablation_full_orcd" 2 6
```

```bash
# Northwestern Quest
eval "$(conda shell.bash hook)"
conda activate ratinabox
cd "$HOME/Programming/Hannahs-CEBRAs"
DATA="$HOME/Programming/data_eyeblink"
bash ranked_neuronal_ablation/submit_full.sh quest "$DATA" "$DATA/ranked_ablation_full_quest" 8 2
```

ORCD uses `mit_normal_gpu` and defaults the second allocation to `mit_preemptable`. Set `SECONDARY_ACCOUNT` to the Slurm account name if the second allocation requires an explicit account, and use `SECONDARY_PARTITION` if it uses a different GPU partition. Quest uses `gengpu` with `p32472` and `b1227` with `b1227`, based on the existing Fig. 3 and Fig. 4 scripts. Set `PRIMARY_ACCOUNT` if your regular billing account differs. The feature preflight reads MATLAB v7.3 companion data with `h5py`. If it is missing from the cluster environment, install it with `conda install -n ratinabox --freeze-installed h5py`. The output directory records job IDs and logs. Once prior jobs have ended, use the same launcher and output path to retry a failed run and reuse completed checkpoints. If all rankings are complete, run the launcher with `RESUME_ABLATION=1` to skip the ranking submission. If replacing already queued arrays, cancel only their pending tasks and the old report job. Existing running conditions can finish and will be protected by the per-condition locks. If `tebc_paper_data3.mat` is elsewhere, set `COMPANION_MAT` to its absolute path. The launcher prefers the verified `ranked_ablation_cell_features.csv` in the top-level `data_eyeblink` directory when available, so no h5py installation is needed in that case. Set `COMPANION_MAT` explicitly to use the original MAT source. The launcher checks the CSV against the A(n) registered traces, training trial frames, and original cell IDs in both sessions before importing it. Missing input exports or verification failures stop submission.

## Fig. 2 baseline protocol comparison

The original Fig. 2j across-environment mean is approximately 42.1% in the available Fig. 2 source audit. The transferred zero-removal ablation run averaged 24.9% under the different trial-local, two-dimensional, 50/50 protocol. The historical 2D grid values also exceed the new baseline in the two parameter-matched animals with available dimension grids. The ablation Results summary is provisional pending characterization of this discrepancy.

`baseline_bridge.py` runs six prespecified unablated protocols, two seeds per rat. It varies latent dimensionality, training fraction, and indexing independently and includes the historical Fig. 2 implementation as a descriptive benchmark. The controlled arms report identical held-out B(1) trials and a common A(n) test subset, as well as all B(1) trials. The historical arm reproduces the original chronological frame split and ordinary accuracy. These diagnostic results must not be used to select hyperparameters by their biological effect. The full bridge requires 60 A(n) fits with no ablations or independently fitted B(1) models.

On MIT, from the repository root:

```bash
DATA="$HOME/Programming/data_eyeblink"
OUT="$DATA/ranked_ablation_baseline_bridge"
mkdir -p "$OUT/logs"
sbatch --partition=mit_normal_gpu --time=02:00:00 --array=0-9%2 \
  --output="$OUT/logs/bridge-%A_%a.log" \
  ranked_neuronal_ablation/orcd.sbatch baseline_bridge \
  --data "$DATA" --out "$OUT" --config ranked_neuronal_ablation/full.json
```

After completion, activate the existing `ratinabox` environment and run:

```bash
python ranked_neuronal_ablation/baseline_bridge.py --data "$DATA" --out "$OUT" \
  --config ranked_neuronal_ablation/full.json --summarize
```

## MIT normal GPU slot monitor

For an active MIT preemptable ablation array, run the lightweight scheduler monitor with the array job ID. It checks the queue every 60 seconds and promotes eligible pending tasks to `mit_normal_gpu` whenever the user's normal GPU slots are unoccupied and no ready jobs are queued there. It preserves the original job IDs and the report dependencies. The combined array throttle allows up to two normal and six preemptable tasks, subject to the cluster's scheduling limits.

```bash
nohup bash ranked_neuronal_ablation/watch_mit_slots.sh PREEMPTABLE_ARRAY_JOB_ID \
  > "$OUT/logs/normal-slot-monitor.log" 2>&1 < /dev/null &
```

Replace `PREEMPTABLE_ARRAY_JOB_ID` with the numeric array ID. The monitor exits when the array leaves the queue. Resume it after a login-node restart if the array is still incomplete. A lock prevents duplicate monitors for the same array.

## Compute scale

The primary pilot has 64 ablation fits plus 10 ranking fits. The highest-rate control adds 12 fits, bringing the launched pilot design to 86 fits and 1.548 million training steps. Perturbation scoring reuses each fitted fold encoder and batches inference across permutations of one neuron. The five-rat design in `full.json` has 1,220 ablation fits and 25 ranking fits, or 52.29 million steps. The highest-rate arm adds 100 fits and 4.20 million steps. Three activity-matched orders add 300 fits and 12.60 million steps. The full launcher therefore submits five ranking tasks totaling 25 encoder fits, 810 ablation conditions totaling 1,620 encoder fits (82 Slurm tasks with the ORCD 2+6 slot allocation and the default group size), and one CPU report job. These counts use two model seeds. The smallest retained population at 90% removal is three cells for rat0307. The same maximum fraction is configured for all strategies.

The fit-only full-run estimate in GPU hours is 14.53 times the measured seconds per 1,000 training steps for the primary design, or 19.19 times with both activity arms. Add permutation time, startup and checkpoint overhead. `forecast.py` replaces that simple expression with a pilot-based projection of fit and perturbation time by rat. Compare `runtime.csv` with Slurm elapsed time and GPU model logs to distinguish fit duration from allocation time. 

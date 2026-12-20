# Figure 6 | Neuronal contributions to conserved task-related population geometry

**Status** • Five-rat validation and characterization complete. Rat 4 MIT pilot prepared, not submitted. No production ablation results for these rankings yet. See [MIT instructions](RUN_MIT.md), [review workbook](Figure6_local.xlsx) and [validation checks](statistics/validation.csv).

## Decision for the pilot

Use **shuffle-adjusted phase selectivity**. It directly measures reproducible differences among the five phase means after accounting for a within-trial shift null. It had the highest mean whole-order agreement with no full-training ties. Temporal covariance more often recovered the very top cells. It is sensitive to trace scale and reflects the entire 10-frame waveform, making it useful for sensitivity analysis. Neither ranking measures causal necessity. Keep single-frame decoding as an independent validation and report the historical CEBRA permutation ranking separately. No new ablation outcomes informed this decision.

| Training score | Mean independent Spearman ρ | Top 10% recovered | Top 25% recovered | Mean ρ with task rate | Cells sharing a score |
|---|---:|---:|---:|---:|---:|
| Single-cell decoder | .072 | 20.8% | 37.1% | .303 | 53.2% |
| Temporal Pearson r | .148 | 14.8% | 36.5% | −.161 | 24.0% |
| Adjusted phase selectivity | .174 | 31.5% | 44.7% | .311 | 0% |
| Temporal covariance | .124 | 40.9% | 48.3% | .331 | 0% |
| Independent random sets | 0 | 10.1% | 25.4% | — | — |

Equal animal weighting throughout. The average selectivity correlation was .174 (95% CI .079–.270). Top-decile recovery exceeded the exact chance expectation by 21.4 percentage points (95% CI 10.6–32.3). About two thirds of cells in one top decile missed the other. The ranking identifies a reproducible enrichment with considerable uncertainty in individual identities. See [all five animals](statistics/reliability.csv) and [uncertainty](statistics/reliability_group.csv).

Across rats, the average single-neuron decoder achieved 20.49% versus 20.00% after shifting. The improvement was 0.49 pp (95% CI 0.28–0.69). Among neurons selected by phase selectivity on half the training trials, mean decoder accuracy on the other half was 21.70% for the top decile, 20.02% for the middle and 20.37% for the bottom. Top minus bottom was 1.33 pp (95% CI 0.68–1.98, paired t(4) = 5.67, Holm p = .019 across the four candidate scores). Repeated splits are nested and do not increase biological n. The comparisons are exploratory, especially given method selection. No final outer trial entered this decision.

### Activity and space

- Decoder vs task event rate had Fisher-averaged ρ = .309. Decoder vs spatial MI fell from .307 to .071 after adjusting ranked task and non-task event rates. Selectivity vs MI similarly fell from .205 to −.031. These are associations with substantial shared variation. They cannot establish mediation.
- Among spatially classified cells, rat-mean place prevalence was 18.2% overall, 34.6% in the decoder top tenth and 38.8% in the selectivity top tenth. The latter averaged 20.6 pp over baseline, with a wide between-rat 95% CI of −5.7 to 46.9 pp. The within-rat random-label test gave Holm p = .0016, changing to .193 after restricting permutations within rate strata (expected 29.1%). These tests address the sampled cells conditional on the five rats. They differ from a paired rat-level test of generalization to other rats (unstratified p = .095). Use the eight-comparison corrections in sensitivity_group.csv, covering four metrics and two top fractions separately for each eligibility or activity specification. The broader enrichment tables use four subsets per score and feature.
- Mean decoder percentile was higher for place cells in all five rats. The paired difference was 13.2 percentile points (95% CI 2.1–24.2, unadjusted p = .030, Holm p = .266 across ten mean/median comparisons). Rat 2 has one classified place cell. Treat place enrichment as preliminary. The full plan flags poor matched non-place controls in rats 1 and 5. Do not label those comparisons well matched.
- Concentrated versus distributed support for conserved geometry remains unresolved. Test whether retraining after selective removal changes held-out geometry, check absolute centroid resolution, and compare the continuous-context control before interpreting preservation. Failure to reject a contrast cannot demonstrate equivalence.

## Data audit and scope

The local manuscript sources were manifold_paper1/revision/d42.docx and trace_vs_space_paper/d45_clean.docx under the Disterhoft manuscript folder. Implementation references include cond_compare_iterations5.py, hold_out.py, CSUS_score5.py, MIT_cond_consistencyAB_saved4_dims_heldout.py, its parameter launcher, matlab/plot_figure3_heldout.m, the archived ranked_neuronal_ablation scripts in Git, and trace_vs_space MIstats.m, run_MI_noCSUS_Shuffle.m, mutualinfo_openfield_shuff_noCSUS.m and epochModulation_venn.m. Existing data and code were left intact. The previous ablation scripts already appeared deleted in the working tree. Their indexed versions supplied the loader and historical methods.

| Rat | A(n) / B(1) neurons | Registered = eligible | Place / non-place / unknown | Complete trials A / B | Frames per phase A / B |
|---|---:|---:|---:|---:|---:|
| 0222 | 255 / 320 | 108 | 33 / 53 / 22 | 50 / 50 | 100 / 100 |
| 0307 | 287 / 248 | 30 | 1 / 29 / 0 | 50 / 50 | 100 / 100 |
| 0313 | 266 / 187 | 67 | 16 / 45 / 6 | 50 / 50 | 100 / 100 |
| 0314 | 910 / 828 | 263 | 11 / 246 / 6 | 50 / 49 | 100 / 98 |
| 0816 | 626 / 886 | 192 | 33 / 142 / 17 | 49 / 49 | 98 / 98 |

- Input is continuous registered calcium traces from traceAnB1_An/B1, verified by unique exact row matches to the corresponding original session traces. No task or spatial selection. The event measurements are separate. Zero-valued trace samples range from 1.75% to 18.6%, and zero event counts during training occurred for 85 of 660 cells. No full training trace was constant. See statistics/distribution.csv for sparse activity, below-chance values and ties.
- Retain complete runs labeled 1 through 10 at 7.5 Hz, two frames per CSUS5 phase. Use the same ordered split as revised Figure 3 with RandomState seeds 1001 and 1002. Floor half of trials for training, remaining 25 per session for evaluation. The previous Figure 2 75% chronological frame split crossed trial boundaries. Its rankings are ineligible. The older data_ablation folds match the training starts and registered cells. Their mean pairwise fold ρ ranged from .018 to .115. These are overlapping model-training folds and are excluded from independent half comparisons.
- Partition manifest and exported cell indices are one-based. NPZ array indices are zero-based except saved fit trial IDs and retained cells, which are one-based. A common training feature fingerprint verifies traces and frames. Frozen upstream extraction and registration operate at session scope. No extra normalization sees held-out trials. Independent classifier standardization uses only the fold's training samples. Ranking files contain only A(n) outer training traces. Whole-day annotations never determine the informativeness ordering.
- Phase and event definitions differ in duration. Decoding uses the original 10 frames. Task rates count companion peaks in the original 2 s window for training CS onsets. Non-task rates exclude all such windows. Peak counts by phase use nominal 2/7.5 s bins. Trace-to-CS timestamps were verified within 0.20 s. Active fraction refers to trials with at least one detected peak. Companion MI uses running ≥4 cm/s outside task windows, 2.5 cm bins and 500 shifts. Reuse MI_noCSUS15, MI_noCSUS15_shuff row 3 >.95 and row 4 running rate. MIstats masks ratemask=0. The manuscript describes no rate cutoff, so all-finite classification is a sensitivity analysis. Masked cells remain eligible for decoding and ablation. No claim that all masks indicate inadequate occupancy. MI correlations use finite MI values. Full-day modulation uses the saved numeric gate p≤.05 plus the companion z-score memberships. These annotations overlap the training trials and are descriptive only. The historical task_modulated_descriptive column used strict <.05. Use task_modulated for the companion comparison. Preferred CSUS5 bin uses the largest training trace mean. Examples use nearest decoder percentile, resolving equal distances by original row order. The same registered cells appear in both held-out sessions.

## Reproducibility

Run from this directory. DATA defaults to ~/Programming/data_eyeblink. Tested locally with the Mac CEBRA environment. The numerical code uses NumPy, SciPy, pandas, h5py, scikit-learn, Matplotlib and a C++14 compiler. The workbook exporter uses Python with openpyxl. Generated data are excluded from Git. Use the archive in the MIT instructions.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/audit.py
clang++ -std=c++14 -O3 -shared -fPIC -arch "$(python -c 'import platform; print(platform.machine())')" scripts/logit.cpp -o scripts/logit.so
python scripts/rank.py
python scripts/recheck.py
python scripts/summarize.py
python scripts/report_tables.py
python scripts/plan.py
python scripts/evaluate.py reference
python scripts/diagnostics.py
python scripts/plots.py
python scripts/test_pipeline.py
python scripts/workbook.py
bash bundle.sh
```

On Linux omit the -arch argument and its value. No CEBRA training is used for the above ranking analysis. The separate code test is `python scripts/train.py --device cpu --index 0 --smoke 3` followed by `python scripts/evaluate.py smoke`. Smoke outputs are isolated, excluded from the workbook and unsuitable for biological conclusions.

### Ranking details

1. Single-frame multinomial logistic regression, C=1, L2 on slopes, unpenalized intercepts. Every fold is exactly class-balanced by construction. A small Newton solver minimizes the same objective as balanced sklearn logistic regression, fixing the last intercept for identifiability. It standardizes each neuron's activity on training frames only. The first validation fold of each animal was checked against high-precision sklearn L-BFGS predictions for every neuron, allowing probability ties within 1e−5. Nonfinite input or nonconvergence stops processing. Constant predictors always choose one class and score .20. Below-chance scores are retained.
2. Shared five-fold splits, 20 repeats. rankings/rat*.npz contains fold IDs, out-of-fold predictions, scores, shifts-based controls and independent comparisons. Accuracy equals macro recall on complete trials. The shuffle benchmark averages 100 random within-trial rotations, each scored once by five-fold CV. Temporal reliability averages Fisher-z correlations of two mean-centered ten-frame profiles over 200 partitions. Correlations are clipped by 1e−7 before transformation. Zero-norm profiles are undefined and flagged. Undefined scores receive neutral zero only for ordering. Covariance is the mean product of centered profiles without variance normalization.
3. Selectivity is the equal-phase variance of the five means divided by total training variance, less its mean over 1,000 independently rotated trial sequences. Rotations 0–9 preserve within-trial activity and pair the randomization across neurons. The short window makes rotations discrete, introduces wraparound and may turn stereotyped decay into apparent tuning. The null tests phase locking under rotations. It cannot isolate stimulus causation.
4. For 100 disjoint random halves, recompute each score independently. One five-fold decoder repeat per half was used for speed. Repeating five times raised decoder ρ from .072 to .096 and top-decile recovery from 20.8% to 25.2%. The choice of selectivity remained justified. Generalization fits a fresh logistic classifier in one half and tests the other, swapping direction. Overlap is intersection divided by rounded subset size k. Jaccard divides by the union. Random overlap expectation is k/N. The hypergeometric draws are exact fixed-size random set intersections or conditional label shuffles (10,000 draws). Ties are randomized independently on each side. Full-score tie sensitivity uses 200 redraws. p-values in reliability_group.csv are descriptive tests against zero. Use validation_contrasts.csv for excess over chance, Holm correction within contrast across four scores. Activity_group reports tests on Fisher-z values and back-transformed fisher_r. Secondary correlations are descriptive.
5. All five rats are independent replicates. Figures use a common rat palette and black paired means. Numeric inputs are saved in rankings, statistics and manifests. Examples are anchored to CS onset at nominal sampling times. There is no interpolation of the original traces.

## Pilot and downstream decisions

All plans use two dimensions and the established offset10-model, 512 batch, 32 hidden units, time_delta and time offset 1. Per-rat learning rate, temperature, iterations, distance and temperature mode are in scripts/common.py and the manifests. Decoder is cosine 32-nearest neighbors. Train on retained A(n) only, test A(n) and B(1) without refitting, and independently fit B(1) for geometry. Normalize held-out centroid coordinates within each session with population SD, replacing a zero SD by one, following the Figure 3 MATLAB implementation. Save the ten distances, dispersion and separation. Constant vectors yield undefined correlations. The matched 2D historical rat 4 reference is ρ=.873 (SD .094, 20 runs). The earlier Figure 2 baseline used different partitions and dimensions. No archived model met all shared-identity, input, seed and partition requirements for reuse.

The primary pipeline concatenates complete trials within partitions as in Figure 3. Trial boundaries can supply timing cues. Previous independent feature checks found high decoding of shifted non-task trial boundaries from concatenated or padded data. The continuous control supplies actual frames −5 through +13 around each trial onset. Only positions 0–9 receive labels. The offset window at frame j is j−5 through j+4. No cross-partition context overlaps were found. Fit sampling and the native time-delta objective are unchanged. Both procedures run at baseline and 50% top/random removal. Physical ablations use the same registered rows in both sessions. No old result was substituted for a new fit.

Counts use round-half-up, and the optional 90% condition stays disabled (rat 2 would retain only 3 cells). Top, bottom, high-rate and random orders are nested. Activity controls use per-fraction tied-rate quintiles and local random rate-neighbor draws. Of 240 candidates, distinct alternatives with low Wasserstein mismatch are sampled with preference for absolute mean differences ≤0.10 population SD and overlap <90%. SMD >0.20, high overlap or limited alternatives are flagged. Matched non-place controls use minimum-cost assignment with random jitter, excluding unknowns. Histories of model loss, hashes, elapsed time, IDs, trials and checkpoints are saved per model. Pair keys deduplicate identical retained sets and seeds. Pilot costs are estimated from prior per-animal MIT times, with uncertainty from hardware, context handling, queue delays and retries. Pilot 196 fits ≈3.81 GPU hours, full 2,468 fits ≈88.69 GPU hours before any pilot reuse. The five-rat plan remains provisional.

After fitting, animal estimates average seeds then subset replicates. Paired AUC uses actual removed fractions, common finite support, trapezoidal integration and normalization by the covered range. Check excluded fractions before interpretation. The primary Holm family is top-first versus random and versus rate-matched across three outcomes. Secondary AUC and targeted comparisons share a separate family. Early effects are descriptive. Report absolute differences in percentage points for accuracy and Spearman units for geometry. Inspect pilot optimization, geometry collapse indicators, controls, and seed variation before considering a larger run. Pilot data alone cannot address population-level contrasts.

CURRENT REVISION: ANIMAL-LEVEL ANALYSIS
The revised plot and stats entry points replace the historical pair-level
t-tests described below. See README_ANIMAL_LEVEL.txt for current usage.
No significance brackets or pair-level p-values are produced. Diagonal
controls are always separate. Existing pairs can be reused, no rerun needed.

CURRENT STATISTICS (supersedes historical jackknife notes below)
Current default plot: one grouped graph with PCA, LDA, CEBRA on the x-axis
and An-An, An-B1, B1-B1 as three colored bars in each group. Mean +/- SEM;
paired method tests remain in the Command Window/returned stats table.
Grouped plot keeps nine bars but shows only THREE overall brackets:
PCA-LDA, LDA-CEBRA, PCA-CEBRA. Each test averages the three session
comparisons equally within each ordered rat pair first. Returned stats
contains these three pooled paired tests. Black brackets join method-group
centers. * p<0.05, ** p<0.01, *** p<0.001; unadjusted two-sided tests.
  [stats,barSummary] = plot_fig4_embedding_bars(pairs,'grouped',false);
Use true to include same-rat diagonals. Mode 'all' retains the older four
panels; other plotting modes remain available. Nothing is saved.

Diagonal toggle (third argument, logical true/false; default false):
  [stats,barSummary] = plot_fig4_embedding_bars(pairs,'all',true);
includes all 25 ordered pairs, including 5 same-rat controls, in each panel
and test (df=24). Use false for 20 cross-rat pairs (df=19). This applies
consistently to the pooled summary and separate panels. The figure title and
returned tables identify the setting. Including diagonals combines within-
and cross-animal decoding; same-session diagonal controls have fewer decoder
training trials in this pipeline. Missing diagonal rows produce an error.
No decoding rerun or file saving is needed. The toggle has not been executed.

Per user request, all active statistics use ordinary paired two-sided t-tests
across ordered off-diagonal rat pairs. Error bars are mean +/- SEM across
those pairs. Plot brackets use unadjusted p-values, as in the current Fig. 4:
* p<0.05, ** p<0.01, *** p<0.001; n.s. otherwise.
No jackknife calculations or Holm adjustment are performed.
Pooled mode averages An-An, An-B1 and B1-B1 within each ordered pair before
computing tests and error bars: 20 paired observations, df=19 for five rats.
The shared-animal dependence remains a limitation of independent-pair inference.

Run with the existing pairs table (no rerun, no saving):
  [stats,barSummary] = plot_fig4_embedding_bars(pairs);
Default display: four panels in a 2-by-2 grid, ordered A(n)->A(n),
A(n)->B(1), B(1)->B(1), then pooled summary, with common y-axis limits.
The returned stats table includes all 12 unadjusted paired comparisons.
The summary averages sessions within each ordered pair, not across 60
independent observations. For only the summary panel, use mode 'pooled'.
Separate panels:
  [stats,barSummary] = plot_fig4_embedding_bars(pairs,'separate');
Statistics only:
  stats = fig4_paired_stats(pairs,'pooled');
fig4_embedding_stats now delegates to paired t-tests as well and returns one
output (stats). No leaveOneRatOut output is produced. Requires Statistics
and Machine Learning Toolbox for ttest. Updated analysis has not been run.

HISTORICAL IMPLEMENTATION NOTES (statistical instructions replaced above)

Fig. 4 PCA / regularized LDA / CEBRA comparison (MATLAB)

Purpose: compare PCA, regularized LDA and saved CEBRA under identical labeled
alignment and decoding splits. This is task-informed transfer, not transfer
into an unlabeled target animal. This initial implementation covers panel f;
it does not reproduce CEBRA consistency scores or train CEBRA in MATLAB.

Call:
  [results,pairs] = fig4_pca_compare(recordings,jobs,outputDir,C,ldaShrinkage);
  % Optional: C defaults to 1; ldaShrinkage defaults to 0.1.
  % The supplied driver sets C=0.1 to match the original Fig. 4 analysis.

Each recordings(i) is one recording, embedding dimension, and CEBRA model run:
  rat              string, e.g. "rat0222"
  session          string, e.g. "A(n)" or "B(1)"
  X                samples x neurons, EXACT neural input preprocessing/order
  Z                samples x dimensions, saved CEBRA embedding for those rows
  y                samples x 1 numeric epoch labels (e.g. five CSUS5 bins)
  trialId          samples x 1 numeric trial identifiers
  embeddingFitIdx  1-based row indices used to fit that CEBRA model

PCA is fitted on embeddingFitIdx using centered, unscaled neural features.
LDA uses the same fitting rows AND their task-epoch labels. It constructs
three Fisher discriminant coordinates, not classifier predictions; these
coordinates go through the same alignment and logistic decoder as PCA/CEBRA.
Within-class covariance is regularized as:
  (1-alpha)*Sw + alpha*trace(Sw)/nNeurons * identity
with alpha=0.1 fixed in advance. No decoding-result-based tuning is performed.
Between-class scatter is weighted by fitting class counts. A Cholesky
whitening and SVD produce the leading discriminant directions; at most
nClasses-1 are possible. Constant/insufficient-rank inputs fail explicitly.
LDA loadings, means, fitting indices, eigenvalues and shrinkage are saved
in analysis.mat (ldaModels). Only core MATLAB is needed for the embedding;
the common logistic decoder still requires Optimization Toolbox.
Do not substitute all rows unless the corresponding CEBRA fit used all rows.
For embeddings trained jointly on other data, supply the complete matching
fit data and row mapping before using this interface. Rows must be finite;
filter all arrays with the same mask before building the split indices.
CSUS_id is NOT a trial-ID array: its rows contain epoch labels and timestamps.
The supplied NPZ trial groups are checked against contiguous ten-frame epoch
sequences in the original exports and against the workspace CS onset times.
One rat0314 B1 block fails the onset-time check; its csTrialId is -1, and its
original saved trial group and labels remain unchanged for this reanalysis.
This baseline uses individual frames; it does not recreate offset10 windows.

Each jobs(j) explicitly describes one ordered comparison, model run and split:
  source, target               indices into recordings
  sourceAlign, targetAlign     row indices for labeled centroid alignment
  sourceDecode                source decoder-training row indices
  targetTest                  target evaluation row indices
  run, split                  numeric identifiers

Repeat jobs for A(n)->A(n), A(n)->B(1), B(1)->B(1), and each ordered rat pair.
Use identical jobs for all three methods: the function evaluates all in one pass.
For a same-recording diagonal, use three disjoint trial subsets (alignment,
decoder training, evaluation). Do not copy the original independent source
and target split procedure onto a diagonal: that can overlap training/test.
For same-animal different-session controls, recordings must be distinct.

The code uses population-SD coordinate normalization on alignment rows,
mean labeled centroids, centered orthogonal Procrustes allowing reflections
but no scaling, and balanced multinomial logistic regression (C=1 default).
This follows the default Python decoder's mathematical objective, using
MATLAB fminunc rather than sklearn's optimizer. Before LDA was added, ten
sampled decoder accuracies (five jobs, PCA/CEBRA) were checked against sklearn;
all matched exactly. The LDA extension has NOT been executed, per user request.
All ten averaged embedding arrays were independently checked against SciPy
orthogonal alignment. Nondefault original options require explicit adaptation.
Optimization Toolbox is required. PCA uses MATLAB SVD.

Outputs retain trial splits, rank diagnostics, and whether target evaluation
trials participated in embedding fitting. Five centered centroids constrain
at most four dimensions. Higher-dimensional alignments are underdetermined.
Results are averaged across splits within runs, then across runs per ordered
pair; paired differences are in percentage points. No independent-pair t-test
is performed: pairs share animals. The added fig4_embedding_stats instead uses
a delete-one-rat jackknife, removing a rat in both training and testing roles.
Its SE uses (n-1)/n times the sum of squared centered leave-one-rat-out means.
Two-sided p-values use an approximate t distribution with n-1 degrees of
freedom. This is small-cohort, exploratory inference, not an exact test.
Holm correction covers all nine tests: CEBRA-PCA, CEBRA-LDA and LDA-PCA in
each of An-An, An-B1 and B1-B1. Confidence intervals are unadjusted pointwise
95% intervals. Undefined zero-SE cases return NaN rather than significance.
Requires Statistics and Machine Learning Toolbox for tcdf and tinv.
The variance formula follows https://www.stata.com/manuals/rjackknife.pdf.
No claim of equivalence follows from a
nonsignificant difference. Save input recordings separately for provenance.

Audit findings from cross_rat_latent_decoder.py:
- The code permits sample splits if trial IDs are absent.
- Normalization and labeled alignment use alignment samples.
- Embeddings are loaded, so their training exposure cannot be established
  from decoder code alone.
- Source/test splits are independent, including when the same recording is
  supplied twice. Verify original diagonal results for overlapping trials.
- The original shuffled-decoder control leaves supervised representations
  and labeled alignment intact. It does not isolate their contribution.

The original embeddings and neural input exports were located in
/Users/Hannah/Programming/data_eyeblink. prepare_fig4_inputs.py transfers NPZ
arrays to MAT files and audits the original neural exports against the dated
rat structs in tebc_paper_data1.mat. This Python step is only file conversion
and input validation; PCA, LDA, run averaging, alignment, decoding, aggregation
and plotting are implemented in MATLAB.

The converted MAT inputs already exist; no Python step is needed to run now.
Run in MATLAB from any current folder:
  addpath('/Users/Hannah/Programming/Hannahs-CEBRAs/matlab/fig4_pca');
  [results,pairs] = run_fig4_pca_matlab;

To add statistics to pairs already in your MATLAB workspace, without
rerunning decoding or changing the figure:
  [stats,leaveOneRatOut] = fig4_embedding_stats(pairs);
New full runs print the tests automatically and optionally return them:
  [results,pairs,stats] = run_fig4_pca_matlab;
No files are saved. The statistical extension has not been run by the agent.

Bar graphs (no decoding rerun, no saving):
  [stats,barSummary] = plot_fig4_embedding_bars(pairs);
Session columns may contain An/B1, A(n)/B(1), or numeric/string 0/1
(0=An, 1=B1). Labels are normalized internally without changing accuracies
or modifying the input table in the caller's workspace.
This is now the full driver's default display. It averages An-An, An-B1,
and B1-B1 equally within each ordered rat pair, then plots three method bars.
Each heatmap has 25 cells, but 5 are same-rat diagonal controls: only the
20 cross-rat cells enter these bars/tests. Pooling gives 20 matched pair
averages, NOT 60 independent observations and NOT 25 cross-rat observations.
Error bars are delete-one-animal jackknife SE, not SEM over 20 independent
pairs. Brackets show approximate jackknife Holm-adjusted p-values.
  [stats,barSummary] = plot_fig4_embedding_bars(pairs,'separate');
shows a separate panel for each session comparison instead.

Statistics now also print PairT, PairDF, PairPUnadjusted and PairPHolm:
these are ordinary paired two-sided t-tests on the 20 pair differences,
matching the original pair-level testing style. They assume independent
pair differences despite the shared animals, so are supplementary only.
Jackknife columns remain ApproxT, DF, PApproxTwoSided and PHolm.
Pooled mode has three Holm comparisons; separate mode has nine. These are
alternative exploratory summaries, not a way to choose a significant result.
Pooling after inspecting the session-specific tests must be disclosed as
exploratory. Pooling changes the estimand to an equal session-average effect;
it cannot establish that an advantage holds in every session comparison.
No new bar graph or statistical extension was executed by the agent.

Inputs default: outputs/fig4_pca_matlab (relative to the repository).
The earlier PCA/CEBRA outputs in matched_trial_reanalysis are preserved.
The driver displays the figure without saving files or creating an output
folder. Results and pairs are returned in memory; the comparison summary is
printed in the Command Window. The lower-level fig4_pca_compare function can
still save files when explicitly given a nonempty outputDir; the driver
passes [] to disable saving. To change splits or fixed regularization:
  inputDir='/Users/Hannah/Programming/Hannahs-CEBRAs/outputs/fig4_pca_matlab';
  [results,pairs]=run_fig4_pca_matlab(inputDir,20,0.1);
The driver matches the original 3D, C=0.1, aligned-average representation
(20 CEBRA runs). It uses 20 newly saved trial splits, seed 20261202, shared
across methods and ordered pairs. Each recording assigns approximately half
of its trials to calibration and half to decoding. For same-session diagonal
controls, the decoding half is further split into decoder train and test
trials, so these controls have fewer decoder training trials. They are not
included in the off-diagonal comparison plot or its descriptive means.
The original split row indices were not saved in the result CSVs. This is a
matched reanalysis, not an exact reproduction of the original figure.

CEBRA was fitted on all retained task samples and labels. LDA uses those same
samples and labels; PCA uses those samples without labels. Evaluation trials
are held out from task-centroid
alignment and decoder fitting, NOT from embedding fitting or CEBRA run
averaging/reference selection. It is not an end-to-end holdout experiment.

The original caption matches logreg_c01 (sample-level split fallback).
The existing logreg_c01_trial_ids result is a separate trial-level analysis.
Our new common trial partitions differ from both original split sets.

Resolved dates (A(n), B(1)); explicit B1 and recorded-session offsets agree:
  rat0222  2023_05_09  2023_05_11
  rat0307  2023_06_05  2023_06_08
  rat0313  2023_05_31  2023_06_02
  rat0314  2023_05_22  2023_05_24
  rat0816  2022_11_08  2022_11_10

Input caveats: rat0314's original exported labels differ from the large
workspace's labels in both sessions (492 and 168 frame labels respectively).
One retained B1 epoch start differs by 14.18 seconds from its nearest CS onset.
Original exported labels are preserved, not repaired. rat0816 has nine leading
partial-trial frames removed in both sessions, matching the training code.
See input_audit.csv and saved frameIdx/timestamps for review. These differences
should be resolved before interpreting the result as a final biological claim.

Suggested interpretation: 'Cross-animal task-epoch decoding was evaluated
after task-informed alignment using labeled calibration trials from both
animals. PCA provides an unsupervised linear baseline and regularized LDA a
supervised linear baseline under the same alignment information. This tests
the additional performance of CEBRA over these baselines, not direct transfer
without target labels or specificity
beyond every possible common-timeline explanation.'

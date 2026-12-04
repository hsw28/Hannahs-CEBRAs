PCA / LDA / CEBRA: animal-level revision

Use the existing pairs table; no decoding rerun is necessary:
  [effects,animals,leaveOneOut,figs] = plot_fig4_embedding_animals(pairs);

Show same-rat controls in a separate third figure:
  [effects,animals,leaveOneOut,figs] = plot_fig4_embedding_animals(pairs,true);

Only the pooled comparison:
  [effects,animals,leaveOneOut,figs] = plot_fig4_embedding_animals(pairs,false,'pooled');

Statistics/tables without figures:
  [effects,animals,leaveOneOut,diagonals] = fig4_embedding_stats(pairs);

All calls return values in memory and write no files. The updated code has
not been executed, in keeping with the user's request to run MATLAB themselves.
It requires Statistics and Machine Learning Toolbox for tinv.

Input
Use the ordered-pair table returned by the original comparison pipeline,
already averaged across trial splits/runs. Do not pass per-split rows.
An/B1 and numeric/string 0/1 labels are normalized. Every session comparison
must contain each of the 20 cross-rat pairs exactly once. If diagonal controls
are requested, all five must exist for each session comparison.

Accuracy figure
Four panels: An-An, An-B1, B1-B1, equal-weight pooled summary. Every colored
line represents one test animal. Its point for each method averages accuracy
over the other four source animals. Black diamonds show the five-animal mean.
No SEM or p-values are computed by treating these target averages as
independent: their training animals overlap. These points are descriptive.

Effect figure
Three method differences per panel: CEBRA-PCA, CEBRA-LDA, LDA-PCA. Black
diamonds show the full mean paired difference in percentage points. For each
animal, remove all pairs containing that animal as source OR target and
recompute the difference using the remaining 12 ordered pairs. Colored dots
show the five resulting estimates; colors correspond to the omitted animal
in the accuracy figure. The jackknife standard error is:
  sqrt((n-1)/n * sum((leaveOut - mean(leaveOut)).^2))
The approximate 95% interval is fullEffect +/- tinv(.975,n-1)*SE, df=4 for
five animals. The full mean equals the jackknife bias-corrected estimate on
this complete balanced pair graph. Degenerate zero-SE intervals return NaN.
These are pointwise intervals, not simultaneous or multiplicity-adjusted.
No p-values, significance flags, or stars are reported.

Interpretation
Biological n=5, not 20 rat pairs or hundreds of fits/splits. Animal deletion
accounts for participation in both pair roles, but with only five animals
the uncertainty estimate and t approximation are fragile. Report effects,
intervals and sensitivity to animal removal; do not call this an exact test.
The method does not fix supervised evaluation-label exposure, establish
unlabeled transfer, or resolve the rat0314 input-label discrepancy.
The summary averages all three session comparisons equally WITHIN each pair
before deletion; it is exploratory and does not add independent replication.

Same-rat controls
Always excluded from cross-rat means/effects. Optional controls are displayed
separately; same-session diagonal controls have fewer decoder-training trials.

Compatibility
plot_fig4_embedding_bars now delegates to the revised animal-level plotting
function. Its third boolean now requests a SEPARATE control figure rather
than including diagonals in the analysis. The old grouped mode maps to the
four-panel animal display. Full run_fig4_pca_matlab calls also use the revised
display. fig4_paired_stats remains a marked LEGACY function for provenance;
no current plotting/statistics entry point calls it.

Variance-method reference:
https://cameron.econ.ucdavis.edu/dyadic_cameron_miller_june2014.pdf

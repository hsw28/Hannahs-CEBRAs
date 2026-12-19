"""Aggregate repetitions within animals and test paired normalized curve areas."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from common import OUTCOMES, STRATEGIES, atomic_csv, config, options
from ablate import conditions


def test_effects(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    n = len(values)
    mean = values.mean() if n else np.nan
    row = dict(n=n, df=n-1 if n else np.nan, difference=mean,
               lower95=np.nan, upper95=np.nan, statistic=np.nan, p=np.nan)
    if n > 1:
        sem = values.std(ddof=1)/np.sqrt(n)
        halfwidth = t.ppf(.975, n-1)*sem
        statistic = mean/sem if sem else (np.copysign(np.inf, mean) if mean else 0.)
        row.update(lower95=mean-halfwidth, upper95=mean+halfwidth,
                   statistic=statistic, p=2*t.sf(abs(statistic), n-1))
    return row


def holm(table, group):
    table["p_holm"] = np.nan
    for _, part in table.groupby(group):
        p = part.p.dropna().sort_values()
        if len(p):
            table.loc[p.index, "p_holm"] = np.minimum(
                1, np.maximum.accumulate(p.to_numpy()*(len(part)-np.arange(len(p)))))
    return table


def phenotype(out, rats):
    joined = []
    animal = []
    for rat in rats:
        directory = out / rat
        feature_path = directory / "cell_features.csv"
        if not feature_path.exists():
            continue
        frame = pd.read_csv(feature_path).merge(pd.read_csv(directory/"ranking"/"ranking0.csv"),
                                                on=["registered_row", "an_cell"], validate="one_to_one")
        if len(frame) != len(pd.read_csv(feature_path)):
            raise ValueError(f"Missing feature joins for {rat}")
        joined.append(frame)
        pc = frame[frame.place_cell == 1]
        npcs = frame[frame.place_cell == 0]
        prevalence = frame.place_cell.mean()
        row = dict(rat=rat, place_n=len(pc), nonplace_n=len(npcs), place_prevalence=prevalence,
                   place_mean=pc.percentile.mean(), place_median=pc.percentile.median(),
                   nonplace_mean=npcs.percentile.mean(), nonplace_median=npcs.percentile.median())
        row["place_minus_nonplace"] = row["place_mean"]-row["nonplace_mean"]
        for percentage in (10, 25):
            top = frame.nsmallest(int(np.ceil(len(frame)*percentage/100)), "rank")
            fraction = top.place_cell.mean()
            row[f"top{percentage}_place_fraction"] = fraction
            row[f"top{percentage}_enrichment"] = fraction/prevalence if prevalence > 0 else np.nan
            row[f"top{percentage}_excess"] = fraction-prevalence
        for measure in ("task_hz", "non_task_hz", "spatial_mi"):
            valid = frame[["importance", measure]].dropna()
            row[f"rho_{measure}"] = (spearmanr(valid.importance, valid[measure])[0]
                                     if len(valid) > 1 and valid.nunique().min() > 1 else np.nan)
        animal.append(row)
    if animal:
        atomic_csv(pd.concat(joined, ignore_index=True), out/"cell_importance_features.csv")
        table = pd.DataFrame(animal)
        atomic_csv(table, out/"animal_cell_summary.csv")
        fields = ["place_minus_nonplace", "top10_excess", "top25_excess",
                  "rho_task_hz", "rho_non_task_hz", "rho_spatial_mi"]
        inference = pd.DataFrame([dict(effect=name, family="phenotype", **test_effects(table[name]))
                                  for name in fields])
        atomic_csv(holm(inference, "family"), out/"phenotype_tests.csv")


def summarize(args):
    cfg = config(args)
    expected = list(conditions(cfg, args.activity))
    paths = [args.out/"conditions"/f"{i:04d}"/"result.csv" for i in range(len(expected))]
    missing = [path.parent.name for path in paths if not path.exists()]
    if missing:
        raise ValueError(f"Missing conditions: {', '.join(missing)}")
    manifest = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    if "protocol" in manifest:
        if not args.fig2 or not manifest.protocol.eq("fig2").all():
            raise ValueError("Mixed or incorrect decoding protocols")
    elif args.fig2:
        raise ValueError("Missing Figure 2 protocol metadata")
    actual = list(manifest[["rat", "seed_index", "fraction", "strategy", "repetition"]]
                  .itertuples(index=False, name=None))
    if expected != actual:
        raise ValueError("Manifest does not match the planned conditions")
    atomic_csv(manifest, args.out/"manifest.csv")
    attained = list(manifest.loc[manifest.fraction > 0, "strategy"].unique())
    baseline = manifest[manifest.fraction == 0]
    combined = pd.concat([manifest[manifest.fraction > 0]] +
                         [baseline.assign(strategy=s) for s in attained], ignore_index=True)
    scores = combined.groupby(["rat", "strategy", "fraction"], as_index=False)[list(OUTCOMES)].mean()
    # A missing geometry estimate (e.g., constant distances) propagates to the rat
    # curve instead of silently deleting that fit.
    invalid = combined.groupby(["rat", "strategy", "fraction"]).geometry.agg(lambda s: s.isna().any())
    scores = scores.merge(invalid.rename("undefined_geometry").reset_index())
    scores.loc[scores.undefined_geometry, "geometry"] = np.nan
    atomic_csv(scores, args.out/"animal_curves.csv")
    group = scores.groupby(["strategy", "fraction"])[list(OUTCOMES)].agg(["mean", "sem", "count"])
    group.columns = ["_".join(col) for col in group.columns]
    atomic_csv(group.reset_index(), args.out/"group_curves.csv")
    areas = []
    for (rat, strategy), frame in scores.groupby(["rat", "strategy"]):
        frame = frame.sort_values("fraction")
        x = frame.fraction.to_numpy()
        areas.append(dict(rat=rat, strategy=strategy, **{
            metric: np.trapz(frame[metric], x)/(x[-1]-x[0]) for metric in OUTCOMES}))
    areas = pd.DataFrame(areas)
    atomic_csv(areas, args.out/"animal_areas.csv")
    effects, tests = [], []
    for metric in OUTCOMES:
        piv = areas.pivot(index="rat", columns="strategy", values=metric)
        pairs = [("most", "random"), ("least", "random"), ("most", "least")]
        if "highest_activity" in piv:
            pairs.append(("most", "highest_activity"))
        if "activity_matched" in piv:
            pairs.append(("most", "activity_matched"))
        for left, right in pairs:
            effect = piv[left] - piv[right]
            contrast = f"{left}_minus_{right}"
            family = "primary" if right in STRATEGIES else "activity_control"
            effects.extend(dict(outcome=metric, contrast=contrast, rat=rat, effect=value)
                           for rat, value in effect.items())
            tests.append(dict(outcome=metric, family=family, contrast=contrast, **test_effects(effect)))
    atomic_csv(pd.DataFrame(effects), args.out/"paired_effects.csv")
    atomic_csv(holm(pd.DataFrame(tests), ["outcome", "family"]), args.out/"paired_tests.csv")
    phenotype(args.out, cfg["rats"])
    timing = []
    for rat in cfg["rats"]:
        fold = pd.concat([pd.read_csv(path, nrows=1)
                          for path in (args.out/rat/"ranking").glob("repeat*_fold*.csv")])
        models = manifest[manifest.rat == rat]
        ablation_times = np.r_[models.an_fit_seconds, models.b1_fit_seconds]
        peak = max(fold.fit_peak_bytes.max(), fold.permutation_peak_bytes.max(),
                   models.an_fit_peak_bytes.max(), models.b1_fit_peak_bytes.max())
        timing.append(dict(rat=rat, ablation_models=len(ablation_times),
                           ranking_models=len(fold), ablation_fit_seconds=ablation_times.sum(),
                           median_ablation_fit_seconds=np.median(ablation_times),
                           ranking_fit_seconds=fold.fit_seconds.sum(),
                           permutation_seconds=fold.permutation_seconds.sum(), peak_allocated_bytes=peak))
    atomic_csv(pd.DataFrame(timing), args.out/"runtime.csv")


if __name__ == "__main__":
    p = options(__doc__)
    p.add_argument("--activity", action="store_true")
    summarize(p.parse_args())

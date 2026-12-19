"""Generate editable manuscript-style vector figures from the numeric tables."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = dict(most="#BC3645", random="#777777", least="#2866A2",
              highest_activity="#218078", activity_matched="#8666A5")
NAMES = dict(most="Most informative first", random="Random removal",
             least="Least informative first", highest_activity="Highest activity first",
             activity_matched="Activity-matched random")
# Rat colors match the manuscript legend supplied by the user.
RAT_COLORS = {
    "rat0222": "#3471B4",
    "rat0307": "#CB5E36",
    "rat0313": "#E4B446",
    "rat0314": "#76358A",
    "rat0816": "#82AB51",
}
RAT_NAMES = {rat: f"rat{i+1}" for i, rat in enumerate(RAT_COLORS)}

PRIMARY = ("most", "random", "least")
ACTIVITY = ("most", "random", "highest_activity", "activity_matched")
OUTCOMES = dict(within_an="Within-session balanced accuracy",
                transfer_b1="Cross-environment balanced accuracy",
                geometry="Geometry preservation (Spearman ρ)")
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, stem):
    for extension in ("svg", "pdf"):
        fig.savefig(out/f"{stem}.{extension}", bbox_inches="tight")
    plt.close(fig)


def letter(ax, value):
    ax.set_title(value, loc="left", fontweight="bold")


def paired_rat_lines(ax, x, data, label=True):
    """Plot one consistently colored trajectory per rat and the rat-equal mean."""
    for rat, values in data.iterrows():
        ax.plot(x, values.to_numpy(dtype=float), "o-", color=RAT_COLORS[rat],
                lw=1.3, ms=3.5, zorder=2,
                label=RAT_NAMES[rat] if label else "_nolegend_")
    ax.plot(x, data.mean(axis=0).to_numpy(dtype=float), "o-", color="black",
            lw=2, ms=5, zorder=3, label="Mean across rats" if label else "_nolegend_")


def curve_panel(ax, curve, metric, label, strategies, chance=None):
    for strategy in strategies:
        subset = curve[curve.strategy == strategy].sort_values("fraction")
        if subset.empty:
            continue
        x = 100*subset.fraction.to_numpy()
        y = subset[f"{metric}_mean"].to_numpy()
        sem = subset[f"{metric}_sem"].to_numpy()
        color = COLORS[strategy]
        ax.plot(x, y, "o-", color=color, lw=1.8, ms=4, label=NAMES[strategy])
        ax.fill_between(x, y-sem, y+sem, color=color, alpha=.12)
    if chance is not None:
        ax.axhline(chance, color=".7", ls=":", lw=1)
    ax.set(xlabel="Registered neurons removed (%)", ylabel=label,
           xticks=100*np.sort(curve.fraction.unique()))


def ablation(out):
    curve = pd.read_csv(out/"group_curves.csv")
    auc = pd.read_csv(out/"animal_areas.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
    for i, (metric, label) in enumerate(OUTCOMES.items()):
        ax = axes.flat[i]
        curve_panel(ax, curve, metric, label, PRIMARY,
                    chance=.2 if metric != "geometry" else None)
        letter(ax, "abc"[i])
    axes.flat[0].legend(frameon=False, fontsize=7)
    ax = axes.flat[3]
    letter(ax, "d")
    tick_positions, tick_labels = [], []
    metric_names = ("Within A(n)", "Transfer to B(1)", "Geometry")
    for i, metric in enumerate(OUTCOMES):
        data = auc.pivot(index="rat", columns="strategy", values=metric)[list(PRIMARY)]
        x = i*4+np.arange(3)
        paired_rat_lines(ax, x, data, label=i == 0)
        tick_positions.extend(x)
        tick_labels.extend(["Most", f"Random\n{metric_names[i]}", "Least"])
    ax.set(xticks=tick_positions, xticklabels=tick_labels,
           ylabel="Normalized ablation curve area")
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7)
    save(fig, out, "figure1_ranked_ablation")


def activity_controls(out):
    curve = pd.read_csv(out/"group_curves.csv")
    if not any(curve.strategy == "highest_activity"):
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for i, (metric, label) in enumerate(OUTCOMES.items()):
        curve_panel(axes[i], curve, metric, label, ACTIVITY,
                    chance=.2 if metric != "geometry" else None)
        letter(axes[i], "abc"[i])
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, out, "figureS1_activity_controls")


def geometry_diagnostics(out):
    """Display raw centroid separation and dispersion for each session."""
    from common import atomic_csv

    manifest = pd.read_csv(out/"manifest.csv")
    metrics = {
        "an_mean_centroid_distance": "A(n) mean centroid distance",
        "b1_mean_centroid_distance": "B(1) mean centroid distance",
        "an_dispersion": "A(n) within-epoch RMS dispersion",
        "b1_dispersion": "B(1) within-epoch RMS dispersion",
        "an_standardized_mean": "A(n) standardized centroid distance",
        "b1_standardized_mean": "B(1) standardized centroid distance",
    }
    strategies = manifest.loc[manifest.fraction > 0, "strategy"].unique()
    baseline = manifest[manifest.fraction == 0]
    full = pd.concat([manifest[manifest.fraction > 0]] +
                     [baseline.assign(strategy=s) for s in strategies], ignore_index=True)
    animal = full.groupby(["rat", "strategy", "fraction"], as_index=False)[list(metrics)].mean()
    atomic_csv(animal, out/"animal_geometry_diagnostics.csv")
    group = animal.groupby(["strategy", "fraction"])[list(metrics)].agg(["mean", "sem", "count"])
    group.columns = ["_".join(col) for col in group.columns]
    group = group.reset_index()
    atomic_csv(group, out/"group_geometry_diagnostics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
    for i, (metric, label) in enumerate(list(metrics.items())[:4]):
        axis = axes.flat[i]
        for strategy in COLORS:
            subset = group[group.strategy == strategy].sort_values("fraction")
            if subset.empty:
                continue
            axis.errorbar(100*subset.fraction.to_numpy(), subset[f"{metric}_mean"].to_numpy(),
                          yerr=subset[f"{metric}_sem"].to_numpy(), color=COLORS[strategy],
                          fmt="o-", lw=1.4, ms=3, capsize=1.5, label=NAMES[strategy])
        axis.set(xlabel="Registered neurons removed (%)", ylabel=label,
                 xticks=100*np.sort(group.fraction.unique()))
        letter(axis, "abcd"[i])
    axes.flat[0].legend(frameon=False, fontsize=7)
    save(fig, out, "figureS2_geometry_diagnostics")


def phenotype(out):
    path = out/"animal_cell_summary.csv"
    if not path.exists():
        return
    data = pd.read_csv(path).set_index("rat")
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    for ax, name in zip(axes.flat, "abcd"):
        letter(ax, name)
    paired_rat_lines(axes[0, 0], [0, 1], data[["nonplace_mean", "place_mean"]])
    axes[0, 0].set(xticks=[0, 1], xticklabels=["Non-place", "Place"],
                   ylabel="Mean importance percentile")
    paired_rat_lines(axes[0, 1], [0, 1], data[["top10_enrichment", "top25_enrichment"]])
    axes[0, 1].axhline(1, color=".65", ls=":")
    axes[0, 1].set(xticks=[0, 1], xticklabels=["Top 10%", "Top 25%"], ylabel="Place-cell enrichment")
    paired_rat_lines(axes[1, 0], [0, 1], data[["rho_non_task_hz", "rho_task_hz"]])
    axes[1, 0].axhline(0, color=".65", ls=":")
    axes[1, 0].set(xticks=[0, 1], xticklabels=["Non-task rate", "Training-trial rate"],
                   ylabel="Importance vs. event rate (Spearman ρ)")
    axis = axes[1, 1]
    for i, (rat, value) in enumerate(data.rho_spatial_mi.items()):
        axis.scatter(i, value, color=RAT_COLORS[rat], s=25)
    axis.scatter(len(data), data.rho_spatial_mi.mean(), color="black", s=35)
    axis.axhline(0, color=".65", ls=":")
    axis.set(xticks=np.arange(len(data)+1),
             xticklabels=[RAT_NAMES[rat] for rat in data.index]+["Mean"],
             xlabel="Rat", ylabel="Importance vs. spatial MI (Spearman ρ)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.015),
               ncol=3, frameon=False, fontsize=9)
    save(fig, out, "figure2_cell_characteristics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()).get("protocol") == "fig2":
        OUTCOMES.update(within_an="A(n) held-out frame accuracy",
                        transfer_b1="A(n) → B(1) accuracy")
    ablation(output)
    phenotype(output)
    activity_controls(output)
    geometry_diagnostics(output)

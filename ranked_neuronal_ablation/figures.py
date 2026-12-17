"""Generate editable manuscript-style vector figures from the numeric tables."""
import argparse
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


def ablation(out):
    curve = pd.read_csv(out/"group_curves.csv")
    auc = pd.read_csv(out/"animal_areas.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
    for i, (metric, label) in enumerate(OUTCOMES.items()):
        ax = axes.flat[i]
        for strategy, color in COLORS.items():
            subset = curve[curve.strategy == strategy]
            if subset.empty:
                continue
            x = 100*subset.fraction.to_numpy()
            y = subset[f"{metric}_mean"].to_numpy()
            sem = subset[f"{metric}_sem"].to_numpy()
            ax.plot(x, y, "o-", color=color, lw=1.8, ms=4, label=NAMES[strategy])
            ax.fill_between(x, y-sem, y+sem, color=color, alpha=.14)
        if metric != "geometry":
            ax.axhline(.2, color=".7", ls=":", lw=1)
        ax.set(xlabel="Registered neurons removed (%)", ylabel=label)
        letter(ax, "abc"[i])
    axes.flat[0].legend(frameon=False, fontsize=7)
    ax = axes.flat[3]
    letter(ax, "d")
    for i, metric in enumerate(OUTCOMES):
        data = auc.pivot(index="rat", columns="strategy", values=metric)[["most", "random", "least"]]
        x = i*4+np.arange(3)
        for values in data.to_numpy():
            ax.plot(x, values, color=".78", lw=.8, zorder=1)
        for j, name in enumerate(data):
            ax.scatter(np.full(len(data), x[j]), data[name], color=COLORS[name], s=18, zorder=2)
    ax.set(xticks=[1, 5, 9], xticklabels=["Within A(n)", "Transfer to B(1)", "Geometry"],
           ylabel="Normalized ablation curve area")
    save(fig, out, "figure1_ranked_ablation")


def phenotype(out):
    path = out/"animal_cell_summary.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    for ax, name in zip(axes.flat, "abcd"):
        letter(ax, name)
    axes[0, 0].plot([0, 1], data[["nonplace_mean", "place_mean"]].to_numpy().T,
                    ".-", color="#425675", alpha=.65)
    axes[0, 0].set(xticks=[0, 1], xticklabels=["Non-place", "Place"],
                   ylabel="Mean importance percentile")
    axes[0, 1].plot([0, 1], data[["top10_enrichment", "top25_enrichment"]].to_numpy().T,
                    ".-", color="#425675", alpha=.65)
    axes[0, 1].axhline(1, color=".65", ls=":")
    axes[0, 1].set(xticks=[0, 1], xticklabels=["Top 10%", "Top 25%"], ylabel="Place-cell enrichment")
    axes[1, 0].plot([0, 1], data[["rho_non_task_hz", "rho_task_hz"]].to_numpy().T,
                    ".-", color="#425675", alpha=.65)
    axes[1, 0].axhline(0, color=".65", ls=":")
    axes[1, 0].set(xticks=[0, 1], xticklabels=["Non-task rate", "Training-trial rate"],
                   ylabel="Importance vs. event rate (Spearman ρ)")
    axes[1, 1].scatter(data.rat.str[-4:], data.rho_spatial_mi, color="#425675")
    axes[1, 1].axhline(0, color=".65", ls=":")
    axes[1, 1].set(xlabel="Rat", ylabel="Importance vs. spatial MI (Spearman ρ)")
    save(fig, out, "figure2_cell_characteristics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    ablation(output)
    phenotype(output)

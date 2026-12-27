"""Figure 3c within-rat geometry from saved Figure 4 held-out embeddings."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from cross_rat_csus5_geometry_heldout import RATS, unit_distances, permutation_indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--null-draws", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.null_draws < 1:
        p.error("--null-draws must be positive")
    rng = np.random.default_rng(args.seed)
    permutations = permutation_indices()[1:]  # exclude identity
    summaries, runs, nulls = [], [], []
    for rat in RATS:
        folder = args.data_root / ("rat" + rat) / "CSUS5"
        meta = json.loads((folder / "metadata.json").read_text())
        if meta["rat"] != rat or meta["divisions"] != 5 or 3 not in meta["dimensions"]:
            raise ValueError(f"Incompatible metadata in {folder}")
        n = meta["iterations"]
        if n < 2:
            raise ValueError("At least two model runs are required")
        real, null_by_run = [], []
        for run in range(n):
            vectors = []
            for session in ("An", "B1"):
                path = folder / "heldout_embeddings" / f"{session}_dim3_run{run:03d}.npz"
                with np.load(path, allow_pickle=False) as f:
                    z, y = f["embedding_test"], f["labels_test"].ravel()
                    if z.ndim != 2 or z.shape[1] != 3:
                        raise ValueError(f"Expected three output coordinates in {path}")
                    vectors.append(unit_distances(z, y))
            a, b = vectors
            real.append(float(a @ b))
            null_by_run.append(b[permutations] @ a)
            runs.append(dict(rat=rat, run=run, rho=real[-1]))
        real = np.asarray(real)
        null_by_run = np.asarray(null_by_run)
        draws = rng.integers(len(permutations), size=(args.null_draws, n))
        null = null_by_run[np.arange(n)[None, :], draws].mean(axis=1)
        mean = real.mean()
        half = t.ppf(.975, n - 1) * real.std(ddof=1) / np.sqrt(n)
        summaries.append(dict(rat=rat, runs=n, output_coordinates=3, mean=mean,
                              ci_low=mean-half, ci_high=mean+half,
                              p=(1 + np.count_nonzero(null >= mean)) / (len(null) + 1)))
        nulls.append(null)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summaries), ("runs", runs)):
        with (args.output_dir / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(args.output_dir / "nulls.npz", **dict(zip(RATS, nulls)))
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.axvline(0, color=".5", linestyle="--", linewidth=1)
    for i, (s, null) in enumerate(zip(summaries, nulls), 1):
        if np.ptp(null) > 0:
            violin = ax.violinplot(null, positions=[i], vert=False, widths=.65,
                                   showextrema=False)
            for body in violin["bodies"]:
                body.set_facecolor(".75")
                body.set_edgecolor("none")
                body.set_alpha(1)
        ax.plot([s["ci_low"], s["ci_high"]], [i, i], "k-", lw=1.3)
        ax.plot(s["mean"], i, "ko", ms=5)
        ax.annotate(f'p = {s["p"]:.3g}', (s["mean"], i),
                    xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9)
    ax.set(yticks=range(1, len(RATS)+1), yticklabels=RATS,
           xlabel="Geometry preservation (Spearman ρ)", xlim=(-1, 1),
           title="Held-out A(n) vs B(1) · 3 CEBRA output coordinates")
    ax.invert_yaxis()
    for ext in ("svg", "pdf", "png"):
        fig.savefig(args.output_dir / f"figure3c.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

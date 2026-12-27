"""Across-rat CSUS5 geometry from held-out Figure 4 embeddings.

Correlate ranked Euclidean distances among five column-standardized time-bin
centroids. Match model run indices. The null independently relabels each
rat/session's bins, sharing each relabeling across all dyads in a draw.
"""
import argparse
import csv
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

RATS = ('0222', '0307', '0313', '0314', '0816')
SESSIONS = ('An', 'B1')
FAMILIES = ('A vs A', 'A vs B', 'B vs B')
ASSIGNMENTS = (((0, 0),), ((0, 1), (1, 0)), ((1, 1),))


def unit_distances(z, labels):
    if (not np.isfinite(z).all() or len(z) != len(labels)
            or not np.array_equal(np.unique(labels), np.arange(1, 6))):
        raise ValueError('Expected finite held-out embeddings with all five CSUS5 labels.')
    c = np.stack([z[labels == k].mean(axis=0) for k in range(1, 6)]).astype(float)
    sd = c.std(axis=0)
    sd[sd == 0] = 1
    ranks = rankdata(pdist((c - c.mean(axis=0)) / sd))
    ranks -= ranks.mean()
    length = np.linalg.norm(ranks)
    if length == 0:
        raise ValueError('Undefined Spearman correlation for constant distances.')
    return ranks / length


def permutation_indices():
    indices = squareform(np.arange(10))
    upper = np.triu_indices(5, 1)
    return np.array([indices[np.asarray(p)[upper[0]], np.asarray(p)[upper[1]]]
                     for p in permutations(range(5))])


def jackknife_se(pair_values, pairs):
    leave = np.array([np.mean([v for v, pair in zip(pair_values, pairs) if rat not in pair])
                      for rat in range(len(RATS))])
    return np.sqrt((len(RATS) - 1) / len(RATS) * np.sum((leave - leave.mean()) ** 2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('/Users/Hannah/Programming/data_eyeblink/figure4_heldout_models'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs/cross_rat_csus5_geometry'))
    p.add_argument('--dimension', type=int, choices=(2, 3, 5, 10), default=3,
                   help='Number of CEBRA output coordinates')
    p.add_argument('--null-draws', type=int, default=5000)
    p.add_argument('--seed', type=int, default=20261215)
    args = p.parse_args()
    if args.null_draws < 1:
        p.error('--null-draws must be positive')
    rng = np.random.default_rng(args.seed)
    metadata = [json.loads((args.data_root / ('rat' + r) / 'CSUS5' / 'metadata.json').read_text()) for r in RATS]
    runs = metadata[0]['iterations']
    if any(m['rat'] != r or m['divisions'] != 5 or m['iterations'] != runs
           or args.dimension not in m['dimensions'] for r, m in zip(RATS, metadata)):
        raise ValueError('Inconsistent rat, CSUS5, dimension or run metadata.')
    unit = np.empty((runs, len(RATS), 2, 10))
    for run in range(runs):
        for r, rat in enumerate(RATS):
            for s, session in enumerate(SESSIONS):
                path = args.data_root / ('rat' + rat) / 'CSUS5' / 'heldout_embeddings' / f'{session}_dim{args.dimension}_run{run:03d}.npz'
                with np.load(path, allow_pickle=False) as f:
                    z, labels = f['embedding_test'], f['labels_test'].ravel()
                if z.ndim != 2 or z.shape[1] != args.dimension:
                    raise ValueError(f'Unexpected embedding shape in {path}')
                unit[run, r, s] = unit_distances(z, labels)

    pairs = list(combinations(range(len(RATS)), 2))
    observed = np.empty((3, len(pairs), runs))
    null = np.zeros((3, len(pairs), args.null_draws))
    index = permutation_indices()
    for run in range(runs):
        # Include identity, matching the Figure 4 relabeling null.
        orders = rng.integers(len(index), size=(len(RATS), 2, args.null_draws))
        relabeled = np.empty((len(RATS), 2, args.null_draws, 10))
        for r in range(len(RATS)):
            for s in range(2):
                relabeled[r, s] = unit[run, r, s][index[orders[r, s]]]
        for family, assignments in enumerate(ASSIGNMENTS):
            for q, (a, b) in enumerate(pairs):
                observed[family, q, run] = np.mean([
                    unit[run, a, s] @ unit[run, b, u] for s, u in assignments])
                null[family, q] += np.mean([
                    np.sum(relabeled[a, s] * relabeled[b, u], axis=1)
                    for s, u in assignments], axis=0) / runs

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pair_means = observed.mean(axis=2)
    summaries, pair_rows, run_rows = [], [], []
    for f, family in enumerate(FAMILIES):
        mean = pair_means[f].mean()
        se = jackknife_se(pair_means[f], pairs)
        null_mean = null[f].mean(axis=0)
        summaries.append(dict(comparison=family, dimension=args.dimension, rat_pairs=len(pairs),
                              runs=runs, mean_rho=mean, jackknife_se=se, null_mean=null_mean.mean(),
                              null_draws=args.null_draws, p_one_sided=(1 + np.sum(null_mean >= mean)) / (args.null_draws + 1)))
        for q, (a, b) in enumerate(pairs):
            pair_rows.append(dict(comparison=family, rat_a=RATS[a], rat_b=RATS[b],
                                  mean_rho=pair_means[f, q], null_mean=null[f, q].mean()))
            for run in range(runs):
                run_rows.append(dict(comparison=family, rat_a=RATS[a], rat_b=RATS[b], run=run,
                                     rho=observed[f, q, run]))
    for name, rows in [('summary.csv', summaries), ('rat_pairs.csv', pair_rows), ('runs.csv', run_rows)]:
        with (args.output_dir / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(args.output_dir / 'nulls.npz', pair_nulls=null, run_scores=observed)
    (args.output_dir / 'settings.json').write_text(json.dumps(vars(args), default=str, indent=2))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout='constrained')
    for f, ax in enumerate(axes):
        matrix = np.full((len(RATS), len(RATS)), np.nan)
        for q, (a, b) in enumerate(pairs):
            matrix[b, a] = pair_means[f, q]
            matrix[a, b] = null[f, q].mean()
        image = ax.imshow(np.ma.masked_invalid(matrix), cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(RATS)), RATS, rotation=35)
        ax.set_yticks(range(len(RATS)), RATS)
        ax.set_title(FAMILIES[f])
        ax.set_xlabel('Rat')
        for i in range(len(RATS)):
            for j in range(len(RATS)):
                if i != j:
                    ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=9)
    axes[0].set_ylabel('Rat')
    fig.colorbar(image, ax=axes.tolist(), label='Spearman rho', shrink=.8)
    fig.suptitle(f'CSUS5 held-out geometry · {args.dimension} output coordinates\nReal below diagonal · shuffled above')
    for ext in ('png', 'svg'):
        fig.savefig(args.output_dir / f'heatmap.{ext}', dpi=180)
    plt.close(fig)
    for row in summaries:
        print(row)


if __name__ == '__main__':
    main()

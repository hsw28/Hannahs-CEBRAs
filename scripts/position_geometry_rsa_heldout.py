"""Held-out spatial RSA using the task geometry convention.

Spatial bins are shared square cells on the original x/y coordinate system.
For each matched model run, average held-out embeddings within occupied cells,
z-score centroid coordinates across cells, and correlate Euclidean distance
vectors with Spearman rho. The null independently permutes cell correspondence
in each run, then averages runs, as in the task RSA analysis.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, t

from plot_position_geometry_heldout import RATS, PAIRS, LABELS, find_result


def centroids(z, positions, cells, inverse):
    sums = np.zeros((len(cells), z.shape[1]), dtype=float)
    np.add.at(sums, inverse, z)
    counts = np.bincount(inverse, minlength=len(cells))
    return sums / np.maximum(counts[:, None], 1)


def spatial_bins(a, b, width, minimum):
    ca = np.floor(a / width).astype(np.int64)
    cb = np.floor(b / width).astype(np.int64)
    cells, inverse = np.unique(np.vstack([ca, cb]), axis=0, return_inverse=True)
    ia, ib = inverse[:len(a)], inverse[len(a):]
    na, nb = np.bincount(ia, minlength=len(cells)), np.bincount(ib, minlength=len(cells))
    keep = (na >= minimum) & (nb >= minimum)
    remap = np.full(len(cells), -1, dtype=int)
    remap[keep] = np.arange(keep.sum())
    return cells[keep], remap[ia], remap[ib]


def cell_centroids(z, indices, n):
    keep = indices >= 0
    return centroids(z[keep], None, range(n), indices[keep])


def ranked_distances(c):
    c = c.astype(float)
    sd = c.std(axis=0)
    sd[sd == 0] = 1
    ranks = rankdata(pdist((c - c.mean(axis=0)) / sd))
    ranks -= ranks.mean()
    length = np.linalg.norm(ranks)
    if length == 0:
        raise ValueError('Constant centroid distances; geometry correlation undefined.')
    return ranks / length


def permutation_scores(a, b, draws, rng):
    """Rank distances once. Relabeling preserves ranks, including ties."""
    n = len(a)
    va, vb = ranked_distances(a), ranked_distances(b)
    matrix = squareform(vb)
    upper = np.triu_indices(n, 1)
    null = np.empty(draws)
    for start in range(0, draws, 32):
        count = min(32, draws - start)
        orders = np.array([rng.permutation(n) for _ in range(count)])
        identity = np.all(orders == np.arange(n), axis=1)
        while identity.any():
            orders[identity] = [rng.permutation(n) for _ in range(identity.sum())]
            identity = np.all(orders == np.arange(n), axis=1)
        shuffled = matrix[orders[:, upper[0]], orders[:, upper[1]]]
        null[start:start + count] = shuffled @ va
    return float(va @ vb), null


def analyze(path, second, width, minimum, draws, rng):
    with np.load(path / 'An_partitions.npz', allow_pickle=False) as f:
        pa = f['position_test']
    with np.load(path / f'{second}_partitions.npz', allow_pickle=False) as f:
        pb = f['position_test']
    cells, ia, ib = spatial_bins(pa, pb, width, minimum)
    if len(cells) < 3:
        raise ValueError(f'Only {len(cells)} shared occupied spatial bins in {path}')
    real, neural, nulls = [], [], []
    runs = json.loads((path / 'manifest.json').read_text())['repeats']
    for run in range(runs):
        cs = {}
        for name, indices, positions in [('An', ia, pa), (second, ib, pb),
                                         ('An_shuffled', ia, pa), (second + '_shuffled', ib, pb)]:
            file = path / 'all_runs' / name / f'run_{run:03d}.npz'
            with np.load(file, allow_pickle=False) as f:
                z = f['embedding_test']
                if len(z) != len(positions) or not np.isfinite(z).all():
                    raise ValueError(f'Invalid held-out embedding in {file}')
                cs[name] = cell_centroids(z, indices, len(cells))
        score, null = permutation_scores(cs['An'], cs[second], draws, rng)
        real.append(score)
        nulls.append(null)
        neural.append(float(ranked_distances(cs['An_shuffled']) @ ranked_distances(cs[second + '_shuffled'])))
    real, neural = np.asarray(real), np.asarray(neural)
    null_mean = np.mean(nulls, axis=0)
    half = t.ppf(.975, runs - 1) * real.std(ddof=1) / np.sqrt(runs) if runs > 1 else np.nan
    summary = dict(n_bins=len(cells), n_runs=runs, mean_rho=real.mean(),
                   ci95_low=real.mean() - half, ci95_high=real.mean() + half,
                   neural_shuffled_rho=neural.mean(), correspondence_null_mean=null_mean.mean(),
                   correspondence_null_p=(1 + np.sum(null_mean >= real.mean())) / (draws + 1))
    return summary, real, neural, null_mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('/Users/Hannah/Programming/data_eyeblink'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs/position_geometry_rsa_heldout'))
    p.add_argument('--group', choices=['1', '2'], default='2')
    p.add_argument('--dimension', type=int, default=3)
    p.add_argument('--bin-width', type=float, default=10., help='Square bin width in position units')
    p.add_argument('--min-samples', type=int, default=5, help='Minimum held-out samples per session per bin')
    p.add_argument('--null-draws', type=int, default=5000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if args.bin_width <= 0 or args.min_samples < 1 or args.null_draws < 1:
        p.error('Bin width, minimum samples and null draws must be positive.')
    rng = np.random.default_rng(args.seed)
    summaries, run_rows, null_arrays = [], [], {}
    for rat in RATS:
        for second in PAIRS:
            path = find_result(args.data_root, rat, second, args.group, args.dimension)
            if path is None:
                continue
            summary, real, neural, null = analyze(path, second, args.bin_width, args.min_samples, args.null_draws, rng)
            summaries.append(dict(rat=rat, comparison=second, **summary, source=str(path)))
            for i, (r, s) in enumerate(zip(real, neural)):
                run_rows.append(dict(rat=rat, comparison=second, run=i, rho=r, neural_shuffled_rho=s))
            null_arrays[f'rat{rat}_{second}'] = null
    if not summaries:
        raise ValueError('No completed held-out results found.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [('summary.csv', summaries), ('runs.csv', run_rows)]:
        with (args.output_dir / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(args.output_dir / 'correspondence_nulls.npz', **null_arrays)
    (args.output_dir / 'settings.json').write_text(json.dumps(vars(args), default=str, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    for ax, second, label in zip(axes, PAIRS, LABELS):
        records = [r for r in summaries if r['comparison'] == second]
        matrix = np.full((len(RATS), 3), np.nan)
        for r in records:
            matrix[RATS.index(r['rat'])] = [r['mean_rho'], r['neural_shuffled_rho'], r['correspondence_null_mean']]
        image = ax.imshow(np.ma.masked_invalid(matrix), vmin=-1, vmax=1, cmap='RdBu_r', aspect='auto')
        ax.set_xticks(range(3), ['Real', 'Neural\nshuffled', 'Bin shuffle\nnull'])
        ax.set_yticks(range(len(RATS)), RATS)
        ax.set_title(f'An vs {label}')
        for i in range(len(RATS)):
            for j in range(3):
                v = matrix[i, j]
                ax.text(j, i, f'{v:.2f}' if np.isfinite(v) else 'Missing', ha='center', va='center', fontsize=9)
    fig.colorbar(image, ax=axes.tolist(), label='Spearman rho')
    fig.suptitle(f'Held-out spatial geometry · {args.dimension} latents · group {args.group}')
    for ext in ('png', 'svg'):
        fig.savefig(args.output_dir / f'geometry_heatmap.{ext}', dpi=180)
    plt.close(fig)
    print(f'Saved {len(summaries)} comparisons to {args.output_dir}')


if __name__ == '__main__':
    main()

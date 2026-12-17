"""Animal-level spatial RSA contrasts and held-out block split-half reliability.

Primary contrasts use the preceding geometry heatmap's mean over model runs.
Reliability uses the same spatial RSA metric on two disjoint sets of time blocks
within each held-out session. Spatial bins are shared across both sessions and
both halves for each draw. The same splits are used for real/shuffled models
and all model runs. The rat is the unit of inference.
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_1samp

from plot_position_geometry_heldout import RATS, PAIRS, find_result
from position_geometry_rsa_heldout import cell_centroids, ranked_distances, spatial_bins

CONTRASTS = [('Real vs neural-shuffled within A', 'real_A', 'shuffled_A'),
             ('Real vs neural-shuffled across A-B', 'real_AB', 'shuffled_AB'),
             ('Real within A vs real across A-B', 'real_A', 'real_AB')]


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_stats(name, a, b):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    half = t.ppf(.975, n - 1) * se
    signs = np.array(list(product((-1, 1), repeat=n)))
    p = np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-14)
    test = ttest_1samp(d, 0)
    return dict(contrast=name, n_animals=n, mean_a=np.mean(a), mean_b=np.mean(b),
                mean_difference=d.mean(), se=se, ci95_low=d.mean()-half,
                ci95_high=d.mean()+half, paired_t=float(test.statistic), df=n-1,
                paired_t_p=float(test.pvalue), exact_signflip_p=p)


def add_holm(rows, key):
    order = sorted(range(len(rows)), key=lambda i: rows[i][key])
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(rows)-rank) * rows[i][key]))
        rows[i][key + '_holm'] = running


def load_session(path, name, runs):
    with np.load(path / f'{name}_partitions.npz', allow_pickle=False) as f:
        position, frame = f['position_test'], f['frame_test']
    embeddings = {}
    for control, model in [('real', name), ('shuffled', name + '_shuffled')]:
        zs = []
        for run in range(runs):
            file = path / 'all_runs' / model / f'run_{run:03d}.npz'
            with np.load(file, allow_pickle=False) as f:
                z = f['embedding_test']
                if (not np.array_equal(f['frame_test'], frame) or len(z) != len(frame)
                        or not np.isfinite(z).all()):
                    raise ValueError(f'Invalid frame alignment in {file}')
                zs.append(z)
        embeddings[control] = np.stack(zs)
    return position, frame, embeddings


def block_splits(frames, repeats, block, guard, rng):
    # Original neural frame indices retain gaps from the speed filter.
    block_ids = frames // block
    keep = (frames % block >= guard) & (frames % block < block - guard)
    ids = np.unique(block_ids[keep])
    if len(ids) < 2:
        raise ValueError('At least two populated time blocks are required.')
    masks = []
    for _ in range(repeats):
        first = rng.choice(ids, size=len(ids)//2, replace=False)
        a = keep & np.isin(block_ids, first)
        masks.append((a, keep & ~a))
    return masks


def analyze_pair(path, second, args, rng):
    import json
    runs = json.loads((path / 'manifest.json').read_text())['repeats']
    pa, fa, za = load_session(path, 'An', runs)
    pb, fb, zb = load_session(path, second, runs)
    cells, ia, ib = spatial_bins(pa, pb, args.bin_width, 2 * args.min_samples)
    ma = block_splits(fa, args.splits, args.block_frames, args.guard_frames, rng)
    mb = block_splits(fb, args.splits, args.block_frames, args.guard_frames, rng)
    records = []
    for split, (halves_a, halves_b) in enumerate(zip(ma, mb)):
        counts = [np.bincount(idx[mask & (idx >= 0)], minlength=len(cells))
                  for idx, masks in ((ia, halves_a), (ib, halves_b)) for mask in masks]
        valid = np.all(np.array(counts) >= args.min_samples, axis=0)
        n = int(valid.sum())
        if n < args.min_bins:
            continue
        remap = np.full(len(cells), -1, dtype=int)
        remap[valid] = np.arange(n)
        ai = np.where(ia >= 0, remap[np.maximum(ia, 0)], -1)
        bi = np.where(ib >= 0, remap[np.maximum(ib, 0)], -1)
        for control in ('real', 'shuffled'):
            scores = []
            for run in range(runs):
                vectors = []
                for z, idx, masks in ((za[control][run], ai, halves_a), (zb[control][run], bi, halves_b)):
                    vectors.append([ranked_distances(cell_centroids(z[mask], idx[mask], n))
                                    for mask in masks])
                a, b = vectors
                scores.append([a[0] @ a[1], b[0] @ b[1],
                               np.mean([x @ y for x in a for y in b])])
            av = np.mean(scores, axis=0)
            records.append(dict(split=split, control=control, n_bins=n, reliability_An=av[0],
                                reliability_other=av[1], cross_half_rho=av[2]))
    if not records:
        raise ValueError(f'No splits with {args.min_bins} shared bins in {path}; inspect occupancy.')
    return records


def common_support_contrast(root, rat, group, dimension, width, minimum):
    """Sensitivity analysis using identical occupied bins in A-1, A and B."""
    aa = find_result(root, rat, 'Anminus1', group, dimension)
    ab = find_result(root, rat, 'B1', group, dimension)
    import json
    runs = json.loads((aa / 'manifest.json').read_text())['repeats']
    sessions = [load_session(path, name, runs) for path, name in
                ((aa, 'An'), (aa, 'Anminus1'), (ab, 'B1'))]
    raw = [np.floor(pos / width).astype(np.int64) for pos, _, _ in sessions]
    cells, inv = np.unique(np.vstack(raw), axis=0, return_inverse=True)
    indices = np.split(inv, np.cumsum([len(x) for x in raw])[:-1])
    valid = np.all([np.bincount(idx, minlength=len(cells)) >= minimum for idx in indices], axis=0)
    n = int(valid.sum())
    if n < 3:
        raise ValueError(f'Insufficient common spatial bins for {rat}')
    mapping = np.full(len(cells), -1, dtype=int)
    mapping[valid] = np.arange(n)
    scores = []
    for run in range(runs):
        v = [ranked_distances(cell_centroids(z['real'][run], mapping[idx], n))
             for (_, _, z), idx in zip(sessions, indices)]
        scores.append([v[0] @ v[1], v[0] @ v[2]])
    a, b = np.mean(scores, axis=0)
    return dict(rat=rat, n_bins=n, real_A=a, real_AB=b, difference=a-b)


def plot_results(out, animals, reliability, columns):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.fonttype'] = 'none'
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True, layout='constrained')
    for ax, (title, x, y) in zip(axes, columns):
        for animal in animals:
            ax.plot([0, 1], [animal[x], animal[y]], 'o-', label=animal['rat'], alpha=.85)
        ax.set_xticks([0, 1], ['Real', 'Neural shuffle'] if 'shuffled' in y else ['Within A', 'Across A–B'])
        ax.set_title(title.replace('Real vs neural-shuffled ', '').replace('Real within A vs real across A-B', 'Within A vs across A–B'))
        ax.axhline(0, color='.7', linewidth=.8)
    axes[0].set_ylabel('Spatial geometry Spearman ρ')
    axes[-1].legend(title='Rat', loc='best', fontsize=8)
    fig.suptitle('Held-out spatial geometry · one line per rat')
    for ext in ('png', 'svg'):
        fig.savefig(out / f'Pos_corr.{ext}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for row, second in enumerate(PAIRS):
        for col, control in enumerate(('real', 'shuffled')):
            ax = axes[row, col]
            records = [next(r for r in reliability if r['rat'] == rat and r['comparison'] == second
                            and r['control'] == control) for rat in RATS]
            matrix = np.array([[r['reliability_An'], r['reliability_other'], r['cross_half_rho']] for r in records])
            im = ax.imshow(matrix, vmin=-1, vmax=1, cmap='RdBu_r', aspect='auto')
            partner = 'A(n−1) split-half' if second == 'Anminus1' else 'B(1) split-half'
            ax.set_xticks(range(3), ['A(n) split-half', partner, 'Cross-session'], fontsize=9)
            ax.set_yticks(range(len(RATS)), RATS)
            ax.set_title(f'An vs {"An−1" if second == "Anminus1" else "B1"} · {control}')
            for i in range(len(RATS)):
                for j in range(3):
                    ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center')
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Spearman ρ', shrink=.75)
    fig.suptitle('Held-out block split-half spatial geometry')
    for ext in ('png', 'svg'):
        fig.savefig(out / f'Pos_corr_reviewer.{ext}', dpi=180)
    plt.close(fig)


def reliability_group_summary(reliability):
    rows = []
    for second in PAIRS:
        for control in ('real', 'shuffled'):
            subset = [r for r in reliability if r['comparison'] == second and r['control'] == control]
            if len(subset) != len(RATS) or len({r['rat'] for r in subset}) != len(RATS):
                raise ValueError('Expected one reliability estimate per rat.')
            for metric in ('reliability_An', 'reliability_other', 'cross_half_rho'):
                values = np.array([float(r[metric]) for r in subset])
                se = values.std(ddof=1) / np.sqrt(len(values))
                half = t.ppf(.975, len(values)-1) * se
                rows.append(dict(comparison=second, control=control, metric=metric,
                                 n_animals=len(values), mean=values.mean(), se=se,
                                 ci95_low=values.mean()-half, ci95_high=values.mean()+half))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('/Users/Hannah/Programming/data_eyeblink'))
    p.add_argument('--rsa-summary', type=Path, default=Path('outputs/position_geometry_rsa_heldout/summary.csv'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs/position_geometry_animal_stats'))
    p.add_argument('--group', choices=('1', '2'), default='2')
    p.add_argument('--dimension', type=int, default=3)
    p.add_argument('--bin-width', type=float, default=10.)
    p.add_argument('--min-samples', type=int, default=5, help='Samples per spatial bin per half')
    p.add_argument('--min-bins', type=int, default=6)
    p.add_argument('--block-frames', type=int, default=30)
    p.add_argument('--guard-frames', type=int, default=2)
    p.add_argument('--splits', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--plot-only', action='store_true', help='Regenerate figures from existing animal CSVs.')
    args = p.parse_args()
    if (args.bin_width <= 0 or args.min_samples < 1 or args.min_bins < 3 or args.splits < 1
            or args.guard_frames < 0 or args.block_frames <= 2 * args.guard_frames):
        p.error('Invalid bin, block, guard or split settings.')
    if args.plot_only:
        with (args.output_dir / 'animal_scores.csv').open(newline='') as f:
            animals = [{k: v if k == 'rat' else float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        with (args.output_dir / 'split_half_animals.csv').open(newline='') as f:
            reliability = [{k: v if k in ('rat', 'comparison', 'control') else float(v)
                            for k, v in row.items()} for row in csv.DictReader(f)]
        plot_results(args.output_dir, animals, reliability, CONTRASTS)
        print(f'Saved Pos_corr.svg and Pos_corr_reviewer.svg to {args.output_dir}')
        return
    with args.rsa_summary.open(newline='') as f:
        summary = {(r['rat'], r['comparison']): r for r in csv.DictReader(f)}
    animals = []
    for rat in RATS:
        aa, ab = (summary[rat, second] for second in PAIRS)
        animals.append(dict(rat=rat, real_A=float(aa['mean_rho']), shuffled_A=float(aa['neural_shuffled_rho']),
                            real_AB=float(ab['mean_rho']), shuffled_AB=float(ab['neural_shuffled_rho'])))
    columns = CONTRASTS
    tests = [paired_stats(label, [a[x] for a in animals], [a[y] for a in animals]) for label, x, y in columns]
    for key in ('paired_t_p', 'exact_signflip_p'):
        add_holm(tests, key)
    rng = np.random.default_rng(args.seed)
    split_rows, reliability = [], []
    for rat in RATS:
        for second in PAIRS:
            path = find_result(args.data_root, rat, second, args.group, args.dimension)
            if path is None:
                raise ValueError(f'Missing {rat} {second}')
            records = analyze_pair(path, second, args, rng)
            split_rows.extend(dict(rat=rat, comparison=second, **row) for row in records)
            for control in ('real', 'shuffled'):
                rows = [r for r in records if r['control'] == control]
                reliability.append(dict(rat=rat, comparison=second, control=control,
                    valid_splits=len(rows), mean_bins=np.mean([r['n_bins'] for r in rows]),
                    reliability_An=np.mean([r['reliability_An'] for r in rows]),
                    reliability_other=np.mean([r['reliability_other'] for r in rows]),
                    cross_half_rho=np.mean([r['cross_half_rho'] for r in rows])))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matched = [common_support_contrast(args.data_root, rat, args.group, args.dimension,
                                      args.bin_width, 2 * args.min_samples) for rat in RATS]
    matched_test = paired_stats('Within A vs across A-B, common spatial bins',
                                [r['real_A'] for r in matched], [r['real_AB'] for r in matched])
    for name, rows in [('animal_scores.csv', animals), ('paired_statistics.csv', tests),
                       ('split_half_animals.csv', reliability), ('split_half_draws.csv', split_rows),
                       ('split_half_group_summary.csv', reliability_group_summary(reliability)),
                       ('common_support_animals.csv', matched), ('common_support_test.csv', [matched_test])]:
        write_csv(args.output_dir / name, rows)
    plot_results(args.output_dir, animals, reliability, columns)
    import json
    (args.output_dir / 'settings.json').write_text(json.dumps(vars(args), default=str, indent=2))
    for row in tests:
        print(row)
    print(f'Saved reliability estimates to {args.output_dir}')


if __name__ == '__main__':
    main()

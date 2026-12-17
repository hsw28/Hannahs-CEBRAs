"""Plot held-out CEBRA position consistency for An/An-1 and An/B1.

Reads the held-out position runners' consistency_pairs.csv files. Each panel
shows mean directional test R², real below the diagonal and independently
neural-shuffled training controls above it. Missing AA fits remain missing.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


RATS = ('0222', '0307', '0313', '0314', '0816')
FOLDERS = ('rat0222', 'rat0307', 'rat0313', 'rat314', 'rat0816')
PAIRS = ('Anminus1', 'B1')
LABELS = ('An-1', 'B1')
STREAM = 'position_consistency_heldout_v1'


def find_result(root, rat, second, group, dimension):
    kind = 'position_consistency_AA_results_heldout' if second == 'Anminus1' else 'position_consistency_results_heldout'
    matches = []
    folders = {FOLDERS[RATS.index(rat)], 'rat' + rat}
    if rat == '0314':
        folders.add('rat314')
    paths = sorted(path for folder in folders for path in
                   (root / folder / 'cebra_variables' / kind).rglob('manifest.json'))
    for path in paths:
        manifest = json.loads(path.read_text())
        if (manifest.get('stream') == STREAM and manifest.get('animal') == 'set' + rat
                and str(manifest.get('parameter_group')) == group
                and manifest.get('config', {}).get('output_dimension') == dimension
                and manifest.get('sessions') == ['An', second]):
            if (path.parent / 'consistency_pairs.csv').is_file():
                matches.append(path.parent)
    if second == 'Anminus1' and matches:
        reference = find_result(root, rat, 'B1', group, dimension)
        if reference is None:
            raise ValueError(f'Cannot verify AA An reference for {rat}: AB result missing')
        ref_manifest = json.loads((reference / 'manifest.json').read_text())
        compatible = []
        for path in matches:
            manifest = json.loads((path / 'manifest.json').read_text())
            if (manifest['config'] != ref_manifest['config'] or
                    manifest['repeats'] != ref_manifest['repeats']):
                continue
            same = True
            for name in ('An', 'An_shuffled'):
                for run in range(manifest['repeats']):
                    filename = f'run_{run:03d}.npz'
                    with np.load(path / 'all_runs' / name / filename, allow_pickle=False) as aa, \
                            np.load(reference / 'all_runs' / name / filename, allow_pickle=False) as ab:
                        if not np.array_equal(aa['embedding_test'], ab['embedding_test']):
                            same = False
                            break
                if not same:
                    break
            if same:
                compatible.append(path)
        if not compatible:
            raise ValueError(f'No AA result reuses the transferred AB An fits for {rat}: {matches}')
        matches = compatible
    if len(matches) > 1:
        raise ValueError(f'Multiple completed {rat} {second} results: {matches}')
    return matches[0] if matches else None


def read_pair(path, second):
    with (path / 'consistency_pairs.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    scores = {(row['source'], row['target']): float(row['r2']) for row in rows}
    directions = [('An', second), (second, 'An'),
                  ('An_shuffled', second + '_shuffled'), (second + '_shuffled', 'An_shuffled')]
    if any(pair not in scores or not np.isfinite(scores[pair]) for pair in directions):
        raise ValueError(f'Missing or nonfinite directional scores in {path}')
    return [float(np.mean([scores[p] for p in directions[:2]])),
            float(np.mean([scores[p] for p in directions[2:]]))], scores


def draw_panel(ax, values, label, norm, cmap):
    # The lower cell is real and the upper cell is the neural-shuffled control.
    matrix = np.array([[np.nan, values[1]], [values[0], np.nan]])
    image = ax.imshow(np.ma.masked_invalid(matrix * 100), norm=norm, cmap=cmap)
    ax.set_xticks([0, 1], ['An', label])
    ax.set_yticks([0, 1], ['An', label])
    for i, j, value, control in [(1, 0, values[0], 'real'), (0, 1, values[1], 'shuffled')]:
        text = f'{100 * value:.1f}\n{control}' if np.isfinite(value) else 'Missing'
        ax.text(j, i, text, ha='center', va='center', fontsize=9)
    ax.set_title(f'An vs {label}')
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('/Users/Hannah/Programming/data_eyeblink'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/position_geometry_heldout'))
    parser.add_argument('--group', choices=['1', '2'], default='2')
    parser.add_argument('--dimension', type=int, default=3)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, SymLogNorm

    values = np.full((len(RATS), 2, 2), np.nan)
    rows, provenance = [], []
    for i, rat in enumerate(RATS):
        for j, second in enumerate(PAIRS):
            path = find_result(args.data_root, rat, second, args.group, args.dimension)
            provenance.append(dict(rat=rat, comparison=second, path=str(path) if path else '',
                                   status='complete' if path else 'missing'))
            if path is None:
                continue
            values[i, j], scores = read_pair(path, second)
            for (source, target), score in scores.items():
                rows.append(dict(rat=rat, comparison=second, source=source, target=target,
                                 r2=score, percent=100 * score, source_directory=str(path)))
    if not np.isfinite(values).any():
        raise ValueError('No completed held-out results found.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, records in [('directional_scores.csv', rows), ('provenance.csv', provenance)]:
        with (args.output_dir / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    finite = values[np.isfinite(values)] * 100
    low, high = min(float(finite.min()), 0.), max(float(finite.max()), 1.)
    # Held-out R² can be arbitrarily negative. Use a symmetric log scale
    # when extrapolation would otherwise obscure scores near zero.
    limit = max(abs(low), high)
    norm = SymLogNorm(linthresh=100, vmin=-limit, vmax=limit) if low < 0 else Normalize(0, high)
    cmap = plt.get_cmap('RdBu' if low < 0 else 'Blues').copy()
    cmap.set_bad('#eeeeee')
    fig, axes = plt.subplots(len(RATS), 2, figsize=(7, 15), layout='constrained', squeeze=False)
    for i, rat in enumerate(RATS):
        for j, label in enumerate(LABELS):
            image = draw_panel(axes[i, j], values[i, j], label, norm, cmap)
            axes[i, j].set_ylabel('rat' + rat + '\nSession')
            axes[i, j].set_xlabel('Session')
    fig.colorbar(image, ax=axes.ravel().tolist(), label='Held-out CEBRA linear R² × 100', shrink=.7)
    fig.suptitle(f'Position geometry · group {args.group} · {args.dimension} latents')
    for ext in ('png', 'svg'):
        fig.savefig(args.output_dir / f'per_rat_heatmaps.{ext}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6), layout='constrained')
    for j, label in enumerate(LABELS):
        valid = np.isfinite(values[:, j, 0])
        mean = values[valid, j].mean(axis=0) if valid.any() else [np.nan, np.nan]
        image = draw_panel(axes[j], mean, label, norm, cmap)
        axes[j].set_title(f'An vs {label} · n={valid.sum()}')
        axes[j].set_xlabel('Session')
        axes[j].set_ylabel('Session')
    fig.colorbar(image, ax=axes.tolist(), label='Held-out CEBRA linear R² × 100')
    fig.suptitle('Equal-weight rat mean · directional R² averaged\nSymmetric log color scale')
    for ext in ('png', 'svg'):
        fig.savefig(args.output_dir / f'mean_heatmaps.{ext}', dpi=180)
    plt.close(fig)
    print(f'Saved {args.output_dir}; completed rats: ' + ', '.join(
        f'{label}={np.isfinite(values[:, j, 0]).sum()}' for j, label in enumerate(LABELS)))


if __name__ == '__main__':
    main()

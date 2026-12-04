"""Train An-1 only and compare with existing An position embeddings.

Uses the preprocessing, fit/selection procedure, position matching and CEBRA
linear R2 of pos_consistencyAB. No An model is trained or transformed again.
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from pos_consistencyAB import fit_best, match_positions, parameter_sets, write_csv


def resolve_reference(path, animal, dimension, parameter_group='2'):
    """Find one animal/group/dimension result anywhere under the supplied root.

    Accept position_consistency_results, a job directory, or an exact result
    directory. Never choose a latest result silently when several exist.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError('An reference search directory does not exist: %s' % path)
    if (path / 'manifest.json').is_file():
        return path
    matches = sorted(p for p in path.rglob('%s_group%s_dim%d_*' % (animal, parameter_group, dimension))
                     if p.is_dir() and (p / 'manifest.json').is_file())
    if len(matches) != 1:
        candidates = '\n'.join('  '+str(p) for p in matches) or '  (none)'
        raise ValueError('Expected exactly one %s group-%s dim-%d result under %s; found %d.\n%s\n'
                         'Use --reference-an with the exact desired directory if necessary.' %
                         (animal, parameter_group, dimension, path, len(matches), candidates))
    return matches[0]


def load_reference(path, animal, dimension, repeats, prepared, min_speed, parameter_group='2'):
    manifest = json.loads((path / 'manifest.json').read_text())
    config = manifest['config']
    expected = dict(parameter_sets()[parameter_group][animal], model_architecture='offset10-model',
                    batch_size=512, output_dimension=dimension, conditional='time_delta',
                    num_hidden_units=32, time_offsets=1)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError('Saved An configuration mismatch: %s=%r; expected %r.' %
                             (key, config.get(key), value))
    if manifest['repeats'] != repeats:
        raise ValueError('Saved An used %d fits, but An-1 requested %d. Use the same number.' %
                         (manifest['repeats'], repeats))
    metadata = manifest.get('metadata') or {}
    if metadata.get('parameter_set_name') != animal or metadata.get('parameter_group') not in (parameter_group, 'both'):
        raise ValueError('Reference metadata does not identify the requested animal/group %s.' % parameter_group)
    if metadata.get('prepared') != prepared or metadata.get('min_speed') != min_speed:
        raise ValueError('Prepared/min-speed settings must match the saved An preprocessing.')
    selected = {}
    for name in ['An', 'An_shuffled']:
        with np.load(path / (name + '_embedding.npz'), allow_pickle=False) as archive:
            embedding = archive['embedding'].copy()
            position = archive['position'].copy()
        if (embedding.ndim != 2 or embedding.shape[1] != dimension or
                position.shape != (len(embedding), 2) or
                not np.isfinite(embedding).all() or not np.isfinite(position).all()):
            raise ValueError('Invalid saved embedding/positions for %s.' % name)
        if not (path / (name + '_selected.json')).is_file():
            raise ValueError('Missing selected-model metadata for %s.' % name)
        run_files = sorted((path / 'all_runs' / name).glob('run_*.npz'))
        if len(run_files) != repeats:
            raise ValueError('Expected %d saved %s run archives; found %d.' %
                             (repeats, name, len(run_files)))
        selected[name] = (embedding, position)
    if not np.array_equal(selected['An'][1], selected['An_shuffled'][1]):
        raise ValueError('Real/shuffled An archives have different position rows.')
    return manifest, selected


def run_analysis(reference, reference_manifest, saved, session, output, animal,
                 repeats=20, device='cuda', max_distance=2., min_pairs=100, metadata=None, parameter_group='2'):
    from cebra.integrations.sklearn.metrics import consistency_score
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    config = dict(reference_manifest['config'], device=device)
    x, y, moving = session
    ia, ip0, distances = match_positions(saved['An'][1], y[moving], max_distance,
                                         max(min_pairs, config['output_dimension'] + 2))
    ip = np.flatnonzero(moving)[ip0]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=config, parameter_group=parameter_group, animal=animal, repeats=repeats,
                    seed=reference_manifest['seed'], reference_An_directory=str(reference),
                    reference_manifest=reference_manifest, reused=['An', 'An_shuffled'],
                    trained=['Anminus1', 'Anminus1_shuffled'], max_match_distance=max_distance,
                    matched_samples=len(ia),
                    matching='mutual nearest x/y; same method as An/B1 comparison',
                    score='CEBRA linear regression R2 on position-matched samples; in-sample',
                    control='fixed neural-row permutation for training; transform original neural rows',
                    geometry_pairing='Pair An and Anminus1 by zero-based run index',
                    population_note='An population is reused unchanged; An-1 population is supplied by its trace file. No cell registration is inferred.',
                    metadata=metadata)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(output / 'position_matches.npz', index_An=ia, index_Anminus1=ip,
                        distance=distances, position_An=saved['An'][1][ia], position_Anminus1=y[ip])
    # Copy saved embeddings (not weights) so this output remains self-contained
    # for scoring and geometry, without fitting or transforming An again.
    for name in ['An', 'An_shuffled']:
        for suffix in ['_embedding.npz', '_selected.json', '_training_permutation.npy']:
            shutil.copy2(reference / (name + suffix), output / (name + suffix))
        shutil.copytree(reference / 'all_runs' / name, output / 'all_runs' / name)
    with (reference / 'training_losses.csv').open(newline='') as stream:
        losses = [row for row in csv.DictReader(stream) if row['model'] in ('An', 'An_shuffled')]
    embeddings = {name: values[0] for name, values in saved.items()}
    seed = reference_manifest['seed']
    for name, shuffled, offset in [('Anminus1', False, repeats),
                                    ('Anminus1_shuffled', True, 3 * repeats)]:
        embedding, records = fit_best(x, y, config, repeats, seed + offset,
                                       output, name, shuffled)
        embeddings[name] = embedding
        np.savez_compressed(output / (name + '_embedding.npz'), embedding=embedding, position=y)
        losses.extend(records)
        write_csv(output / 'training_losses.csv', losses, ['model', 'run', 'seed', 'final_loss'])
    names = ['An', 'Anminus1', 'An_shuffled', 'Anminus1_shuffled']
    aligned = [embeddings[name][ia if name.startswith('An_') or name == 'An' else ip]
               for name in names]
    scores, pairs, _ = consistency_score(embeddings=aligned, between='runs')
    matrix = np.full((4, 4), np.nan)
    rows = []
    for score, (source, target) in zip(scores, pairs):
        source, target = int(source), int(target)
        matrix[source, target] = score
        rows.append(dict(source=names[source], target=names[target], r2=float(score),
                         percent=float(100 * score), n_matches=len(ia)))
    write_csv(output / 'consistency_pairs.csv', rows, ['source', 'target', 'r2', 'percent', 'n_matches'])
    write_csv(output / 'consistency_matrix.csv',
              [dict(source=name, **dict(zip(names, row))) for name, row in zip(names, matrix)],
              ['source'] + names)
    labels = ['An', 'An-1', 'An_shuffled', 'An-1_shuffled']
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix * 100, vmin=0, vmax=100, cmap='Blues')
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(labels, rotation=35, ha='right'); ax.set_yticklabels(labels)
    ax.set_xlabel('Target embedding'); ax.set_ylabel('Source embedding')
    ax.set_title('Within-animal position consistency: An vs An-1')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, '—' if i == j else '%.1f' % (100 * matrix[i, j]),
                    ha='center', va='center', color='white' if matrix[i, j] > .6 else 'black')
    fig.colorbar(image, ax=ax, label='Consistency (R² × 100)')
    fig.tight_layout()
    for extension in ['png', 'svg']:
        fig.savefig(output / ('consistency_heatmap.' + extension), dpi=180)
    plt.close(fig)
    return matrix

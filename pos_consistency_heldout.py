"""Held-out spatial consistency using the existing position analysis conventions."""
import fcntl
import gc
import json
import os
import random
import shutil
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

from pos_consistencyAB import array_digest, atomic_archive, match_positions, prepare_session, write_csv

STREAM = 'position_consistency_heldout_v1'
PARTITIONS = ('train', 'test')


@dataclass
class Session:
    traces: dict
    positions: dict
    frames: dict

    def fingerprint(self):
        return {key: [array_digest(a) for a in (self.traces[key], self.positions[key], self.frames[key])]
                for key in PARTITIONS}


def split_session(trace, position, prepared, min_speed, test_fraction):
    """Split on the original neural clock before smoothing or filtering positions."""
    from ca_velocity import ca_velocity
    from smoothpos import smoothpos

    trace, position = np.asarray(trace), np.asarray(position)
    if trace.ndim != 2 or position.ndim != 2:
        raise ValueError('Trace and position must be two-dimensional arrays.')
    n = trace.shape[0 if prepared else 1]
    if prepared:
        if len(position) != n:
            raise ValueError('Prepared traces and positions must have the same number of frames.')
    elif (len(position) + 1) // 2 < n:
        raise ValueError('Downsampled position is shorter than neural data.')
    cut = int(n * (1 - test_fraction))
    session = Session({}, {}, {})
    for key, (start, stop) in zip(PARTITIONS, ((0, cut), (cut, n))):
        if prepared:
            x, y = trace[start:stop], position[start:stop]
            frames = np.arange(start, stop)
        else:
            raw_position = position[2 * start:2 * stop]
            if raw_position.ndim != 2 or raw_position.shape[1] != 3 or not np.isfinite(raw_position).all():
                raise ValueError('Expected finite raw position columns time, x, y.')
            block_positions = smoothpos(raw_position.astype(float))[::2, 1:]
            keep = np.flatnonzero(ca_velocity(block_positions) >= min_speed) + 1
            x, y = trace[:, start:stop].T[keep], block_positions[keep]
            frames = start + keep
        x, y = prepare_session(x, y, prepared=True)
        session.traces[key], session.positions[key], session.frames[key] = x, y, frames
    return session


def partition_archive(output, name, session):
    atomic_archive(output / f'{name}_partitions.npz',
                   **{f'position_{key}': session.positions[key] for key in PARTITIONS},
                   **{f'frame_{key}': session.frames[key] for key in PARTITIONS})


def read_partition(path, name):
    with np.load(path / f'{name}_partitions.npz', allow_pickle=False) as data:
        frame = {key: data[f'frame_{key}'] for key in PARTITIONS}
        position = {key: data[f'position_{key}'] for key in PARTITIONS}
    for key in PARTITIONS:
        if (len(frame[key]) < 20 or not np.all(np.diff(frame[key]) > 0)
                or position[key].shape != (len(frame[key]), 2) or not np.isfinite(position[key]).all()):
            raise ValueError(f'Invalid {name} {key} partition in {path}')
    if frame['train'][-1] >= frame['test'][0]:
        raise ValueError(f'Overlapping or out-of-order {name} partitions in {path}')
    return Session({}, position, frame)


def run_dir(output, name):
    return output / 'all_runs' / name


def read_runs(output, name, session, manifest, seed):
    results = {}
    dimension = manifest['config']['output_dimension']
    for run in range(manifest['repeats']):
        filename = run_dir(output, name) / f'run_{run:03d}.npz'
        if not filename.is_file():
            continue
        with np.load(filename, allow_pickle=False) as data:
            loss = float(data['final_loss'])
            if (str(data['stream']) != STREAM or str(data['model']) != name
                    or int(data['run']) != run or int(data['seed']) != seed + run or not np.isfinite(loss)):
                raise ValueError(f'Unexpected run metadata in {filename}')
            z = {key: data[f'embedding_{key}'] for key in PARTITIONS}
            for key in PARTITIONS:
                if (z[key].shape != (len(session.positions[key]), dimension)
                        or not np.isfinite(z[key]).all()
                        or not np.array_equal(data[f'frame_{key}'], session.frames[key])):
                    raise ValueError(f'Invalid {key} embedding or frame indices in {filename}')
        results[run] = (loss, z)
    return results


def best_run(results):
    return min(results, key=lambda run: (results[run][0], run))


def fit_runs(output, name, session, manifest, seed, shuffled):
    import torch
    from cebra import CEBRA

    directory = run_dir(output, name)
    directory.mkdir(parents=True, exist_ok=True)
    results = read_runs(output, name, session, manifest, seed)
    repeats = manifest['repeats']
    best = best_run(results) if results else None
    if best is not None and not (directory / f'run_{best:03d}.pt').is_file():
        raise ValueError(f'Missing selected checkpoint for completed {name} run {best} in {directory}')
    print(f'{name}: reusing {len(results)}/{repeats} completed fits', flush=True)
    x, y = session.traces['train'], session.positions['train']
    order = np.random.default_rng(seed).permutation(len(x)) if shuffled else np.arange(len(x))
    atomic_archive(output / f'{name}_training_permutation.npz', order=order,
                   original_frame=session.frames['train'][order])
    x_fit = x[order] if shuffled else x
    for run in range(repeats):
        if run in results:
            continue
        random.seed(seed + run)
        np.random.seed(seed + run)
        torch.manual_seed(seed + run)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + run)
        model = CEBRA(**manifest['config']).fit(x_fit, y)
        loss = float(model.state_dict_['loss'][-1])
        z = {key: model.transform(session.traces[key]) for key in PARTITIONS}
        if not np.isfinite(loss) or any(
            z[key].shape != (len(session.positions[key]), manifest['config']['output_dimension'])
            or not np.isfinite(z[key]).all() for key in PARTITIONS
        ):
            raise ValueError(f'Invalid loss or embeddings for {name} run {run}')
        if best is None or (loss, run) < (results[best][0], best):
            # Commit weights before the run archive. The archive marks a completed run.
            checkpoint = directory / f'run_{run:03d}.pt'
            temporary = checkpoint.with_suffix('.pt.tmp')
            model.save(str(temporary))
            os.replace(temporary, checkpoint)
            best = run
        atomic_archive(directory / f'run_{run:03d}.npz', stream=STREAM, model=name, run=run,
                       seed=seed + run, final_loss=loss, embedding_train=z['train'], embedding_test=z['test'],
                       frame_train=session.frames['train'], frame_test=session.frames['test'])
        results[run] = (loss, z)
        print(f'{name} run {run + 1}/{repeats}: training loss {loss:.6g}', flush=True)
        del model
        gc.collect()
    checkpoint = directory / f'run_{best:03d}.pt'
    selected = output / f'{name}.pt'
    # A hard link keeps the selected model available without a second copy.
    # Retry is safe if a job stopped between creating the link and publishing it.
    temporary = selected.with_suffix('.pt.tmp')
    temporary.unlink(missing_ok=True)
    if not selected.exists() or not selected.samefile(checkpoint):
        os.link(checkpoint, temporary)
        os.replace(temporary, selected)
    for older in directory.glob('run_*.pt'):
        if older != checkpoint:
            older.unlink()
    return results


def score_mapping(source, target, source_match, target_match):
    x_train = source['train'][source_match['train']]
    y_train = target['train'][target_match['train']]
    x_test = source['test'][source_match['test']]
    y_test = target['test'][target_match['test']]
    return float(LinearRegression().fit(x_train, y_train).score(x_test, y_test))


def export_scores(output, names, runs, indices, counts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    selected = {name: best_run(runs[name]) for name in names}
    rows, per_run = [], []
    matrix = np.full((len(names), len(names)), np.nan)

    def row(i, j, source_run, target_run):
        source, target = names[i], names[j]
        r2 = score_mapping(runs[source][source_run][1], runs[target][target_run][1],
                           indices[i % 2], indices[j % 2])
        return dict(source=source, target=target, source_run=source_run, target_run=target_run,
                    r2=r2, percent=100 * r2, n_matches=counts['test'],
                    n_train_matches=counts['train'], n_test_matches=counts['test'])

    for i, j in permutations(range(len(names)), 2):
        result = row(i, j, selected[names[i]], selected[names[j]])
        matrix[i, j] = result['r2']
        rows.append(result)
        per_run.extend(row(i, j, run, run) for run in sorted(runs[names[i]]))
    write_csv(output / 'consistency_pairs.csv', rows, list(rows[0]))
    write_csv(output / 'consistency_runs.csv', per_run, list(rows[0]))
    write_csv(output / 'consistency_matrix.csv',
              [dict(source=name, **dict(zip(names, values))) for name, values in zip(names, matrix)],
              ('source', *names))

    fig, ax = plt.subplots(figsize=(7, 6))
    low = min(0.0, np.nanmin(matrix) * 100)
    image = ax.imshow(matrix * 100, vmin=low, vmax=100, cmap='Blues' if low == 0 else 'coolwarm')
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha='right')
    ax.set_yticklabels(names)
    ax.set(xlabel='Target embedding', ylabel='Source embedding',
           title=f'Held-out position consistency · An vs {names[1]}')
    for i in range(len(names)):
        for j in range(len(names)):
            label = '—' if i == j else f'{100 * matrix[i, j]:.1f}'
            ax.text(j, i, label, ha='center', va='center',
                    color='white' if i != j and image.norm(100 * matrix[i, j]) > .82 else 'black')
    fig.colorbar(image, ax=ax, label='Held-out R² × 100')
    fig.tight_layout()
    for extension in ('png', 'svg'):
        fig.savefig(output / f'consistency_heatmap.{extension}', dpi=180)
    plt.close(fig)


def run_analysis(output, second_name, sessions, manifest, resume, reference=None):
    names = ('An', second_name, 'An_shuffled', f'{second_name}_shuffled')
    manifest = dict(manifest, stream=STREAM, sessions=['An', second_name],
                    reference_An_directory=str(reference) if reference else None,
                    input_fingerprints={name: s.fingerprint() for name, s in sessions.items() if s.traces},
                    score='Directional linear regression fitted on train matches, scored on test matches',
                    control='Fixed training neural-row permutation; original rows transformed in both partitions')
    reused_runs = {}
    if reference:
        for i in (0, 2):
            name = names[i]
            seed = manifest['seed'] + i * manifest['repeats']
            reused_runs[name] = read_runs(reference, name, sessions['An'], manifest, seed)
            if len(reused_runs[name]) != manifest['repeats']:
                raise ValueError(f'Incomplete held-out {name} fits in {reference}')
    output.mkdir(parents=True, exist_ok=resume)
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f'Another process is already writing {output}') from error
        manifest_file = output / 'manifest.json'
        if resume:
            if json.loads(manifest_file.read_text()) != manifest:
                raise ValueError(f'Resume configuration, reference, or inputs differ from {manifest_file}')
        else:
            temporary = output / 'manifest.json.tmp'
            temporary.write_text(json.dumps(manifest, indent=2) + '\n')
            os.replace(temporary, manifest_file)
        print(f'Results directory: {output}', flush=True)
        for name, session in sessions.items():
            partition_archive(output, name, session)
        indices = ({}, {})
        matches, counts = {}, {}
        minimum = max(manifest['min_pairs'], manifest['config']['output_dimension'] + 2)
        for key in PARTITIONS:
            a, b = (sessions[name].positions[key] for name in ('An', second_name))
            try:
                ia, ib, distance = match_positions(a, b, manifest['max_match_distance'], minimum)
            except ValueError as error:
                raise ValueError(f'{key} partition: {error}') from error
            indices[0][key], indices[1][key] = ia, ib
            counts[key] = len(ia)
            matches[f'distance_{key}'] = distance
            for name, idx in (('An', ia), (second_name, ib)):
                matches[f'index_{name}_{key}'] = idx
                matches[f'frame_{name}_{key}'] = sessions[name].frames[key][idx]
                matches[f'position_{name}_{key}'] = sessions[name].positions[key][idx]
            print(f'{key} position matches: {len(ia)}', flush=True)
        atomic_archive(output / 'position_matches.npz', **matches)

        runs = {}
        losses = []
        for i, name in enumerate(names):
            session = sessions[('An', second_name)[i % 2]]
            seed = manifest['seed'] + i * manifest['repeats']
            if name in reused_runs:
                runs[name] = reused_runs[name]
                destination = run_dir(output, name)
                destination.mkdir(parents=True, exist_ok=True)
                for run in runs[name]:
                    filename = f'run_{run:03d}.npz'
                    temporary = destination / (filename + '.tmp')
                    shutil.copyfile(run_dir(reference, name) / filename, temporary)
                    os.replace(temporary, destination / filename)
                shutil.copyfile(reference / f'{name}_training_permutation.npz',
                                output / f'{name}_training_permutation.npz')
            else:
                runs[name] = fit_runs(output, name, session, manifest, seed, shuffled=i >= 2)
            for run, (loss, _) in sorted(runs[name].items()):
                losses.append(dict(model=name, run=run, seed=seed + run, final_loss=loss))
            best = best_run(runs[name])
            best_loss, z = runs[name][best]
            atomic_archive(output / f'{name}_embedding.npz', run=best, final_loss=best_loss,
                           **{f'embedding_{key}': z[key] for key in PARTITIONS},
                           **{f'position_{key}': session.positions[key] for key in PARTITIONS},
                           **{f'frame_{key}': session.frames[key] for key in PARTITIONS})
            (output / f'{name}_selected.json').write_text(json.dumps(
                dict(model=name, run=best, seed=seed + best, final_loss=best_loss), indent=2))
            write_csv(output / 'training_losses.csv', losses, ['model', 'run', 'seed', 'final_loss'])
        export_scores(output, names, runs, indices, counts)

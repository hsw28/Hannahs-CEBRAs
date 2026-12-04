"""Within-animal An/B1 position consistency with independently fitted controls."""
import csv
import gc
import os
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def parameter_sets():
    rats = ['0222', '0307', '0313', '0314', '0816']
    groups = [
        [(5e-7, 1e-9, 60000, 'euclidean'), (5e-7, 1e-9, 120000, 'cosine'),
         (7.5e-5, 1.5, 200000, 'cosine'), (2e-4, 1e-9, 200000, 'cosine'),
         (7.5e-4, 1e-9, 240000, 'cosine')],
        [(5.5e-5, 1e-9, 25000, 'cosine'), (0.000622, 1.33, 21000, 'cosine'),
         (0.00055, 0.95, 26500, 'cosine'), (0.001, 1e-9, 30000, 'cosine'),
         (0.001, 0.15, 18000, 'cosine')],
    ]
    return {str(i + 1): {'set' + rat: dict(learning_rate=lr, min_temperature=temp,
            max_iterations=n, distance=distance, temperature_mode='auto')
            for rat, (lr, temp, n, distance) in zip(rats, group)}
            for i, group in enumerate(groups)}


def prepare_session(trace, position, prepared=False, min_speed=4):
    """Default MATLAB convention: cells x time; position rows = time,x,y at 2x rate."""
    from smoothpos import smoothpos
    from ca_velocity import ca_velocity
    trace, position = np.asarray(trace), np.asarray(position)
    if trace.ndim != 2 or position.ndim != 2:
        raise ValueError('Trace and position must be two-dimensional arrays.')
    if prepared:
        if position.shape[1] != 2:
            raise ValueError('Prepared positions must be samples x 2 (x,y).')
    else:
        trace = trace.T
        if position.shape[1] != 3:
            raise ValueError('Raw positions must have columns time,x,y.')
        if not np.isfinite(position).all():
            raise ValueError('Raw positions contain nonfinite values; clean before smoothing.')
        position = smoothpos(position.astype(float))[:, 1:][::2]
        if len(position) < len(trace):
            raise ValueError('Downsampled position is shorter than neural data.')
        position = position[:len(trace)]
        # Keep the contiguous recording for CEBRA. Use speed only as a
        # scoring mask; deleting rows would create false temporal neighbors.
        moving = np.zeros(len(position), dtype=bool)
        keep = np.flatnonzero(ca_velocity(position) >= min_speed) + 1
        moving[keep[keep < len(moving)]] = True
    if len(trace) != len(position) or len(trace) < 20:
        raise ValueError('Need matching neural/position lengths and at least 20 samples.')
    if not np.isfinite(trace).all() or not np.isfinite(position).all():
        raise ValueError('Neural data and positions must be finite.')
    if prepared:
        moving = np.ones(len(trace), dtype=bool)
    return (np.asarray(trace, dtype=np.float32),
            np.asarray(position, dtype=np.float32), moving)


def match_positions(a, b, max_distance, min_pairs):
    """Mutual nearest x/y samples: one-to-one, no latent centroids or interpolation."""
    distance, b_index = cKDTree(b).query(a)
    _, a_index = cKDTree(a).query(b)
    ia = np.flatnonzero((a_index[b_index] == np.arange(len(a))) & (distance <= max_distance))
    if len(ia) < min_pairs:
        raise ValueError('Only %d mutual position matches; need %d. Check coordinate registration, '
                         'spatial overlap and --max-match-distance.' % (len(ia), min_pairs))
    return ia, b_index[ia], distance[ia]


def array_digest(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(str((array.shape, array.dtype)).encode() + array.tobytes()).hexdigest()


def atomic_archive(path, **arrays):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(str(temporary), str(path))


def saved_runs(path, name, y, dimension, repeats, seed, shuffled):
    records, best_embedding, best_loss = {}, None, np.inf
    for run in range(repeats):
        file = path / 'all_runs' / name / ('run_%03d.npz' % run)
        if not file.exists():
            continue
        try:
            with np.load(file, allow_pickle=False) as saved:
                embedding = saved['embedding']
                loss = float(saved['final_loss'])
                valid = (int(saved['run']) == run and int(saved['seed']) == seed + run
                         and str(saved['model']) == name and bool(saved['shuffled']) == shuffled
                         and np.array_equal(saved['position'], y)
                         and embedding.shape == (len(y), dimension)
                         and np.isfinite(embedding).all() and np.isfinite(loss))
                if not valid:
                    raise ValueError('Saved run metadata, positions, or dimensions do not match: %s' % file)
                records[run] = dict(model=name, run=run, seed=seed + run, final_loss=loss)
                if loss < best_loss:
                    best_embedding, best_loss = embedding.copy(), loss
        except (OSError, EOFError, KeyError) as error:
            raise ValueError('Unreadable run archive %s; inspect it before resuming.' % file) from error
    return records, best_embedding


def fit_best(x, y, config, repeats, seed, path, name, shuffled, resume=False):
    import torch
    from cebra import CEBRA
    best_loss, best_embedding, records = np.inf, None, []
    # One fixed permutation per session/control, matching the conditioning procedure.
    permutation = np.random.default_rng(seed).permutation(len(x)) if shuffled else np.arange(len(x))
    training_x = x[permutation]
    permutation_path = path / (name + '_training_permutation.npy')
    if resume and permutation_path.exists():
        if not np.array_equal(np.load(permutation_path), permutation):
            raise ValueError('Saved training permutation differs for ' + name)
    else:
        np.save(permutation_path, permutation)
    runs_path = path / 'all_runs' / name
    runs_path.mkdir(parents=True, exist_ok=resume)
    cached = {}
    if resume:
        cached, best_embedding = saved_runs(path, name, y, config['output_dimension'], repeats, seed, shuffled)
        if cached:
            winner = min(cached, key=lambda run: cached[run]['final_loss'])
            selected_path = path / (name + '_selected.json')
            try:
                selected = json.loads(selected_path.read_text())
            except (OSError, ValueError):
                selected = None
            if selected == cached[winner] and (path / (name + '.pt')).exists():
                best_loss = cached[winner]['final_loss']
            else:
                # An older job may have died between saving the run archive and
                # saving selected weights. Refit only that winner to repair it.
                print('Repairing selected model checkpoint for ' + name, flush=True)
                del cached[winner]
                best_embedding = None
        print('%s: reusing %d/%d completed fits' % (name, len(cached), repeats), flush=True)
    for run in range(repeats):
        if run in cached:
            records.append(cached[run])
            continue
        run_seed = seed + run
        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_seed)
        model = CEBRA(**config)  # Fresh instance: never retain references to a refitted model.
        model.fit(training_x, y)
        loss = float(model.state_dict_['loss'][-1])
        if not np.isfinite(loss):
            raise ValueError('%s run %d produced nonfinite loss.' % (name, run))
        records.append(dict(model=name, run=run, seed=run_seed, final_loss=loss))
        # Save every fit before selection; rows correspond to original neural data
        # and positions, including for models trained on shuffled neural rows.
        embedding = model.transform(x)
        atomic_archive(runs_path / ('run_%03d.npz' % run),
                            embedding=embedding, position=y, run=run,
                            seed=run_seed, final_loss=loss, model=name,
                            shuffled=shuffled)
        if loss < best_loss:
            best_loss = loss
            weight_path = path / (name + '.pt')
            temporary_weight = path / (name + '.tmp.pt')
            model.save(str(temporary_weight))
            os.replace(str(temporary_weight), str(weight_path))
            # Transform original neural rows, as in the conditioning shuffled-model control.
            best_embedding = embedding
            selected_path = path / (name + '_selected.json')
            temporary_selected = selected_path.with_name(selected_path.name + '.tmp')
            temporary_selected.write_text(json.dumps(records[-1], indent=2))
            os.replace(str(temporary_selected), str(selected_path))
        print('%s run %d/%d: loss %.6g; best %.6g' % (name, run + 1, repeats, loss, best_loss), flush=True)
        del model
        gc.collect()
    if resume and records:
        winner_record = min(records, key=lambda row: row['final_loss'])
        selected = json.loads((path / (name + '_selected.json')).read_text())
        if selected != winner_record:
            # GPU nondeterminism during repair can change which run wins.
            # Fail rather than label mismatched selected weights as the winner.
            raise ValueError('Checkpoint repair changed the winner for %s; resume again to repair the new winner.' % name)
    return best_embedding, records


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_analysis(sessions, config, output, repeats=20, seed=42, max_distance=2., min_pairs=100,
                 metadata=None, resume=False, only_models=None):
    from cebra.integrations.sklearn.metrics import consistency_score
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    names = ['An', 'B1', 'An_shuffled', 'B1_shuffled']
    if only_models and not resume:
        raise ValueError('--only-models requires --resume-from.')
    if resume:
        previous = json.loads((output / 'manifest.json').read_text())
        for key, value in [('config', config), ('repeats', repeats), ('seed', seed),
                           ('max_match_distance', max_distance)]:
            if previous.get(key) != value:
                raise ValueError('Resume configuration mismatch: ' + key)
        old_metadata = previous.get('metadata') or {}
        for key in ['parameter_set_name', 'prepared', 'min_speed']:
            if key in old_metadata and old_metadata[key] != (metadata or {}).get(key):
                raise ValueError('Resume metadata mismatch: ' + key)
        fingerprints = [[array_digest(a) for a in session] for session in sessions]
        if 'input_fingerprints' in previous and previous['input_fingerprints'] != fingerprints:
            raise ValueError('Resume inputs differ from original inputs.')
        # Validate every archive before modifying the existing output directory.
        for k, name in enumerate(names):
            cached, _ = saved_runs(output, name, sessions[k % 2][1],
                                   config['output_dimension'], repeats, seed + k * repeats, k >= 2)
            if only_models and name not in only_models:
                selected_file = output / (name + '_selected.json')
                expected = min(cached.values(), key=lambda row: row['final_loss']) if cached else None
                if (len(cached) != repeats or not selected_file.exists()
                        or json.loads(selected_file.read_text()) != expected
                        or not (output / (name + '.pt')).exists()):
                    raise ValueError('%s is incomplete; include it in --only-models or omit that option.' % name)
        if 'input_fingerprints' not in previous:
            print('Legacy output: neural inputs have no saved hashes; use the original input files.', flush=True)
    output.mkdir(parents=True, exist_ok=resume)
    mask_a, mask_b = sessions[0][2], sessions[1][2]
    ia0, ib0, distance = match_positions(sessions[0][1][mask_a], sessions[1][1][mask_b], max_distance,
                                         max(min_pairs, config['output_dimension'] + 2))
    ia, ib = np.flatnonzero(mask_a)[ia0], np.flatnonzero(mask_b)[ib0]
    manifest = dict(config=config, repeats=repeats, seed=seed, max_match_distance=max_distance,
                    matched_samples=len(ia), matching='mutual nearest x/y among speed-qualified samples; full contiguous recordings used for CEBRA',
                    score='CEBRA linear regression R2 on position-matched individual samples; in-sample',
                    control='fixed neural-row permutation for training; transform original neural rows',
                    all_run_embeddings='all_runs/{model}/run_{run:03d}.npz; zero-based run indices',
                    geometry_pairing='Pair An and B1 by run index, likewise shuffled controls; independent seeds',
                    input_fingerprints=[[array_digest(a) for a in session] for session in sessions],
                    metadata=metadata)
    if not resume:
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(output / 'position_matches.npz', index_An=ia, index_B1=ib,
                        distance=distance, position_An=sessions[0][1][ia], position_B1=sessions[1][1][ib])
    names = ['An', 'B1', 'An_shuffled', 'B1_shuffled']
    aligned, losses = [], []
    for k, name in enumerate(names):
        session = k % 2
        x, y = sessions[session][:2]
        embedding, records = fit_best(x, y, config, repeats, seed + k * repeats,
                                       output, name, k >= 2, resume=resume)
        np.savez_compressed(output / (name + '_embedding.npz'), embedding=embedding, position=y)
        aligned.append(embedding[ia if session == 0 else ib])
        losses.extend(records)
        write_csv(output / 'training_losses.csv', losses, ['model', 'run', 'seed', 'final_loss'])
    # Correspondence is established above. "runs" bypasses CEBRA's 1D-only label alignment.
    scores, pairs, _ = consistency_score(embeddings=aligned, between='runs')
    matrix = np.full((4, 4), np.nan)
    rows = []
    for score, (source, target) in zip(scores, pairs):
        source, target = int(source), int(target)
        matrix[source, target] = score
        rows.append(dict(source=names[source], target=names[target], r2=float(score),
                         percent=float(score * 100), n_matches=len(ia)))
    write_csv(output / 'consistency_pairs.csv', rows, ['source', 'target', 'r2', 'percent', 'n_matches'])
    write_csv(output / 'consistency_matrix.csv', [dict(source=name, **dict(zip(names, row)))
              for name, row in zip(names, matrix)], ['source'] + names)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix * 100, vmin=0, vmax=100, cmap='Blues')
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(names, rotation=35, ha='right'); ax.set_yticklabels(names)
    ax.set_xlabel('Target embedding'); ax.set_ylabel('Source embedding')
    ax.set_title('Within-animal position consistency: An vs B1')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, '—' if i == j else '%.1f' % (100 * matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] > .6 else 'black')
    fig.colorbar(image, ax=ax, label='Consistency (R² × 100)')
    fig.tight_layout()
    for extension in ['png', 'svg']:
        fig.savefig(output / ('consistency_heatmap.' + extension), dpi=180)
    plt.close(fig)
    return matrix

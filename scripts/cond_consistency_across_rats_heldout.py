#!/usr/bin/env python3
"""Held-out Figure 4 model/embedding pipeline.

Fits independent CEBRA models for A1, A(n), B1 and B2 for one rat, using a
randomized complete-trial split.  It saves the fitted models and held-out
embeddings so Figure 4 consistency, geometry, Procrustes and decoder analyses
all use the same held-out data.
"""
import argparse
import json
import random
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


RAT_PARAMS = {
    '0222': dict(learning_rate=.0055, min_temperature=1.5, max_iterations=77000, distance='euclidean', temp_mode='constant'),
    '0307': dict(learning_rate=.0025, min_temperature=4., max_iterations=70000, distance='euclidean', temp_mode='constant'),
    '0313': dict(learning_rate=.0035, min_temperature=1.67, max_iterations=20000, distance='cosine', temp_mode='auto'),
    '0314': dict(learning_rate=.0075, min_temperature=1.67, max_iterations=18000, distance='euclidean', temp_mode='constant'),
    '0816': dict(learning_rate=.0095, min_temperature=2.66, max_iterations=25000, distance='cosine', temp_mode='constant'),
}
SESSIONS = ('A1', 'An', 'B1', 'B2')


def bin_labels(raw, divisions):
    raw = np.asarray(raw, dtype=float).reshape(-1)
    if divisions == 2:
        return np.where((raw >= 1) & (raw <= 6), 1.,
                        np.where((raw >= 7) & (raw <= 10), 2., 0.))
    if divisions == 5:
        return np.where((raw >= 1) & (raw <= 10), (raw - 1.) // 2. + 1., 0.)
    raise ValueError('divisions must be 2 or 5')


def load_session(data_dir, session, divisions):
    import cebra
    x = np.asarray(cebra.load_data(file=str(data_dir / ('trace' + session + '.mat')))).T
    raw = np.asarray(cebra.load_data(file=str(data_dir / ('eyeblink' + session + '.mat'))))[0, :].reshape(-1)
    if len(x) != len(raw):
        raise ValueError(f'{session}: trace/label length mismatch: {len(x)} vs {len(raw)}')
    keep = raw > 0
    x, raw = x[keep].astype('float32'), raw[keep]
    # Some recordings begin a few milliseconds late, leaving an incomplete
    # trial prefix (for example, the first observed label is 2). Drop samples
    # from that prefix in both arrays, matching the alignment used by the
    # legacy consistency scripts, then require the retained data to be whole
    # repeating 1..10 trials.
    first_trial = np.flatnonzero(raw == 1)
    if not len(first_trial):
        raise ValueError(f'{session}: no trial start (label 1) found')
    start = int(first_trial[0])
    x, raw = x[start:], raw[start:]
    if len(raw) % 10 or not np.array_equal(raw, np.tile(np.arange(1, 11), len(raw) // 10)):
        raise ValueError(f'{session}: expected complete repeating 1..10 trials')
    y = bin_labels(raw, divisions)
    return x, y, len(raw) // 10


def split_trials(x, y, fraction, seed):
    n = len(y) // 10
    cut = int(n * fraction)
    if cut < 1 or cut >= n:
        raise ValueError('Need at least one training and one held-out trial')
    order = np.random.RandomState(seed).permutation(n)
    x3, y2 = x.reshape(n, 10, -1), y.reshape(n, 10)
    train, test = order[:cut], order[cut:]
    pack = lambda idx: (x3[idx].reshape(-1, x.shape[1]), y2[idx].reshape(-1),
                        np.repeat(idx, 10))
    return pack(train), pack(test)


def kwargs_for(params, dimension):
    kw = dict(model_architecture='offset10-model', batch_size=512,
              learning_rate=params['learning_rate'], output_dimension=dimension,
              max_iterations=params['max_iterations'], distance=params['distance'],
              conditional='time_delta', device='cuda_if_available',
              num_hidden_units=32, time_offsets=1, verbose=False)
    if params['temp_mode'] == 'auto':
        kw.update(temperature_mode='auto', min_temperature=params['min_temperature'])
    else:
        kw.update(temperature_mode='constant', temperature=params['min_temperature'])
    return kw


def fit_or_load(train, test, kw, model_path, seed):
    import torch
    from cebra import CEBRA
    emb_path = model_path.with_suffix('.npz')
    if model_path.exists() and emb_path.exists():
        with np.load(emb_path) as d:
            return d['z_train'], d['z_test'], float(d['loss'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = CEBRA(**kw).fit(train[0], train[1])
    z_train, z_test = model.transform(train[0]), model.transform(test[0])
    loss = float(model.state_dict_['loss'][-1])
    # Publish complete files so a requeued job never loads a partial archive.
    tmp_model = model_path.with_suffix('.tmp.pt')
    tmp_emb = emb_path.with_suffix('.tmp.npz')
    model.save(str(tmp_model))
    np.savez_compressed(tmp_emb, z_train=z_train, z_test=z_test, loss=loss)
    tmp_model.replace(model_path)
    tmp_emb.replace(emb_path)
    return z_train, z_test, loss


def main(args):
    data_dir = Path(args.data_dir)
    out = Path(args.output_dir) / ('rat' + args.rat) / f'CSUS{args.divisions}'
    model_dir = out / 'models'; embedding_dir = out / 'heldout_embeddings'
    model_dir.mkdir(parents=True, exist_ok=True); embedding_dir.mkdir(parents=True, exist_ok=True)
    sessions = {s: load_session(data_dir, s, args.divisions) for s in SESSIONS}
    splits = {s: split_trials(x, y, args.train_fraction, args.seed + i)
              for i, (s, (x, y, _)) in enumerate(sessions.items())}
    params = RAT_PARAMS[args.rat]
    metadata = {'rat': args.rat, 'divisions': args.divisions, 'dimensions': args.dimensions,
                'iterations': args.iterations, 'train_fraction': args.train_fraction, 'split_seed': args.seed,
                'split': 'complete trials, randomized train/held-out split',
                'sessions': {s: {'available_trials': n,
                                'train_trials': len(splits[s][0][1]) // 10,
                                'heldout_trials': len(splits[s][1][1]) // 10,
                                'neurons': x.shape[1]}
                             for s, (x, y, n) in sessions.items()},
                'parameters': params}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))

    for dim in args.dimensions:
        all_embeddings = {s: [] for s in SESSIONS}
        all_labels = {s: splits[s][1][1] for s in SESSIONS}
        all_trials = {s: splits[s][1][2] for s in SESSIONS}
        for run in range(args.iterations):
            for si, s in enumerate(SESSIONS):
                model_path = model_dir / f'{s}_dim{dim}_run{run:03d}.pt'
                z_train, z_test, loss = fit_or_load(
                    splits[s][0], splits[s][1], kwargs_for(params, dim),
                    model_path, args.seed + 10000 * dim + 100 * run + si)
                all_embeddings[s].append(z_test)
                np.savez_compressed(
                    embedding_dir / f'{s}_dim{dim}_run{run:03d}.npz',
                    embedding_train=z_train, embedding_test=z_test,
                    labels_train=splits[s][0][1], labels_test=splits[s][1][1],
                    trial_ids_train=splits[s][0][2], trial_ids_test=splits[s][1][2],
                    loss=loss, dimension=dim, run=run)

        # Consolidated aliases support downstream geometry/decoder scripts.
        np.savez_compressed(
            out / f'heldout_embeddings_dim{dim}_runs.npz',
            **{f'embedding{s}_runs': np.asarray(all_embeddings[s]) for s in SESSIONS},
            **{f'labels{s}': all_labels[s] for s in SESSIONS},
            **{f'trial_ids{s}': all_trials[s] for s in SESSIONS},
            rat_id=args.rat, divisions=args.divisions, dimension=dim,
            train_fraction=args.train_fraction,
            # Aliases consumed by the existing geometry-preservation loader:
            zA_runs=np.asarray(all_embeddings['An']),
            zB_runs=np.asarray(all_embeddings['B1']),
            # Names expected by cross_rat_latent_decoder.py for NPZ input.
            # For Figure 4's cross-rat analyses, A means A(n) and B means B1.
            embeddingA_runs=np.asarray(all_embeddings['An']),
            embeddingB_runs=np.asarray(all_embeddings['B1']),
            embeddingAnA_runs=np.asarray(all_embeddings['An']),
            embeddingAnB_runs=np.asarray(all_embeddings['An']),
            labelsA=all_labels['An'], labelsB=all_labels['B1'],
            trial_idsA=all_trials['An'], trial_idsB=all_trials['B1'],
            bins=np.arange(1, args.divisions + 1, dtype=float))

        # Match the original Figure 4 pipeline: pool every independently
        # trained session/run embedding and score every between-run pair.
        # The run number is retained in the source/target names for auditing.
        pooled_embeddings = []
        names = []
        for run in range(args.iterations):
            for s in SESSIONS:
                pooled_embeddings.append(all_embeddings[s][run])
                names.append(f'{s}_{args.rat}_run{run:03d}')
        n = min(len(z) for z in pooled_embeddings)
        pooled_embeddings = [z[:n] for z in pooled_embeddings]

        # All held-out embeddings are trial-aligned samples. Save the
        # consistency matrix and long-form table for Fig. 4a/b/c.
        matrix_rows = []
        from cebra.integrations.sklearn.metrics import consistency_score
        scores, pairs, _ = consistency_score(embeddings=pooled_embeddings,
                                             between='runs')
        for score, pair in zip(scores, pairs):
            matrix_rows.append({'dimension': dim,
                                'source': names[int(pair[0])],
                                'target': names[int(pair[1])],
                                'consistency': float(score)})
        pd.DataFrame(matrix_rows).to_csv(out / f'consistency_dim{dim}_runs.csv', index=False)
        print(f'Completed rat {args.rat}, CSUS{args.divisions}, dimension {dim}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--rat', required=True, choices=sorted(RAT_PARAMS))
    p.add_argument('--data-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--divisions', required=True, type=int, choices=[2, 5])
    p.add_argument('--dimensions', type=int, nargs='+', default=[2, 5, 10])
    p.add_argument('--iterations', type=int, default=20)
    p.add_argument('--train-fraction', type=float, default=.5)
    p.add_argument('--seed', type=int, default=42)
    main(p.parse_args())

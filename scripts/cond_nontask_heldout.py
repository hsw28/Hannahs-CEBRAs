#!/usr/bin/env python3
"""Held-out task/non-task conditioning control.

Uses the restored conditioning hyperparameters and ordinal float labels. Each
condition is split by complete 10-frame windows into randomized 50/50 train and
held-out partitions. The primary non-task condition uses the ordered phase
template; a separate shuffled null independently permutes the five phase labels
within each non-task window in both partitions.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from cond_nontask_consistency import config_for, read_session, sample_windows


NAMES = ['task_An', 'nontask_An', 'nontask_shuffled_An',
         'task_B1', 'nontask_B1', 'nontask_shuffled_B1']
TEMPLATE = np.repeat(np.arange(1., 6.), 2)


def split_windows(indices, fraction=.5, seed=0):
    n = len(indices)
    cut = int(n * fraction)
    if cut < 1 or cut >= n:
        raise ValueError('Need at least one training and one held-out window')
    order = np.random.RandomState(seed).permutation(n)
    return indices[order[:cut]], indices[order[cut:]]


def shuffled_labels(n_windows, rng):
    return np.vstack([rng.permutation(TEMPLATE) for _ in range(n_windows)]).reshape(-1)


def flatten_windows(x, windows):
    return x[windows.reshape(-1)]


def fit_condition(x, train_windows, test_windows, train_y, test_y, kwargs, seed):
    import torch
    from cebra import CEBRA
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_x = flatten_windows(x, train_windows).astype(np.float32)
    test_x = flatten_windows(x, test_windows).astype(np.float32)
    model = CEBRA(**kwargs)
    model.fit(train_x, train_y)
    return (model.transform(train_x), model.transform(test_x),
            train_y, test_y)


def consistency(a, b):
    from cebra.integrations.sklearn.metrics import consistency_score
    n = min(len(a), len(b)); n -= n % 10
    scores, pairs, _ = consistency_score(embeddings=[a[:n], b[:n]], between='runs')
    values = {tuple(map(int, pair)): float(score) for pair, score in zip(pairs, scores)}
    return values[(0, 1)], values[(1, 0)], n


def decode(train_z, train_y, test_z, test_y):
    dec = KNeighborsClassifier(n_neighbors=min(32, len(train_y)), metric='cosine')
    dec.fit(train_z, train_y)
    return float(dec.score(test_z, test_y))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rat', required=True, choices=['0222', '0307', '0313', '0314', '0816'])
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train-fraction', type=float, default=.5)
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    if args.repeats < 1 or not 0 < args.train_fraction < 1:
        p.error('Invalid repeats or train fraction')

    sessions = {s: read_session(args.data_dir, s) for s in ['An', 'B1']}
    args.output.mkdir(parents=True, exist_ok=True)
    indices = {}
    metadata = {}
    for session, (x, raw, t, trials, speed, source) in sessions.items():
        pseudo, rows = sample_windows(raw, t, trials, speed,
                                      args.seed + (0 if session == 'An' else 1))
        indices['task_' + session] = trials
        indices['nontask_' + session] = pseudo
        metadata[session] = source
        pd.DataFrame(rows).to_csv(args.output / (session + '_window_matches.csv'), index=False)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metadata.json').write_text(json.dumps({
        'rat': args.rat, 'repeats': args.repeats, 'seed': args.seed,
        'train_fraction': args.train_fraction,
        'labels': 'ordinal float 1.0..5.0; two frames per phase',
        'split': 'complete windows, randomized 50/50 train/held-out split',
        'ordered_non_task': 'same ordinal float template as task windows',
        'shuffled_null': 'independent within-window phase permutation for non-task',
        'sessions': metadata}, indent=2))

    split = {}
    for name, windows in indices.items():
        split[name] = split_windows(windows, args.train_fraction,
                                    args.seed + 1000 + list(indices).index(name))

    kwargs = config_for(args.rat, args.smoke_test)
    rows = []
    for run in range(args.repeats):
        rng = np.random.RandomState(args.seed + 10000 + run)
        fitted = {}
        for name in NAMES:
            session = 'An' if '_An' in name else 'B1'
            base_name = ('nontask_An' if name.endswith('shuffled_An') else
                         ('nontask_B1' if name.endswith('shuffled_B1') else name))
            x = sessions[session][0]
            train_windows, test_windows = split[base_name]
            train_y = np.tile(TEMPLATE, len(train_windows))
            test_y = np.tile(TEMPLATE, len(test_windows))
            if 'shuffled' in name:
                train_y = shuffled_labels(len(train_windows), rng)
                test_y = shuffled_labels(len(test_windows), rng)
            fitted[name] = fit_condition(x, train_windows, test_windows,
                                         train_y, test_y, kwargs,
                                         args.seed + run * 100 + NAMES.index(name))

        for i, source in enumerate(NAMES):
            for target in NAMES[i + 1:]:
                ab, ba, n = consistency(fitted[source][1], fitted[target][1])
                rows.extend([
                    dict(run=run, source=source, target=target, direction='source_to_target',
                         heldout_consistency=ab, heldout_samples=n),
                    dict(run=run, source=target, target=source, direction='source_to_target',
                         heldout_consistency=ba, heldout_samples=n),
                ])
        # Decoding is trained on source training embeddings and scored on target held-out embeddings.
        for source in NAMES:
            for target in NAMES:
                if source == target:
                    continue
                target_base = ('nontask_An' if target.endswith('shuffled_An') else
                               ('nontask_B1' if target.endswith('shuffled_B1') else target))
                score = decode(fitted[source][0], fitted[source][2],
                               fitted[target][1], fitted[target][3])
                rows.append(dict(run=run, source=source, target=target,
                                 direction='decoder', heldout_decoding=score,
                                 heldout_samples=len(split[target_base][1]) * 10))
        print('completed repeat', run + 1, '/', args.repeats, flush=True)

    pd.DataFrame(rows).to_csv(args.output / 'heldout_task_nontask_results.csv', index=False)
    summary = pd.DataFrame(rows).groupby(['source', 'target', 'direction'], dropna=False).agg(
        mean=('heldout_consistency', 'mean'),
        sem=('heldout_consistency', lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan),
        decoding_mean=('heldout_decoding', 'mean'),
        decoding_sem=('heldout_decoding', lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan),
        n_repeats=('run', 'count')).reset_index()
    summary.to_csv(args.output / 'heldout_task_nontask_summary.csv', index=False)
    print('Saved:', args.output, flush=True)


if __name__ == '__main__':
    main()

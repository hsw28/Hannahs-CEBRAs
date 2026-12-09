#!/usr/bin/env python3
"""ORCD copy of the held-out task/non-task conditioning control.

Completed repeats are checkpointed to a partial CSV and skipped when the job
is resubmitted in a later six-hour normal-GPU array segment.
"""
import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from cond_nontask_consistency import config_for, read_session, sample_windows


NAMES = ['task_An', 'nontask_An', 'nontask_shuffled_An',
         'task_B1', 'nontask_B1', 'nontask_shuffled_B1']
TEMPLATE = np.repeat(np.arange(1., 6.), 2)
FIELDS = ['run', 'source', 'target', 'direction', 'heldout_consistency',
          'heldout_decoding', 'heldout_samples']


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
    return model.transform(train_x), model.transform(test_x), train_y, test_y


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
    args = p.parse_args()
    if args.repeats < 1 or not 0 < args.train_fraction < 1:
        p.error('Invalid repeats or train fraction')

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / 'heldout_task_nontask_results.partial.csv'
    final_csv = args.output / 'heldout_task_nontask_results.csv'
    rows = []
    completed = set()
    if checkpoint.exists() and checkpoint.stat().st_size:
        with checkpoint.open(newline='') as f:
            rows = list(csv.DictReader(f))
        completed = {int(row['run']) for row in rows}
        print('Resuming; completed repeats:', sorted(completed), flush=True)

    sessions = {s: read_session(args.data_dir, s) for s in ['An', 'B1']}
    metadata = {}
    indices = {}
    for session, (x, raw, t, trials, speed, source) in sessions.items():
        pseudo, matches = sample_windows(raw, t, trials, speed,
                                         args.seed + (0 if session == 'An' else 1))
        indices['task_' + session] = trials
        indices['nontask_' + session] = pseudo
        metadata[session] = source
        pd.DataFrame(matches).to_csv(args.output / (session + '_window_matches.csv'), index=False)
    (args.output / 'metadata.json').write_text(json.dumps({
        'rat': args.rat, 'repeats': args.repeats, 'seed': args.seed,
        'train_fraction': args.train_fraction,
        'labels': 'ordinal float 1.0..5.0; two frames per phase',
        'split': 'complete windows, randomized 50/50 train/held-out split',
        'ordered_non_task': 'same ordinal float template as task windows',
        'shuffled_null': 'independent within-window phase permutation for non-task null',
        'sessions': metadata}, indent=2))

    split = {name: split_windows(indices[name], args.train_fraction,
                                 args.seed + 1000 + i)
             for i, name in enumerate(indices)}
    kwargs = config_for(args.rat)
    write_header = not checkpoint.exists() or checkpoint.stat().st_size == 0
    with checkpoint.open('a', newline='', buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader(); f.flush(); os.fsync(f.fileno())
        for run in range(args.repeats):
            if run in completed:
                continue
            rng = np.random.RandomState(args.seed + 10000 + run)
            fitted = {}
            for name in NAMES:
                session = 'An' if '_An' in name else 'B1'
                base_name = 'nontask_An' if name.endswith('shuffled_An') else \
                            ('nontask_B1' if name.endswith('shuffled_B1') else name)
                x = sessions[session][0]
                train_windows, test_windows = split[base_name]
                train_y = np.tile(TEMPLATE, len(train_windows))
                test_y = np.tile(TEMPLATE, len(test_windows))
                if 'shuffled' in name:
                    train_y = shuffled_labels(len(train_windows), rng)
                    test_y = shuffled_labels(len(test_windows), rng)
                fitted[name] = fit_condition(
                    x, train_windows, test_windows, train_y, test_y, kwargs,
                    args.seed + run * 100 + NAMES.index(name))

            run_rows = []
            for i, source in enumerate(NAMES):
                for target in NAMES[i + 1:]:
                    ab, ba, n = consistency(fitted[source][1], fitted[target][1])
                    run_rows.extend([
                        dict(run=run, source=source, target=target, direction='source_to_target',
                             heldout_consistency=ab, heldout_samples=n),
                        dict(run=run, source=target, target=source, direction='source_to_target',
                             heldout_consistency=ba, heldout_samples=n),
                    ])
            for source in NAMES:
                for target in NAMES:
                    if source == target:
                        continue
                    target_base = ('nontask_An' if target.endswith('shuffled_An') else
                                   ('nontask_B1' if target.endswith('shuffled_B1') else target))
                    value = decode(fitted[source][0], fitted[source][2],
                                   fitted[target][1], fitted[target][3])
                    run_rows.append(dict(run=run, source=source, target=target,
                                         direction='decoder', heldout_decoding=value,
                                         heldout_samples=len(split[target_base][1]) * 10))
            for row in run_rows:
                writer.writerow(row)
            f.flush(); os.fsync(f.fileno())
            rows.extend(run_rows)
            print('Checkpointed repeat', run + 1, '/', args.repeats, flush=True)

    frame = pd.DataFrame(rows)
    # DictWriter leaves metric fields blank when a row is for the other
    # direction (decoder rows have no consistency score, and vice versa).
    # CSV reloads those blanks as empty strings, which newer pandas versions
    # will not ignore when computing group means unless the columns are numeric.
    for column in ('run', 'heldout_consistency', 'heldout_decoding', 'heldout_samples'):
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame.to_csv(final_csv, index=False)
    summary = frame.groupby(['source', 'target', 'direction'], dropna=False).agg(
        mean=('heldout_consistency', 'mean'),
        sem=('heldout_consistency', lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan),
        decoding_mean=('heldout_decoding', 'mean'),
        decoding_sem=('heldout_decoding', lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan),
        n_repeats=('run', 'count')).reset_index()
    summary.to_csv(args.output / 'heldout_task_nontask_summary.csv', index=False)
    print('Saved:', args.output, flush=True)


if __name__ == '__main__':
    main()

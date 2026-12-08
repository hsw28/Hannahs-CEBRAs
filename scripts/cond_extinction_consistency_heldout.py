#!/usr/bin/env python3
"""Held-out A(n)-extinction CEBRA consistency.

This is the held-out counterpart of cond_extinction_consistency.py.  Each
session is split into complete ten-sample trials, with a reproducible
randomized 50/50 train/test split.  CEBRA is fit only on the training trials;
consistency is scored only on transformed held-out trials.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from cond_extinction_consistency import DATES, PARAMS, PHASES, load_session, model_kwargs, score_pair


def split_trials(x, y, fraction=.5, seed=0):
    n = len(y) // 10
    if len(y) != n * 10 or len(x) != len(y):
        raise ValueError('Expected complete ten-sample trials')
    cut = int(n * fraction)
    if cut < 1 or cut >= n:
        raise ValueError('Need at least one training and one held-out trial')
    x = x.reshape(n, 10, -1)
    y = y.reshape(n, 10)
    order = np.random.RandomState(seed).permutation(n)
    train, test = order[:cut], order[cut:]
    return (x[train].reshape(-1, x.shape[-1]), y[train].reshape(-1)), \
           (x[test].reshape(-1, x.shape[-1]), y[test].reshape(-1))


def fit_transform(x_train, y_train, x_test, kwargs, seed):
    import torch
    from cebra import CEBRA
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = CEBRA(**kwargs).fit(x_train, y_train)
    return model.transform(x_test), float(model.state_dict_['loss'][-1])


def run(args):
    out = args.output / 'heldout' / ('rat' + args.rat)
    out.mkdir(parents=True, exist_ok=True)
    sessions = {s: load_session(args.data_dir, s) for s in ('An', 'Ext')}
    splits = {}
    for i, (name, (x, y, n)) in enumerate(sessions.items()):
        splits[name] = split_trials(x, y, args.train_fraction, args.seed + i)

    kwargs = model_kwargs(args.rat, args.smoke_test)
    metadata = {
        'rat': args.rat,
        'dates': DATES[args.rat],
        'phases': PHASES,
        'kwargs': kwargs,
        'repeats': args.repeats,
        'seed': args.seed,
        'train_fraction': args.train_fraction,
        'split': 'complete trials, randomized train/held-out split',
        'scoring': 'CEBRA consistency_score between=runs on held-out embeddings only',
        'selection': 'lowest final training loss independently for An and extinction',
        'sessions': {s: {'available_trials': n, 'train_trials': len(splits[s][0][1]) // 10,
                         'heldout_trials': len(splits[s][1][1]) // 10,
                         'neurons': x.shape[1]}
                     for s, (x, y, n) in sessions.items()},
    }
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))

    candidates = {'An': [], 'Ext': []}
    for repeat in range(args.repeats):
        for si, session in enumerate(('An', 'Ext')):
            (x_train, y_train), (x_test, y_test) = splits[session]
            z, loss = fit_transform(x_train.astype('float32'), y_train,
                                    x_test.astype('float32'), kwargs,
                                    args.seed + 1000 * repeat + si)
            candidates[session].append({'z': z, 'y': y_test, 'loss': loss,
                                        'run': repeat})
        pd.DataFrame([{k: v for k, v in c.items() if k not in ('z', 'y')}
                      for s in candidates.values() for c in s]).to_csv(
                          out / 'candidate_losses.csv', index=False)
        print('Completed candidate {}/{}'.format(repeat + 1, args.repeats), flush=True)

    selected = {s: min(candidates[s], key=lambda c: c['loss'])
                for s in ('An', 'Ext')}
    ab, ba = score_pair(selected['An']['z'], selected['An']['y'],
                        selected['Ext']['z'], selected['Ext']['y'])
    row = {
        'rat': args.rat,
        'comparison': 'heldout',
        'An_date': DATES[args.rat][0],
        'Ext_date': DATES[args.rat][1],
        'An_trials': sessions['An'][2],
        'Ext_trials': sessions['Ext'][2],
        'An_train_trials': len(splits['An'][0][1]) // 10,
        'Ext_train_trials': len(splits['Ext'][0][1]) // 10,
        'An_scored_trials': len(splits['An'][1][1]) // 10,
        'Ext_scored_trials': len(splits['Ext'][1][1]) // 10,
        'An_to_Ext_r2': ab,
        'Ext_to_An_r2': ba,
        'mean_r2': (ab + ba) / 2,
        'label_scheme': 'five divisions; expected-US; post–expected-US',
        'held_out_trials': True,
        'selected_An_run': selected['An']['run'],
        'selected_Ext_run': selected['Ext']['run'],
        'selected_An_loss': selected['An']['loss'],
        'selected_Ext_loss': selected['Ext']['loss'],
        'paired_scored_trials': min(row_trials := len(splits['An'][1][1]) // 10,
                                    len(splits['Ext'][1][1]) // 10),
    }
    pd.DataFrame([row]).to_csv(out / 'run_scores.csv', index=False)
    pd.DataFrame([row]).to_csv(out / 'results.csv', index=False)
    print('Saved:', out, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rat', required=True, choices=sorted(PARAMS))
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--train-fraction', type=float, default=.5)
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    if args.repeats < 1 or not 0 < args.train_fraction < 1:
        p.error('Invalid repeats or train fraction')
    run(args)


if __name__ == '__main__':
    main()

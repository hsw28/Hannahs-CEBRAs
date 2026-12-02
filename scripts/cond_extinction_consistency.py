#!/usr/bin/env python3
"""Independent-session CEBRA, sample-wise alignment, bidirectional linear R²."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
from scipy.io import loadmat

PARAMS = {
    '0222': dict(learning_rate=.0055, min_temperature=1.5, max_iterations=77000, distance='euclidean', temp_mode='constant'),
    '0313': dict(learning_rate=.0035, min_temperature=1.67, max_iterations=20000, distance='cosine', temp_mode='auto'),
    '0314': dict(learning_rate=.0075, min_temperature=1.67, max_iterations=18000, distance='euclidean', temp_mode='constant'),
}
DATES = {'0222': ('2023-05-09', '2023-06-05'), '0313': ('2023-05-31', '2023-06-13'), '0314': ('2023-05-22', '2023-06-01')}
PHASES = ['phase_1', 'phase_2', 'phase_3', 'expected-US', 'post–expected-US']


def read_array(path):
    try:
        values = [v for k, v in loadmat(path).items() if not k.startswith('__')]
    except NotImplementedError:
        import h5py
        with h5py.File(path) as f:
            values = [np.asarray(v).T for k, v in f.items() if not k.startswith('#')]
    if len(values) != 1:
        raise ValueError('{} must contain exactly one array'.format(path))
    return values[0]


def load_session(directory, session):
    x = read_array(directory / ('trace' + session + '.mat')).T
    raw = read_array(directory / ('eyeblink' + session + '.mat'))
    y = raw.ravel() if raw.ndim == 1 or 1 in raw.shape else raw[0, :]
    if len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Mismatched lengths or nonfinite data for ' + session)
    keep = y > 0
    x, y = x[keep].astype('float32'), y[keep]
    if not np.isin(y, np.arange(1, 11)).all():
        raise ValueError('Expected original task labels 1..10')
    # Each exported recording has one sample for each of ten task time bins per trial.
    # Reject incomplete/reordered trials rather than silently trimming or pairing them.
    if len(y) % 10 or not np.array_equal(y, np.tile(np.arange(1, 11), len(y) // 10)):
        raise ValueError('Expected complete repeating 1..10 trials; inspect this recording before running')
    labels = np.ceil(y / 2).astype(raw.dtype)  # preserve original float label type for time_delta training
    return x, labels, len(y) // 10


def score_pair(a, ya, b, yb):
    """Legacy consistency.py truncation + CEBRA OLS on individual samples.

    Validated complete trials are paired by chronological ordinal, not identity.
    Labels validate correspondence; they are not used to average embeddings.
    """
    n = min(len(a), len(b))
    if len(a) != len(ya) or len(b) != len(yb) or n < 10 or n % 10:
        raise ValueError('Expected embedding/label pairs comprising complete ten-sample trials')
    if not np.array_equal(ya[:n], yb[:n]):
        raise ValueError('Task labels do not match at paired sample positions')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite embedding')
    from cebra.integrations.sklearn.metrics import consistency_score
    scores, pairs, _ = consistency_score(embeddings=[a[:n], b[:n]], between='runs')
    directional = {tuple(pair): float(score) for pair, score in zip(pairs, scores)}
    return directional[(0, 1)], directional[(1, 0)]


def model_kwargs(rat, smoke=False):
    p = PARAMS[rat].copy()
    mode = p.pop('temp_mode')
    temperature = p.pop('min_temperature')
    p.update(model_architecture='offset10-model', batch_size=512,
             output_dimension=3, conditional='time_delta', device='cuda_if_available',
             num_hidden_units=32, time_offsets=1, verbose=False, temperature_mode=mode)
    p['min_temperature' if mode == 'auto' else 'temperature'] = temperature
    if smoke:
        p['max_iterations'] = 2
    return p


def embedding_for(x, y, train_end, kwargs, seed, cache, cache_only=False):
    import torch
    import cebra
    from cebra import CEBRA
    spec = dict(kwargs=kwargs, seed=seed, train_end=train_end, cebra=cebra.__version__,
                data_sha256=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest())
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
    base = cache / key
    if base.with_suffix('.npz').exists():
        with np.load(base.with_suffix('.npz')) as saved:
            return saved['embedding'], float(saved['loss'])
    if cache_only:
        raise FileNotFoundError('Scoring-only mode: compatible cache missing: ' + str(base.with_suffix('.npz')))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = CEBRA(**kwargs)
    model.fit(x[:train_end], y[:train_end])
    # Transform each split independently, avoiding temporal context from training in held-out embeddings.
    z = np.concatenate([model.transform(x[:train_end]), model.transform(x[train_end:])])
    loss = float(model.state_dict_['loss'][-1])
    model.save(str(base.with_suffix('.pt')))
    np.savez_compressed(base.with_suffix('.npz'), embedding=z, labels=y, train_end=train_end, loss=loss)
    base.with_suffix('.json').write_text(json.dumps(spec, indent=2))
    return z, loss


def summarize(output):
    output = output / 'pointwise'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = sorted(output.glob('rat*/run_scores.csv'))
    if not paths:
        raise ValueError('No completed run tables in ' + str(output))
    data = pd.concat([pd.read_csv(p, dtype={'rat': str}) for p in paths], ignore_index=True)
    keys = ['rat', 'comparison', 'An_date', 'Ext_date', 'An_trials', 'Ext_trials',
            'An_train_trials', 'Ext_train_trials', 'An_scored_trials', 'Ext_scored_trials',
            'label_scheme', 'held_out_trials', 'smoke_test']
    result = data.groupby(keys, dropna=False)['mean_r2'].agg(['mean', 'std', 'count']).reset_index()
    result.to_csv(output / 'per_rat_results.csv', index=False)
    for rat, part in result.groupby('rat'):
        part.to_csv(output / ('rat' + rat) / 'results.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (rat, group) in enumerate(data.groupby('rat', sort=True)):
        for offset, (kind, part) in zip([-.12, .12], group.groupby('comparison', sort=True)):
            color = 'tab:blue' if kind == 'held_out' else 'tab:orange'
            ax.scatter(np.full(len(part), i + offset), part.mean_r2, alpha=.3, s=12, color=color)
            ax.scatter(i + offset, part.mean_r2.mean(), marker='D', color=color,
                       label=kind.replace('_', ' ') if i == 0 else None)
    ax.set_xticks(range(data.rat.nunique()))
    ticks = []
    for rat, part in data.groupby('rat', sort=True):
        row = part.iloc[0]
        ticks.append('{}\n{} → {}\n{} / {} trials'.format(rat, row.An_date, row.Ext_date, row.An_trials, row.Ext_trials))
    ax.set_xticklabels(ticks, fontsize=8)
    ax.set(xlabel='Rat', ylabel='Bidirectional sample-wise consistency (R²)',
           title=('SMOKE TEST — ' if data.smoke_test.any() else '') + 'A(n)–extinction: individual trial samples')
    ax.set_ylim(min(0, float(data.mean_r2.min()) - .05), 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'An_extinction_consistency.png', dpi=200)
    fig.savefig(output / 'An_extinction_consistency.svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rat', choices=sorted(PARAMS))
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--score-only', action='store_true', help='Use cached embeddings only; never train')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
        return
    if not args.rat or not args.data_dir or args.repeats < 1:
        parser.error('--rat, --data-dir and positive --repeats required')
    directory = args.output / 'pointwise' / ('rat' + args.rat)
    directory.mkdir(parents=True, exist_ok=True)
    sessions = {s: load_session(args.data_dir, s) for s in ['An', 'Ext']}
    kwargs = model_kwargs(args.rat, args.smoke_test)
    metadata = dict(rat=args.rat, dates=DATES[args.rat], phases=PHASES, kwargs=kwargs,
                    selection='Lowest final training loss independently per session from the requested candidate fits (default 20); no selection on consistency or held-out scores',
                    reference='Not included: supplied A1 identity is not verified as A(n-1); decoding accuracy is not consistency',
                    scoring='legacy_samplewise_v1: truncate individual sample sequences to common length; CEBRA between=runs; directional OLS fit and score on the same samples; no phase averaging or centroid normalization',
                    split='First floor(0.75*n_trials) complete trials train CEBRA; remaining complete trials held out',
                    unequal_counts='Within each split pair trials by chronological ordinal and samples by within-trial position; truncate the longer split to the shorter complete-trial count',
                    preprocessing='Original label row 0; positive labels only; pairs 1:2,...,9:10 form five bins; no neural normalization',
                    limitations='Trial-ordinal pairing is an assumption, not matched biological trials. Regression fit and score use the same samples, including for held-out CEBRA embeddings. Legacy consistency trained on all samples; these reused models retain the 37/13 split. This is not claimed as a paper between-datasets reproduction.',
                    sessions={s: dict(trials=n, neurons=x.shape[1], samples=len(y)) for s, (x,y,n) in sessions.items()})
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)
    if args.preflight:
        return
    cache = args.output / ('rat' + args.rat) / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    best = {}
    candidates = []
    for repeat in range(args.repeats):
        embeddings = {}
        for session, (x, y, n) in sessions.items():
            train_trials = int(.75 * n)
            if train_trials < 2 or n - train_trials < 2:
                raise ValueError('At least two trials per split required')
            z, loss = embedding_for(x, y, train_trials * 10, kwargs, args.seed + repeat, cache, cache_only=args.score_only)
            if not np.isfinite(loss):
                raise ValueError('Nonfinite final training loss')
            candidates.append(dict(session=session, seed=args.seed+repeat, final_loss=loss))
            if session not in best or loss < best[session][3]:
                best[session] = (z, y, train_trials * 10, loss, args.seed+repeat)
        pd.DataFrame(candidates).to_csv(directory / 'candidate_losses.csv', index=False)
        print('Completed candidate {}/{}'.format(repeat+1,args.repeats), flush=True)
    embeddings = {s: values[:4] for s, values in best.items()}
    (directory / 'selection.json').write_text(json.dumps({s: dict(seed=v[4], final_loss=v[3], candidates=args.repeats) for s,v in best.items()}, indent=2))
    for kind in ['held_out', 'training']:
        selected = {}
        for session, (z, y, end, loss) in embeddings.items():
            sl = slice(end, None) if kind == 'held_out' else slice(None, end)
            selected[session] = (z[sl], y[sl])
        ab, ba = score_pair(*selected['An'], *selected['Ext'])
        row = dict(scoring_method='legacy_samplewise_v1', rat=args.rat, candidates_per_session=args.repeats, selection='lowest final training loss', comparison=kind,
                   An_date=DATES[args.rat][0], Ext_date=DATES[args.rat][1],
                   An_to_Ext_r2=ab, Ext_to_An_r2=ba, mean_r2=(ab+ba)/2,
                   label_scheme='five divisions; expected-US; post–expected-US',
                   held_out_trials=kind=='held_out', smoke_test=args.smoke_test)
        for s in sessions:
            row[s+'_trials'] = sessions[s][2]
            row[s+'_train_trials'] = embeddings[s][2]//10
            row[s+'_available_trials'] = len(selected[s][1])//10
            row[s+'_scored_trials'] = min(len(selected['An'][1]), len(selected['Ext'][1]))//10
            row[s+'_discarded_trials'] = row[s+'_available_trials'] - row[s+'_scored_trials']
            row[s+'_final_loss'] = embeddings[s][3]
            row[s+'_selected_seed'] = best[s][4]
        row['paired_samples'] = min(len(selected['An'][1]), len(selected['Ext'][1]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(directory / 'run_scores.csv', index=False)
    # Each array job owns its rat's directory; combine across rats separately.
    pd.DataFrame(rows).groupby('comparison').mean(numeric_only=True).to_csv(directory / 'summary.csv')

if __name__ == '__main__':
    main()

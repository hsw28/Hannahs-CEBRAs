"""Resumable MIT copy of the held-out conditioning consistency analysis."""
import csv
import os
import random
from pathlib import Path

import numpy as np
from cebra import CEBRA
from consistency import consistency


OUTPUT_DIMENSIONS = [2, 5, 10]


def bin_labels(raw, divisions):
    raw = np.asarray(raw, dtype=float).ravel()
    if divisions == 2:
        return np.where((raw >= 1) & (raw <= 6), 1., np.where((raw >= 7) & (raw <= 10), 2., 0.))
    if divisions == 5:
        return np.where((raw >= 1) & (raw <= 10), (raw - 1.) // 2. + 1., 0.)
    if divisions == 10:
        return np.where((raw >= 1) & (raw <= 10), raw, 0.)
    raise ValueError('divisions must be 2, 5, or 10')


def complete_trials(trace, labels):
    trace, labels = np.asarray(trace), np.asarray(labels, dtype=float).ravel()
    n = min(len(trace), len(labels)); trace, labels = trace[:n], labels[:n]
    positive = labels > 0
    starts = np.flatnonzero(positive & ~np.r_[False, positive[:-1]])
    ends = np.flatnonzero(positive & ~np.r_[positive[1:], False]) + 1
    keep = [np.arange(start, end) for start, end in zip(starts, ends)
            if end - start == 10 and np.array_equal(labels[start:end], np.arange(1, 11))]
    if not keep:
        raise ValueError('No complete 1..10 trials found')
    idx = np.concatenate(keep)
    return trace[idx], labels[idx]


def split_trials(trace, labels, divisions, fraction=.5, seed=0):
    x, y = complete_trials(trace, labels)
    y = bin_labels(y, divisions)
    n = len(y) // 10; cut = int(n * fraction)
    if cut < 1 or cut >= n:
        raise ValueError('Need at least one training and one held-out trial')
    x = x.reshape(n, 10, -1); y = y.reshape(n, 10)
    order = np.random.RandomState(seed).permutation(n)
    train_idx, test_idx = order[:cut], order[cut:]
    return ((x[train_idx].reshape(-1, x.shape[-1]), y[train_idx].reshape(-1)),
            (x[test_idx].reshape(-1, x.shape[-1]), y[test_idx].reshape(-1)))


def model_kwargs(parameters, dimension):
    kw = dict(model_architecture='offset10-model', batch_size=512,
              learning_rate=parameters['learning_rate'], output_dimension=dimension,
              max_iterations=parameters['max_iterations'], distance=parameters['distance'],
              conditional='time_delta', device='cuda_if_available', num_hidden_units=32,
              time_offsets=1, verbose=False)
    if parameters['temp_mode'] == 'auto':
        kw.update(temperature_mode='auto', min_temperature=parameters['min_temperature'])
    else:
        kw.update(temperature_mode='constant', temperature=parameters['min_temperature'])
    return kw


def fit_one(x_train, y_train, x_test, kwargs, seed, shuffle_neural=False):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    fit_x = x_train.copy()
    if shuffle_neural:
        fit_x = fit_x[np.random.permutation(len(fit_x))]
    model = CEBRA(**kwargs).fit(fit_x, y_train)
    return model.transform(x_test), float(model.state_dict_['loss'][-1])


def load_or_fit(cache, dimension, run, session_index, control,
                x_train, y_train, x_test, kwargs, seed):
    path = cache / ('dim%d_run%d_session%d_%s.npz' %
                    (dimension, run, session_index, control))
    if path.exists():
        with np.load(path) as saved:
            return saved['embedding'], float(saved['loss'])
    embedding, loss = fit_one(x_train, y_train, x_test, kwargs, seed,
                              shuffle_neural=(control == 'shuffled'))
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, embedding=embedding, loss=loss)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    return embedding, loss


def main(traceA1, traceAn, traceB1, traceB2, labelsA1, labelsAn, labelsB1, labelsB2,
         iterations, parameters, parameter_set_name, divisions, output_dir='.'):
    traces = [np.asarray(traceA1).T, np.asarray(traceAn).T,
              np.asarray(traceB1).T, np.asarray(traceB2).T]
    raw_labels = [labelsA1, labelsAn, labelsB1, labelsB2]
    # Match the standard held-out pipeline: randomized 50/50 split of complete
    # trials, with a reproducible but session-specific partition.
    sessions = [split_trials(x, y, divisions, fraction=.5, seed=1000 + i)
                for i, (x, y) in enumerate(zip(traces, raw_labels))]
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    cache = output / 'fit_cache'; cache.mkdir(exist_ok=True)
    path = output / ('consistency_results_heldout_%s_div%s.csv' %
                     (parameter_set_name, divisions))
    fields = ['parameter_set', 'divisions', 'dimension', 'run', 'control',
              'source', 'target', 'heldout_consistency', 'heldout_trials',
              'selected_runs', 'selected_loss']
    completed_dimensions = {d for d in OUTPUT_DIMENSIONS
                           if (output / ('dimension_%d.complete' % d)).exists()}
    if path.exists() and path.stat().st_size:
        with path.open(newline='') as f:
            old_rows = list(csv.DictReader(f))
        # Drop any dimension interrupted before its completion marker was made.
        kept_rows = [row for row in old_rows if int(row['dimension']) in completed_dimensions]
        if len(kept_rows) != len(old_rows):
            tmp_csv = path.with_suffix('.tmp')
            with tmp_csv.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader(); writer.writerows(kept_rows)
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp_csv, path)
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open('a', newline='', buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader(); f.flush(); os.fsync(f.fileno())
        for dimension in OUTPUT_DIMENSIONS:
            if dimension in completed_dimensions:
                print('Skipping completed dimension', dimension, flush=True)
                continue
            selected_cache = {'real': [], 'shuffled': []}
            for run in range(iterations):
                fits_by_control = {'real': [], 'shuffled': []}
                for session_index, (train, test) in enumerate(sessions):
                    x_train, y_train = train; x_test, _ = test
                    kwargs = model_kwargs(parameters, dimension)
                    for control in ['real', 'shuffled']:
                        seed = ((10000 if control == 'real' else 20000) * dimension
                                + 100 * run + session_index)
                        fits_by_control[control].append(load_or_fit(
                            cache, dimension, run, session_index, control,
                            x_train, y_train, x_test, kwargs, seed))
                for control in ['real', 'shuffled']:
                    selected_cache[control].append(fits_by_control[control])

            dim_rows = []
            for control in ['real', 'shuffled']:
                entries = selected_cache[control]
                best_runs, embeddings, losses = [], [], []
                for session_index in range(4):
                    best_run = min(range(len(entries)),
                                   key=lambda r: entries[r][session_index][1])
                    best_runs.append(best_run)
                    embeddings.append(entries[best_run][session_index][0])
                    losses.append(entries[best_run][session_index][1])
                scores, pairs, _ = consistency(embeddings)
                for score, pair in zip(scores, pairs):
                    dim_rows.append(dict(parameter_set=parameter_set_name,
                                         divisions=divisions, dimension=dimension,
                                         run=best_runs[int(pair[0])], control=control,
                                         source=int(pair[0]), target=int(pair[1]),
                                         heldout_consistency=float(score),
                                         heldout_trials=[len(s[1][0]) // 10 for s in sessions],
                                         selected_runs=best_runs,
                                         selected_loss=float(np.mean(losses))))
            writer.writerows(dim_rows); f.flush(); os.fsync(f.fileno())
            marker = output / ('dimension_%d.complete' % dimension)
            marker_tmp = marker.with_suffix('.tmp')
            marker_tmp.write_text('complete\n')
            os.replace(marker_tmp, marker)
            print('Checkpointed dimension', dimension, 'to', path, flush=True)
    print('Results saved to', path, flush=True)
    return path

"""Held-out counterpart of cond_consistencyAB_saved4_dims.py."""
import csv
import random
from datetime import datetime
from pathlib import Path

import numpy as np
from cebra import CEBRA
from consistency import consistency


OUTPUT_DIMENSIONS = [2, 5, 10]


def bin_labels(raw, divisions):
    raw = np.asarray(raw, dtype=float).ravel()
    if divisions == 2:
        return np.where((raw >= 1) & (raw <= 6), 1.,
                        np.where((raw >= 7) & (raw <= 10), 2., 0.))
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
    keep = []
    for start, end in zip(starts, ends):
        if end - start == 10 and np.array_equal(labels[start:end], np.arange(1, 11)):
            keep.append(np.arange(start, end))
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
    return (x[train_idx].reshape(-1, x.shape[-1]), y[train_idx].reshape(-1)), \
           (x[test_idx].reshape(-1, x.shape[-1]), y[test_idx].reshape(-1))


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
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    fit_x = x_train.copy()
    if shuffle_neural:
        fit_x = fit_x[np.random.permutation(len(fit_x))]
    model = CEBRA(**kwargs).fit(fit_x, y_train)
    return model.transform(x_test), float(model.state_dict_['loss'][-1])


def main(traceA1, traceAn, traceB1, traceB2, labelsA1, labelsAn, labelsB1, labelsB2,
         iterations, parameters, parameter_set_name, divisions, output_dir='.', train_fraction=.5):
    traces = [np.asarray(traceA1).T, np.asarray(traceAn).T,
              np.asarray(traceB1).T, np.asarray(traceB2).T]
    raw_labels = [labelsA1, labelsAn, labelsB1, labelsB2]
    sessions = []
    for session_index, (trace, raw) in enumerate(zip(traces, raw_labels)):
        train, test = split_trials(trace, raw, divisions, train_fraction,
                                   seed=1000 + session_index)
        sessions.append((train, test))
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    rows = []
    embedding_dir = output / 'heldout_embeddings'
    embedding_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for dimension in OUTPUT_DIMENSIONS:
        for run in range(iterations):
            real = []; shuffled = []
            for session_index, (train, test) in enumerate(sessions):
                x_train, y_train = train
                x_test, _ = test
                kwargs = model_kwargs(parameters, dimension)
                fits = []
                for control, seed, shuffle in (
                        ('real', 10000 * dimension + 100 * run + session_index, False),
                        ('shuffled', 20000 * dimension + 100 * run + session_index, True)):
                    checkpoint = checkpoint_dir / (
                        'dim%d_run%03d_%s_session%d.npz' %
                        (dimension, run, control, session_index))
                    if checkpoint.exists():
                        with np.load(checkpoint) as saved:
                            fit = (saved['embedding'], float(saved['loss']))
                        print('Resuming checkpoint:', checkpoint, flush=True)
                    else:
                        fit = fit_one(x_train, y_train, x_test, kwargs, seed,
                                      shuffle_neural=shuffle)
                        tmp = checkpoint.with_suffix('.tmp.npz')
                        np.savez_compressed(tmp, embedding=fit[0], loss=fit[1],
                                            dimension=dimension, run=run,
                                            control=control, session_index=session_index)
                        tmp.replace(checkpoint)
                    fits.append(fit)
                real.append(fits[0])
                shuffled.append(fits[1])
            # Preserve held-out latent coordinates and labels for Fig. 3c/3d.
            for control, fits in [('real', real), ('shuffled', shuffled)]:
                for session_index, fit in enumerate(fits):
                    np.savez_compressed(
                        embedding_dir / ('dim%d_run%03d_%s_session%d.npz' %
                                         (dimension, run, control, session_index)),
                        embedding=fit[0],
                        labels=sessions[session_index][1][1].astype(np.float64),
                        dimension=dimension, run=run, control=control,
                        session_index=session_index,
                        train_trials=len(sessions[session_index][0][0]) // 10,
                        heldout_trials=len(sessions[session_index][1][0]) // 10)
            # Match the historical pipeline's top-5%-by-training-loss
            # selection; with the usual 20 repeats this selects the winner.
            if run == 0:
                selected_cache = {'real': [], 'shuffled': []}
            for control, fits in [('real', real), ('shuffled', shuffled)]:
                embeddings = [fit[0] for fit in fits]
                # Store each run's held-out embedding for selection below.
                selected_cache.setdefault(control, []).append((embeddings, [fit[1] for fit in fits]))

        # The loop above fits one complete set per repeat. Select the run with
        # the lowest mean final loss across the four sessions, as in the old
        # top-5%-by-loss pipeline, then score only its held-out embeddings.
        for control in ['real', 'shuffled']:
            run_entries = selected_cache[control]
            # Historical code selected the lowest-loss model independently
            # for each session, not one shared repeat across sessions.
            best_runs = []
            embeddings = []
            losses = []
            for session_index in range(4):
                best_run = min(range(len(run_entries)),
                               key=lambda r: run_entries[r][1][session_index])
                best_runs.append(best_run)
                embeddings.append(run_entries[best_run][0][session_index])
                losses.append(run_entries[best_run][1][session_index])
            for _ in [0]:
                scores, pairs, _ = consistency(embeddings)
                for score, pair in zip(scores, pairs):
                    rows.append(dict(parameter_set=parameter_set_name, divisions=divisions,
                                     dimension=dimension, run=best_run, control=control,
                                     source=int(pair[0]), target=int(pair[1]),
                                     heldout_consistency=float(score),
                                     heldout_trials=[len(s[1][0]) // 10 for s in sessions],
                                     selected_runs=best_runs, selected_loss=float(np.mean(losses))))
        print('dimension', dimension, 'completed', iterations, 'fits', flush=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = output / ('consistency_results_heldout_%s_div%s_%s.csv' %
                     (parameter_set_name, divisions, stamp))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print('Results saved to', path, flush=True)
    return rows

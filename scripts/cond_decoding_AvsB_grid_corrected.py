"""Corrected conditioning A-to-B CEBRA parameter grid.

Keeps MAT files read-only, uses integer phase labels, complete-trial splits,
edge-padded trials, and scores held-out task samples only.
"""
import argparse
import csv
from datetime import datetime
from itertools import product
from pathlib import Path
import numpy as np
import cebra
from cebra import CEBRA
from sklearn.neighbors import KNeighborsClassifier
from scripts.cond_trial_utils import split_and_pack_trials, pack


def numbers(value):
    return [float(x) for x in value.split(',')]


def labels5(raw, divisions):
    raw = np.asarray(raw).astype(float).ravel()
    keep = raw > 0
    raw = raw[keep]
    if divisions == 2:
        out = np.where(raw <= 6, 1, 2)
    elif divisions == 5:
        out = np.minimum(((raw - 1) // 2 + 1), 5)
    elif divisions == 10:
        out = raw
    else:
        raise ValueError('divisions must be 2, 5, or 10')
    return out.astype(np.int64), keep


def complete_trials(trace, raw_labels, divisions):
    """Extract only contiguous complete 10-frame trials before binning."""
    trace = np.asarray(trace)
    raw = np.asarray(raw_labels, dtype=float).ravel()
    n = min(len(trace), len(raw))
    trace, raw = trace[:n], raw[:n]
    positive = raw > 0
    starts = np.flatnonzero(positive & ~np.r_[False, positive[:-1]])
    ends = np.flatnonzero(positive & ~np.r_[positive[1:], False]) + 1
    accepted = []
    for start, end in zip(starts, ends):
        if end - start == 10 and np.array_equal(raw[start:end], np.arange(1, 11)):
            accepted.append(np.arange(start, end))
    if not accepted:
        raise ValueError('No complete contiguous 1..10 trials were found')
    indices = np.concatenate(accepted)
    selected_raw = raw[indices]
    labels, _ = labels5(selected_raw, divisions)
    return trace[indices], labels


def task_z(model, packed):
    z = model.transform(packed[0])
    return np.concatenate([z[i:i + 10] for i in range(5, len(z), 20)])


def score(z_train, y_train, z_test, y_test):
    dec = KNeighborsClassifier(n_neighbors=min(32, len(y_train)), metric='cosine')
    dec.fit(z_train, y_train)
    return float(dec.score(z_test, y_test))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('traceA'); p.add_argument('traceB')
    p.add_argument('labelsA'); p.add_argument('labelsB')
    p.add_argument('divisions', type=int); p.add_argument('pretrial', type=int)
    p.add_argument('--learning_rate', required=True, type=numbers)
    p.add_argument('--min_temperature', required=True, type=numbers)
    p.add_argument('--max_iterations', required=True, type=numbers)
    p.add_argument('--distance', choices=['cosine', 'euclidean'], required=True)
    p.add_argument('--temperature-mode', choices=['auto', 'constant'], required=True)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args()
    if a.output is None:
        a.output = Path('conditioning_grid_corrected_%s_%s_%s.csv' %
                        (a.distance, a.temperature_mode,
                         datetime.now().strftime('%Y%m%d_%H%M%S')))
    xa = cebra.load_data(file=a.traceA).T.astype(np.float32)
    xb = cebra.load_data(file=a.traceB).T.astype(np.float32)
    la_raw = cebra.load_data(file=a.labelsA)[0].ravel()
    lb_raw = cebra.load_data(file=a.labelsB)[0].ravel()
    xa, la = complete_trials(xa, la_raw, a.divisions)
    xb, lb = complete_trials(xb, lb_raw, a.divisions)
    n = min(len(xa), len(xb), len(la), len(lb)); n -= n % 10
    xa, xb, la, lb = xa[:n], xb[:n], la[:n], lb[:n]
    results = []
    for lr, temp, iters in product(a.learning_rate, a.min_temperature, a.max_iterations):
        scores_a, scores_b = [], []
        for run in range(a.repeats):
            train_a, test_a = split_and_pack_trials(xa, la, bins=a.divisions)
            ext_b = pack(xb.reshape(-1, 10, xb.shape[1]), lb.reshape(-1, 10))
            kwargs = dict(learning_rate=lr, max_iterations=int(iters),
                          model_architecture='offset10-model', batch_size=512,
                          temperature_mode=a.temperature_mode, output_dimension=3,
                          distance=a.distance, conditional='time_delta',
                          device='cuda_if_available', num_hidden_units=32,
                          time_offsets=1, verbose=False)
            kwargs['min_temperature' if a.temperature_mode == 'auto' else 'temperature'] = temp
            model = CEBRA(**kwargs).fit(train_a[0], train_a[1])
            ztr = task_z(model, train_a); zte = task_z(model, test_a); zb = task_z(model, ext_b)
            scores_a.append(score(ztr, train_a[2], zte, test_a[2]))
            scores_b.append(score(ztr, train_a[2], zb, lb))
        results.append(dict(learning_rate=lr, temperature=temp, max_iterations=int(iters),
                            heldout_mean=np.mean(scores_a), heldout_sem=np.std(scores_a, ddof=1) / np.sqrt(len(scores_a)),
                            transfer_mean=np.mean(scores_b), transfer_sem=np.std(scores_b, ddof=1) / np.sqrt(len(scores_b)),
                            repeats=a.repeats))
        print(results[-1], flush=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)


if __name__ == '__main__':
    main()

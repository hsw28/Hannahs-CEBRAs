"""Trial-aware packing for conditioning CEBRA analyses.

The source MAT files remain unchanged.  Each task trial is packed separately
with five edge-padded samples on either side, matching offset10-model's
receptive field.  Decoder labels are returned only for the real task samples.
"""

import numpy as np


def split_and_pack_trials(trace, labels, train_fraction=0.75, bins=None):
    trace = np.asarray(trace)
    labels = np.asarray(labels)
    if len(trace) != len(labels) or len(trace) % 10 != 0:
        raise ValueError("Conditioning traces must contain complete 10-sample trials.")
    n_trials = len(labels) // 10
    traces = trace.reshape(n_trials, 10, *trace.shape[1:])
    labs = labels.reshape(n_trials, 10)
    if bins is not None:
        expected = np.repeat(np.arange(1, bins + 1), 10 // bins)
        if not np.all(labs == expected):
            raise ValueError("Task labels are not in the expected within-trial order.")
    n_train = int(n_trials * train_fraction)
    if n_train < 1 or n_train >= n_trials:
        raise ValueError("Train fraction must leave at least one complete test trial.")
    return pack(traces[:n_train], labs[:n_train]), pack(traces[n_train:], labs[n_train:])


def pack(traces, labels):
    xs, ys, task_labels = [], [], []
    for trial, lab in zip(traces, labels):
        # Five samples on each side keep offset10 context inside this trial.
        xs.extend([trial[0]] * 5)
        ys.extend([0] * 5)
        xs.extend(trial)
        ys.extend(lab.astype(np.int64))
        xs.extend([trial[-1]] * 5)
        ys.extend([0] * 5)
        task_labels.extend(lab.astype(np.int64))
    return (np.asarray(xs, dtype=np.float32),
            np.asarray(ys, dtype=np.int64),
            np.asarray(task_labels, dtype=np.int64))

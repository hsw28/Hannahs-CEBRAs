"""Shared inputs, complete trials, and run provenance."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RATS = {"rat0222": "0222", "rat0307": "0307", "rat0313": "0313",
        "rat0314": "314", "rat0816": "0816"}
PARAMETERS = {
    "rat0222": (.0055, 1.5, 77000, "euclidean", "constant"),
    "rat0307": (.0025, 4., 70000, "euclidean", "constant"),
    "rat0313": (.0035, 1.67, 20000, "cosine", "auto"),
    "rat0314": (.0075, 1.67, 18000, "euclidean", "constant"),
    "rat0816": (.0095, 2.66, 25000, "cosine", "constant"),
}
SESSIONS = {"An": 1001, "B1": 1002}
OUTCOMES = ("within_an", "transfer_b1", "geometry")
STRATEGIES = ("most", "random", "least")


def options(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("pilot.json"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke-iterations", type=int)
    return p


def config(args):
    cfg = json.loads(args.config.read_text())
    if (sorted(set(cfg["fractions"])) != cfg["fractions"] or
            cfg["fractions"][0] != 0 or cfg["fractions"][-1] >= 1):
        raise ValueError("Expected increasing unique fractions starting at zero and below one")
    if not cfg["rats"] or len(set(cfg["rats"])) != len(cfg["rats"]):
        raise ValueError("Expected unique animal IDs")
    args.fig2 = cfg.get("protocol") == "fig2"
    return cfg


def variables(data, rat):
    folder = data / ("rat" + RATS[rat]) / "cebra_variables"
    if rat == "rat0314" and not folder.is_dir():
        alternate = data / rat / "cebra_variables"
        if alternate.is_dir():
            return alternate
    return folder


def read_mat(folder, name):
    values = loadmat(folder / (name + ".mat"))
    return values[name] if name in values else next(
        val for key, val in values.items() if not key.startswith("__"))


def load_session(data, rat, session, fig2=False):
    folder = variables(data, rat)
    registered = read_mat(folder, "traceAnB1_" + session)
    original = read_mat(folder, "trace" + session)
    # Identify cells in the original MATLAB session, retaining Fig. 2 row order.
    lookup = {}
    for i, row in enumerate(original, 1):
        lookup.setdefault(row.tobytes(), []).append(i)
    candidates = [lookup.get(row.tobytes(), []) for row in registered]
    if any(len(match) != 1 for match in candidates):
        raise ValueError(f"{rat} {session}: ambiguous or missing original trace row")
    cells = np.array([match[0] for match in candidates])
    if len(np.unique(cells)) != len(cells):
        raise ValueError(f"{rat} {session}: duplicate registered cells")
    raw = read_mat(folder, "eyeblink" + session)[0].ravel()
    if registered.shape[1] != len(raw):
        raise ValueError(f"{rat} {session}: trace and label lengths differ")
    positive = raw > 0
    starts = np.flatnonzero(positive & ~np.r_[False, positive[:-1]])
    ends = np.flatnonzero(positive & ~np.r_[positive[1:], False]) + 1
    frames = np.array([np.arange(i, j) for i, j in zip(starts, ends)
                       if j-i == 10 and np.array_equal(raw[i:j], np.arange(1, 11))])
    if frames.ndim != 2:
        raise ValueError(f"{rat} {session}: no complete trials")
    x = np.ascontiguousarray(registered.T[frames], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{rat} {session}: nonfinite trial data")
    if fig2:
        selected = np.flatnonzero(positive)
        if len(selected) % 10 == 9:
            selected = selected[9:]
        if not np.array_equal(selected, frames.ravel()):
            raise ValueError(f"{rat} {session}: Fig. 2 frames differ from complete trials")
        # Only fully training-side trials are eligible for ranking and activity.
        cut = int(.75 * len(selected)) // 10
        return x, cells, frames, np.arange(cut), np.arange(cut, len(frames))
    order = np.random.RandomState(SESSIONS[session]).permutation(len(frames))
    cut = len(order) // 2
    return x, cells, frames, order[:cut], order[cut:]


def labels(shape):
    return np.tile(np.repeat(np.arange(1, 6, dtype=np.float32), 2), shape // 10)


def atomic_csv(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(path)


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def trial_starts(frames, indices):
    return (frames[indices, 0] + 1).tolist()


@contextmanager
def exclusive_run(path):
    """Serialize duplicate workers for the same output while allowing other jobs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield

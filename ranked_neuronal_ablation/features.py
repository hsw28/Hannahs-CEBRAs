"""Export companion measurements only after exact source-trace verification."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

from common import atomic_csv, config, load_session, options, read_mat, variables


def intervals(cs, start, end):
    bounds = np.column_stack([np.maximum(cs, start), np.minimum(cs+2, end)])
    merged = []
    for lo, hi in bounds[np.argsort(bounds[:, 0])]:
        if hi <= lo:
            continue
        if merged and lo < merged[-1][1]:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    return np.asarray(merged).reshape(-1, 2)


def in_windows(events, windows):
    hits = np.zeros(events.shape, dtype=bool)
    for start, end in windows:
        hits |= (events >= start) & (events < end)
    return hits


def export(args, rat, verified):
    _, cells, frames, train, _ = load_session(args.data, rat, "An", args.fig2)
    _, b_cells, _, _, _ = load_session(args.data, rat, "B1", args.fig2)
    registered = read_mat(variables(args.data, rat), "traceAnB1_An")
    fingerprint = sha256(np.asarray(registered, dtype="<f8").tobytes(order="C"))
    fingerprint.update(np.asarray(frames[train], dtype="<i8").tobytes(order="C"))
    fingerprint = fingerprint.hexdigest()
    if verified is not None:
        table = verified[verified.rat == rat].sort_values("registered_row")
        if (table.source_sha256.unique().tolist() != [fingerprint] or
                not np.array_equal(table.registered_row, np.arange(1, len(cells)+1)) or
                not np.array_equal(table.an_cell, cells) or
                not np.array_equal(table.b1_cell, b_cells)):
            raise ValueError(f"{rat}: verified companion export does not match this registration or split")
        save_table(args, rat, train, table)
        return

    import h5py

    with h5py.File(args.companion or args.data / "tebc_paper_data3.mat") as f:
        g = f[rat]
        day = "".join(map(chr, g["An"][:].ravel()))
        original = read_mat(variables(args.data, rat), "traceAn")
        if not np.array_equal(g["Ca_traces"][f"CA_traces_{day}"][:].T, original):
            raise ValueError(f"{rat}: companion cell ordering could not be verified")
        mi = g["MI_noCSUS15"][f"MI_{day}"][:].ravel()
        shuffle = g["MI_noCSUS15_shuff"][f"MI_{day}"][2]
        events = g["Ca_peaks"][f"CA_peaks_{day}"][:].T[cells-1]
        ts = g["Ca_ts"][f"CA_time_{day}"][1] / 1000
        cs = g["CS_times"][f"CS_{day}"][:].ravel()
        mod = np.full(len(cells), np.nan)
        if "mod" in g and f"mod_{day}" in g["mod"]:
            value = g["mod"][f"mod_{day}"]
            # Saved legacy array contains full-window task modulation p-values.
            if isinstance(value, h5py.Dataset) and value.size == len(original):
                p = value[:].ravel()[cells-1]
                mod = np.where(np.isfinite(p), (p < .05).astype(float), np.nan)

    # CEBRA's exported traces are half-rate. Match CS timestamps using the
    # start frame of each complete trial, then require a unique match.
    frame_indices = 2*frames[:, 0]
    onset = ts[frame_indices]
    nearest = np.argmin(np.abs(onset[:, None] - cs[None, :]), axis=1)
    error = np.abs(onset - cs[nearest])
    if len(np.unique(nearest)) != len(frames) or np.max(error) > .20:
        raise ValueError(f"{rat}: ambiguous frame-to-CS alignment, max error {max(error):.3f} s")
    start, end = max(ts[0], 0), ts[-1]
    all_windows = intervals(cs, start, end)
    train_windows = intervals(cs[nearest[train]], start, end)
    full_duration = np.diff(all_windows, axis=1).sum()
    train_duration = np.diff(train_windows, axis=1).sum()
    valid = np.isfinite(events) & (events > start) & (events < end)
    non_task = (valid & ~in_windows(events, all_windows)).sum(axis=1)/(end-start-full_duration)
    task = (valid & in_windows(events, train_windows)).sum(axis=1)/train_duration
    table = pd.DataFrame(dict(rat=rat, day=day, source_sha256=fingerprint,
                              registered_row=np.arange(1, len(cells)+1),
                              an_cell=cells, b1_cell=b_cells, spatial_mi=mi[cells-1],
                              mi_shuffle_percentile=shuffle[cells-1],
                              place_cell=np.where(np.isfinite(shuffle[cells-1]),
                                                  (shuffle[cells-1] > .95).astype(float), np.nan),
                              task_modulated_descriptive=mod, non_task_hz=non_task, task_hz=task,
                              max_cs_alignment_error_s=max(error)))
    save_table(args, rat, train, table)


def save_table(args, rat, train, table):
    atomic_csv(table, args.out / rat / "cell_features.csv")
    print(f"{rat}: {len(table)} registered neurons, {len(train)} A(n) training trials, "
          f"{int(table.place_cell.sum())} place cells", flush=True)


if __name__ == "__main__":
    p = options(__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--companion", type=Path)
    source.add_argument("--verified-features", type=Path)
    args = p.parse_args()
    verified = pd.read_csv(args.verified_features) if args.verified_features else None
    for rat in config(args)["rats"]:
        export(args, rat, verified)

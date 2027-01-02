#!/usr/bin/env python3
"""Inference-only boundary sensitivity for saved Figure 4 held-out CEBRA models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from cond_consistency_across_rats_heldout import load_session


def load_cpu_model(path):
    import cebra
    import torch
    from cebra.integrations.sklearn.cebra import _load_cebra_with_sklearn_backend

    # CEBRA's sklearn loader reconstructs on the saved device even when
    # torch.load maps tensors to CPU. Change the device in memory first.
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        checkpoint["args"]["device"] = "cpu"
        checkpoint["state"]["device_"] = "cpu"
        return _load_cebra_with_sklearn_backend(checkpoint)
    if isinstance(checkpoint, cebra.CEBRA):
        return checkpoint.to("cpu")
    raise ValueError("Unsupported CEBRA checkpoint")


def unpack_trials(x, y, trial_ids):
    ids = np.asarray(trial_ids).reshape(-1)
    n_trials = len(x) // 10
    if len(ids) > n_trials:
        ids = ids.reshape(-1, 10)
        if not np.all(ids == ids[:, :1]):
            raise ValueError("Expected ten consecutive frames per trial")
        ids = ids[:, 0]
    return (x.reshape(-1, 10, x.shape[-1])[ids].reshape(-1, x.shape[-1]),
            y.reshape(-1, 10)[ids].reshape(-1))


def recover_trial_order(model, x, train_z, test_z):
    """Recover trial IDs when older files contain repeated fold labels.

    Frame 5 has a complete offset-10 receptive field inside its own trial.
    Its embedding can therefore identify the source trial without knowing
    the order of neighboring trials.
    """
    n = len(x) // 10
    old = model.pad_before_transform
    try:
        model.pad_before_transform = False
        centers = model.transform(np.ascontiguousarray(x))[::10]
    finally:
        model.pad_before_transform = old
    wanted = np.concatenate([train_z[5::10], test_z[5::10]])
    distances = cdist(wanted, centers)
    ids = distances.argmin(axis=1)
    if len(np.unique(ids)) != len(ids) or distances[np.arange(len(ids)), ids].max() > 3e-2:
        raise ValueError("Cannot uniquely recover trial order from saved embeddings")
    cut = len(train_z) // 10
    return ids[:cut], ids[cut:]


def window_embeddings(model, x, mode, left, right, rng, batch=64):
    """Evaluate independent windows, preserving the original end padding."""
    offsets = np.arange(-left, right)
    result = []
    n = len(x)
    for start in range(0, n, batch):
        centers = np.arange(start, min(start + batch, n))
        positions = np.clip(centers[:, None] + offsets, 0, n - 1)
        trial = centers // 10
        crosses = positions // 10 != trial[:, None]
        if mode == "clamp":
            positions = np.clip(positions, trial[:, None] * 10, trial[:, None] * 10 + 9)
        elif mode == "shuffle":
            # Replace only foreign-trial frames with the same phase from
            # one other trial per side of the boundary in each window.
            other = (trial[:, None] + rng.integers(1, n // 10, size=(len(trial), 2))) % (n // 10)
            other = np.where(positions < trial[:, None] * 10, other[:, :1], other[:, 1:])
            positions = np.where(crosses, other * 10 + positions % 10, positions)
        elif mode != "original":
            raise ValueError(mode)
        windows = np.ascontiguousarray(x[positions])
        flat = windows.reshape(-1, x.shape[-1])
        # With padding disabled, a valid convolution yields one embedding
        # at each window start. Discard outputs spanning adjacent windows.
        old = model.pad_before_transform
        try:
            model.pad_before_transform = False
            z = model.transform(flat)[::len(offsets)]
        finally:
            model.pad_before_transform = old
        if len(z) != len(centers):
            raise ValueError("Unexpected convolution output length")
        result.append(z)
    return np.concatenate(result)


def main():
    import cebra
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="data_eyeblink directory")
    p.add_argument("--models", type=Path, required=True, help="figure4_heldout_models directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rats", nargs="+", default=["0816"])
    p.add_argument("--sessions", nargs="+", default=["An", "B1"], choices=["An", "B1"])
    p.add_argument("--dimension", type=int, default=3)
    p.add_argument("--runs", type=int, default=1, help="Number of saved runs, starting at 000")
    p.add_argument("--shuffle-repeats", type=int, default=3)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rat in args.rats:
        folder = args.models / ("rat" + rat) / "CSUS5"
        data = {}
        for session in args.sessions:
            data_folder = args.data / ("rat" + rat) / "cebra_variables"
            if not data_folder.is_dir() and rat == "0314":
                data_folder = args.data / "rat314" / "cebra_variables"
            x, y, _ = load_session(data_folder, session, 5)
            data[session] = (x, y)
        for run in range(args.runs):
            for session in args.sessions:
                name = f"{session}_dim{args.dimension}_run{run:03d}"
                # These files preserve the actual split and trial order used
                # to train this particular model.
                with np.load(folder / "heldout_embeddings" / (name + ".npz")) as saved:
                    train_ids = saved["trial_ids_train"]
                    test_ids = saved["trial_ids_test"]
                    train_y_saved = saved["labels_train"]
                    test_y_saved = saved["labels_test"]
                    train_z = saved["embedding_train"]
                    test_z_saved = saved["embedding_test"]
                x, y = data[session]
                model = load_cpu_model(folder / "models" / (name + ".pt"))
                if len(np.unique(np.r_[train_ids, test_ids])) != (len(train_z) + len(test_z_saved)) // 10:
                    train_ids, test_ids = recover_trial_order(model, x, train_z, test_z_saved)
                    print(f"{rat} {name}: recovered trial order from interior embeddings", flush=True)
                _, train_y = unpack_trials(x, y, train_ids)
                test_x, test_y = unpack_trials(x, y, test_ids)
                if not np.array_equal(train_y, train_y_saved) or not np.array_equal(test_y, test_y_saved):
                    raise ValueError(f"{rat} {name}: labels do not match saved split")
                # Only load trusted, locally produced PyTorch checkpoints.
                left, right = model.offset_.left, model.offset_.right
                if (left, right) != (5, 5):
                    raise ValueError(f"Expected offset10, got {(left, right)}")
                decoder = KNeighborsClassifier(n_neighbors=32, metric="cosine").fit(train_z, train_y)
                original = window_embeddings(model, test_x, "original", left, right, np.random.default_rng(0))
                error = float(np.max(np.abs(original - test_z_saved)))
                mean_error = float(np.mean(np.abs(original - test_z_saved)))
                if error > 0.05 or mean_error > 0.002:
                    raise ValueError(f"{rat} {name}: baseline differs from saved embeddings (max {error:g}); check data/model versions")
                t = np.arange(len(test_x))
                boundary = ((t % 10) < left) | ((t % 10) >= 10 - (right - 1))
                # Outer sequence padding is unchanged in all conditions.
                for mode, repeat in [("original", 0), ("clamp", 0)] + [
                        ("shuffle", j) for j in range(args.shuffle_repeats)]:
                    z = original if mode == "original" else window_embeddings(
                        model, test_x, mode, left, right, np.random.default_rng(1000 + repeat))
                    pred = decoder.predict(z)
                    shift = np.linalg.norm(z - original, axis=1)
                    regions = [("all", np.ones(len(t), dtype=bool)),
                               ("boundary", boundary), ("interior", ~boundary)]
                    regions += [(f"phase_{phase}", test_y == phase) for phase in range(1, 6)]
                    regions += [(f"frame_{frame + 1}", t % 10 == frame) for frame in range(10)]
                    for region, mask in regions:
                        if not mask.any():
                            continue
                        rows.append(dict(rat=rat, session=session, run=run, dimension=args.dimension,
                                         condition=mode, shuffle_repeat=repeat, region=region,
                                         n=int(mask.sum()), accuracy=(float(np.mean(test_y[mask] == pred[mask]))
                                             if np.unique(test_y[mask]).size == 1 else
                                             balanced_accuracy_score(test_y[mask], pred[mask])),
                                         mean_embedding_shift=float(shift[mask].mean()),
                                         saved_baseline_max_error=error, saved_baseline_mean_error=mean_error))
                print(f"Completed {rat} {name}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "boundary_sensitivity.csv", index=False)
    keys = ["rat", "session", "run", "dimension", "region"]
    baseline = table[table.condition == "original"][keys + ["accuracy"]].rename(
        columns={"accuracy": "original_accuracy"})
    paired = table.merge(baseline, on=keys, validate="many_to_one")
    paired["change_pp"] = 100 * (paired.accuracy - paired.original_accuracy)
    paired.to_csv(args.out / "boundary_paired.csv", index=False)
    (args.out / "settings.json").write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))


if __name__ == "__main__":
    main()

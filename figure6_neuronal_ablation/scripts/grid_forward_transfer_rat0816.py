"""Resumable hyperparameter grid for rat0816 forward-context A(n)->B(1) decoding."""
import argparse
import fcntl
import itertools
import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from common import PARAMETERS, load_session, read_mat, variables
from window_rat3 import WindowEncoder, make_windows, embed


# Centered on rat0816's current values: learning rate .0095, temperature 2.66,
# and 25,000 iterations. Temperature is passed as min_temperature in auto mode.
LEARNING_RATES = (0.0025, 0.004, 0.006, 0.0095, 0.0135, 0.019, 0.028)
MIN_TEMPERATURES = (0.25, 0.5, 1.0, 1.67, 2.66, 4.0, 6.0)
# Current setting is 25,000; only 20,000 is lower and all remaining options
# are higher, extending to 100,000 iterations.
ITERATIONS = (20_000, 30_000, 40_000, 50_000, 75_000, 100_000)
EXTENDED_ITERATIONS = (110_000, 125_000, 150_000, 200_000, 250_000, 300_000)
RAT0314_ITERATIONS = (60_000, 75_000, 100_000, 125_000, 150_000, 200_000, 250_000, 300_000)
THREE_D_RATES = (0.000055, 0.00055, 0.003, 0.0066, 0.009, 0.0055)
THREE_D_TEMPERATURES = (1e-9, 0.33, 0.66, 1.0, 1.67, 2.66, 4.0)
SEEDS = (20001, 20101)
WIDTH = 10
CONTEXT = "forward"
RAT = "rat0816"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        tmp = Path(handle.name)
    tmp.replace(path)


def load_data(data_root):
    sessions = {}
    padding = WIDTH - 1
    for session in ("An", "B1"):
        original, _, frames, _, _ = load_session(data_root, RAT, session)
        raw = read_mat(variables(data_root, RAT), "traceAnB1_" + session).T
        indices = frames[:, :1] + np.arange(-padding, 10 + padding)
        # Forward windows use the task frame and the next WIDTH-1 frames.
        # The unused prefix is clipped only when constructing the blocks.
        valid = (indices[:, padding:].min(1) >= 0) & (indices.max(1) < len(raw))
        if session == "An":
            # Match hold_out(..., .75): chronological first 75% for A training.
            cut = int(0.75 * len(frames))
            train_ids = np.arange(cut)
            test_ids = np.arange(cut, len(frames))
        else:
            # The historical A-to-B grid evaluates on all of B.
            train_ids = np.array([], dtype=int)
            test_ids = np.arange(len(frames))
        train_ids = train_ids[valid[train_ids]]
        test_ids = test_ids[valid[test_ids]]
        if session == "An":
            # Keep A validation windows disjoint from A training windows.
            used = np.unique(indices[train_ids, padding:])
            test_ids = np.array(
                [i for i in test_ids if not np.isin(indices[i, padding:], used).any()],
                dtype=int,
            )
        if (session == "An" and not len(train_ids)) or (session == "B1" and not len(test_ids)):
            raise ValueError(f"{session}: no complete forward-context windows remain")
        blocks = np.zeros((len(frames), indices.shape[1], raw.shape[1]), dtype=np.float32)
        blocks[valid] = raw[indices[valid].clip(0, len(raw) - 1)].astype(np.float32)
        assert np.array_equal(blocks[valid, padding:padding + 10], original[valid])
        sessions[session] = (original, blocks, train_ids, test_ids)
        print(f"{session}: {len(train_ids)} training and {len(test_ids)} held-out trials", flush=True)
    return sessions


def checkpoint_path(root, lr, temp, iterations, seed):
    return root / (
        f"lr-{lr:.5g}_minT-{temp:.5g}_steps-{iterations}_seed-{seed}.json"
    )


def fit_one(sessions, root, lr, min_temp, iterations, seed, dimensions=2, distance="cosine"):
    checkpoint = checkpoint_path(root, lr, min_temp, iterations, seed)
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved.get("status") == "complete":
            return saved

    started = time.monotonic()
    train_seed = seed
    np.random.seed(train_seed)
    random.seed(train_seed)
    torch.manual_seed(train_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    kwargs = dict(
        model_architecture="offset10-model",
        batch_size=512,
        learning_rate=lr,
        output_dimension=dimensions,
        max_iterations=iterations,
        distance=distance,
        conditional="time_delta",
        device="cuda",
        num_hidden_units=32,
        time_offsets=1,
        verbose=False,
        temperature_mode="auto",
        min_temperature=min_temp,
    )
    model = WindowEncoder(**kwargs)
    model.blocks = None
    recorded, blocks, train_ids, _ = sessions["An"]
    train_w, train_c, train_t = make_windows(
        recorded, blocks, train_ids, np.arange(10), WIDTH, CONTEXT, WIDTH - 1
    )
    train_y = (train_t % 10 // 2 + 1).astype("float32")
    train_centers = train_w[np.arange(len(train_w)), train_c]
    model.windows = train_w
    model.fit(train_centers, train_y)

    train_z = embed(model, train_w, train_c, WIDTH // 2)
    decoder = KNeighborsClassifier(n_neighbors=32, metric="cosine").fit(train_z, train_y)

    recorded_b, blocks_b, _, test_ids_b = sessions["B1"]
    cross_w, cross_c, cross_t = make_windows(
        recorded_b, blocks_b, test_ids_b, np.arange(10), WIDTH, CONTEXT, WIDTH - 1
    )
    cross_y = (cross_t % 10 // 2 + 1).astype("float32")
    cross_z = embed(model, cross_w, cross_c, WIDTH // 2)
    result = dict(
        status="complete",
        rat=RAT,
        context=CONTEXT,
        split_protocol="first 75% of complete A(n) trials for training; all valid B(1) trials for transfer",
        target="held-out B(1) decoded by A(n) model",
        learning_rate=lr,
        min_temperature=min_temp,
        temperature_mode="auto",
        distance=distance,
        iterations=iterations,
        seed=seed,
        transfer_balanced_accuracy=float(balanced_accuracy_score(cross_y, decoder.predict(cross_z))),
        train_trials=len(train_ids),
        test_b1_trials=len(test_ids_b),
        seconds=time.monotonic() - started,
    )
    if dimensions == 3:
        result["output_dimension"] = 3
    atomic_json(checkpoint, result)
    print(
        f"done lr={lr:g} minT={min_temp:g} steps={iterations} seed={seed} "
        f"B1_transfer={result['transfer_balanced_accuracy']:.4f} "
        f"seconds={result['seconds']:.1f}",
        flush=True,
    )
    return result


def write_summary(root):
    # Serialize summary generation across the two Slurm tasks.
    with (root / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))
                if p.name != "grid.json"]
        rows = [row for row in rows if row.get("status") == "complete"]
        if rows:
            path = root / "scores.csv"
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(rows).sort_values(
                ["learning_rate", "min_temperature", "iterations", "seed"]
            ).to_csv(tmp, index=False)
            tmp.replace(path)


def run_shared(sessions, root, grid, dimensions, chunk_seconds, distance="cosine"):
    """Claim individual fits so normal and preemptable workers can cooperate."""
    locks = root / ".fit_locks"
    locks.mkdir(exist_ok=True)
    started = time.monotonic()
    completed = 0
    while True:
        unfinished = False
        worked = False
        for lr, temp, iterations, seed in grid:
            checkpoint = checkpoint_path(root, lr, temp, iterations, seed)
            if checkpoint.exists() and json.loads(checkpoint.read_text()).get("status") == "complete":
                continue
            unfinished = True
            if completed and time.monotonic() - started >= chunk_seconds:
                write_summary(root)
                return 75
            with (locks / (checkpoint.name + ".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                # Another worker may have finished before we acquired the lock.
                if checkpoint.exists() and json.loads(checkpoint.read_text()).get("status") == "complete":
                    continue
                fit_one(sessions, root, lr, temp, iterations, seed, dimensions, distance)
                completed += 1
                if completed % 10 == 0:
                    write_summary(root)
                worked = True
        if not unfinished:
            write_summary(root)
            print(f"Shared grid complete at {root / 'scores.csv'}", flush=True)
            return 0
        if not worked:
            time.sleep(15)


def main():
    global RAT
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(os.environ.get(
        "DATA", Path.home() / "Programming/data_eyeblink")))
    parser.add_argument("--profile", choices=("standard", "extended", "rat0314",
                                               "rat0816_3d", "rat0314_3d"), default="standard")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--chunk-seconds", type=int, default=21_600,
                        help="Stop between fits after this time so Slurm can requeue safely.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shared-queue", action="store_true",
                        help="Claim fits using shared file locks across GPU workers.")
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("--shard must be between 0 and --shards minus one")
    is_3d = args.profile.endswith("_3d")
    RAT = "rat0314" if args.profile in ("rat0314", "rat0314_3d") else "rat0816"
    iterations = {"standard": ITERATIONS, "extended": EXTENDED_ITERATIONS,
                  "rat0314": RAT0314_ITERATIONS, "rat0816_3d": RAT0314_ITERATIONS,
                  "rat0314_3d": RAT0314_ITERATIONS}[args.profile]
    rates = THREE_D_RATES if is_3d else LEARNING_RATES
    temperatures = THREE_D_TEMPERATURES if is_3d else MIN_TEMPERATURES
    dimensions = 3 if is_3d else 2
    default_folder = {"standard": "grid_rat0816_forward_transfer_75A_allB",
                      "extended": "grid_rat0816_forward_transfer_75A_allB_extended",
                      "rat0314": "grid_rat0314_forward_transfer_75A_allB",
                      "rat0816_3d": "grid_rat0816_forward_transfer_75A_allB_3d",
                      "rat0314_3d": "grid_rat0314_forward_transfer_75A_allB_3d"}[args.profile]
    root = (args.out or Path("results") / default_folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lr0, temp0, steps0, distance, mode = PARAMETERS[RAT]
    full_grid = list(itertools.product(rates, temperatures, iterations, SEEDS))
    # Keep both seeds of each setting on the same task.
    grid = [item for i, item in enumerate(full_grid)
            if (i // len(SEEDS)) % args.shards == args.shard]
    spec = dict(
        rat=RAT, context=CONTEXT, target="held-out B(1) transfer from A(n)",
        split_protocol="first 75% of complete A(n) trials for training; all valid B(1) trials for transfer",
        distance="cosine", temperature_mode="auto", learning_rates=list(rates),
        min_temperatures=list(temperatures), iterations=list(iterations), seeds=list(SEEDS),
        total_fits=len(full_grid), baseline=dict(learning_rate=lr0, temperature=temp0,
                                             iterations=steps0, temperature_mode=mode),
    )
    if is_3d:
        spec["output_dimension"] = dimensions
    spec_path = root / "grid.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError(f"Grid definition changed; choose a new output directory: {root}")
    atomic_json(spec_path, spec)
    print(f"Shard {args.shard + 1}/{args.shards}: {len(grid)} assigned fits", flush=True)
    sessions = load_data(args.data)
    if args.shared_queue:
        return run_shared(sessions, root, full_grid, dimensions, args.chunk_seconds)
    started = time.monotonic()
    completed_this_job = 0
    for lr, temp, iterations, seed in grid:
        path = checkpoint_path(root, lr, temp, iterations, seed)
        if path.exists() and json.loads(path.read_text()).get("status") == "complete":
            continue
        if time.monotonic() - started >= args.chunk_seconds and completed_this_job:
            write_summary(root)
            print("Checkpointed all completed fits; yielding this Slurm allocation for requeue.", flush=True)
            return 75
        fit_one(sessions, root, lr, temp, iterations, seed, dimensions)
        completed_this_job += 1
        write_summary(root)
    write_summary(root)
    print(f"Shard {args.shard + 1}/{args.shards} complete; results at {root / 'scores.csv'}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

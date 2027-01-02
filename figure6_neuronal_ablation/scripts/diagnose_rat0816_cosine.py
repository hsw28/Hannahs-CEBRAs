"""Replay selected 3D forward cosine fits and retain diagnostic outputs."""
import argparse
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import cebra
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier

import grid_forward_transfer_rat0816 as grid
from window_rat3 import WindowEncoder, make_windows, embed, distance_vector

RUNS = ((20001, 1), (20201, 1), (20401, 1), (20201, 2))


def digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, choices=range(len(RUNS)), required=True)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get(
        "DATA", Path.home() / "Programming/data_eyeblink")))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seed, repeat = RUNS[args.index]
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"seed-{seed}_repeat-{repeat}"
    report = args.out / (stem + ".json")
    if report.exists():
        print("Already complete:", report, flush=True)
        return

    sessions = grid.load_data(args.data)
    def windows(session, split):
        recorded, blocks, train_ids, test_ids = sessions[session]
        ids = train_ids if split == "train" else test_ids
        w, c, t = make_windows(recorded, blocks, ids, np.arange(10), 10, "forward", 9)
        return w, c, (t % 10 // 2 + 1).astype("float32")

    train_w, train_c, train_y = windows("An", "train")
    held_w, held_c, held_y = windows("An", "test")
    cross_w, cross_c, cross_y = windows("B1", "test")
    input_hash = digest(train_w, train_y, held_w, held_y, cross_w, cross_y)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    kwargs = dict(model_architecture="offset10-model", batch_size=512,
                  learning_rate=0.0055, output_dimension=3, max_iterations=100000,
                  distance="cosine", conditional="time_delta", device="cuda",
                  num_hidden_units=32, time_offsets=1, verbose=False,
                  temperature_mode="auto", min_temperature=1.67)
    model = WindowEncoder(**kwargs)
    model.blocks = None
    model.windows = train_w
    start = time.monotonic()
    model.fit(train_w[np.arange(len(train_w)), train_c], train_y)
    train_z = embed(model, train_w, train_c, 5)
    held_z = embed(model, held_w, held_c, 5)
    cross_z = embed(model, cross_w, cross_c, 5)
    decoder = KNeighborsClassifier(n_neighbors=32, metric="cosine").fit(train_z, train_y)
    loss = np.asarray(model.state_dict_["loss"], dtype=float)
    finite = loss[np.isfinite(loss)]
    if not finite.size:
        raise ValueError("No finite training losses")
    result = dict(seed=seed, repeat=repeat, parameters=kwargs,
                  input_sha256=input_hash, cebra=cebra.__version__,
                  torch=str(torch.__version__), python=platform.python_version(),
                  gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-start,
                  train_balanced_accuracy=float(balanced_accuracy_score(train_y, decoder.predict(train_z))),
                  held_an_balanced_accuracy=float(balanced_accuracy_score(held_y, decoder.predict(held_z))),
                  transfer_balanced_accuracy=float(balanced_accuracy_score(cross_y, decoder.predict(cross_z))),
                  geometry_rho=float(spearmanr(distance_vector(held_z, held_y),
                                                distance_vector(cross_z, cross_y)).statistic),
                  loss_first_1000=float(finite[:1000].mean()),
                  loss_last_1000=float(finite[-1000:].mean()),
                  loss_min=float(finite.min()), loss_entries=int(loss.size))
    np.savez_compressed(args.out / (stem + ".npz"), loss=loss, train_z=train_z,
                        train_y=train_y, held_z=held_z, held_y=held_y,
                        cross_z=cross_z, cross_y=cross_y)
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(report)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

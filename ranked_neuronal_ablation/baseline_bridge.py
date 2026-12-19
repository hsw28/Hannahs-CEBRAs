"""Baseline-only protocol comparison, independent of neuronal ablation rankings."""
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from common import atomic_csv, config, labels, load_session, options, read_mat, variables
from model import SeededNativeCEBRA, TrialCEBRA, embed, parameters

# Prespecified protocol contrasts. The historical arm is a reproduction
# diagnostic, not a candidate for selecting ablation hyperparameters.
VARIANTS = (
    ("local_50_2", .50, 2, "local"),
    ("local_50_3", .50, 3, "local"),
    ("local_75_2", .75, 2, "local"),
    ("local_75_3", .75, 3, "local"),
    ("concat_50_2", .50, 2, "concat"),
    ("fig2_legacy", .75, 3, "legacy"),
)


def train_encoder(x, y, kw, seed, trial_local):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if kw["device"].startswith("cuda"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    started = time.perf_counter()
    cls = TrialCEBRA if trial_local else SeededNativeCEBRA
    model = cls(**kw).fit(x, y)
    if kw["device"].startswith("cuda"):
        torch.cuda.synchronize()
    return model, time.perf_counter()-started


def legacy_session(args, rat, session):
    """Reproduce the Fig. 2 positive-frame filtering, including its partial-trial rule."""
    folder = variables(args.data, rat)
    x = read_mat(folder, "traceAnB1_" + session).T
    raw = read_mat(folder, "eyeblink" + session)[0].ravel()
    selected = np.flatnonzero(raw > 0)
    if len(selected) % 10 == 9:
        selected = selected[9:]
    y = np.minimum(np.ceil(raw[selected]/2), 5).astype(np.float32)
    return np.ascontiguousarray(x[selected], dtype=np.float32), y


def decoding_metrics(dec, z, y):
    predictions = dec.predict(z)
    return dict(balanced=balanced_accuracy_score(y, predictions),
                ordinary=accuracy_score(y, predictions))


def boundary_scores(args, rat, sessions, model, dec, mode):
    """Freeze the fitted encoder and decoder. Change only B1 input context."""
    _, _, frames, _, vb = sessions["B1"]
    folder = variables(args.data, rat)
    trace = read_mat(folder, "traceAnB1_B1").T.astype(np.float32)
    raw = read_mat(folder, "eyeblinkB1")[0].ravel()
    starts = frames[np.sort(vb) if mode == "legacy" else vb, 0]
    context = starts[:, None] + np.arange(-5, 14)
    valid = (context.min(1) >= 0) & (context.max(1)+30 < len(raw))
    valid[valid] = (raw[context[valid]+30] == 0).all(1)
    result = {"matched_trials": int(valid.sum())}
    for shift, label in [(0, "task"), (30, "sham")]:
        blocks = trace[context[valid]+shift]
        trials = blocks[:, 5:15]
        native = (embed(model, trials) if mode == "local" else
                  model.transform(trials.reshape(-1, trace.shape[1])))
        continuous = model.transform(blocks.reshape(-1, trace.shape[1])).reshape(
            len(blocks), 19, -1)[:, 5:15].reshape(len(native), -1)
        for kind, z in [("native", native), ("continuous", continuous)]:
            result[f"{label}_{kind}"] = accuracy_score(labels(len(z)), dec.predict(z))
    return result


def run(args, rat, seed_index, variant, sessions):
    name, fraction, dimensions, mode = variant
    path = args.out / f"{rat}_seed{seed_index}_{name}.csv"
    if path.exists():
        print(f"Already complete: {path.name}", flush=True)
        return
    kw = parameters(rat, args)
    kw["output_dimension"] = dimensions
    seed = 20001 + 100*seed_index
    xa, _, _, ta, va = sessions["An"]
    xb, _, _, _, vb = sessions["B1"]
    # The same B(1) held-out trial IDs are used for all the controlled arms.
    # The 75% A(n) training set is a superset of the existing 50% set.
    order = np.r_[ta, va]
    common_test = order[int(.75*len(order)):]
    tr = order[:int(fraction*len(order))]
    te = order[int(fraction*len(order)):]

    if mode == "legacy":
        x, y = legacy_session(args, rat, "An")
        b, yb = legacy_session(args, rat, "B1")
        cut = int(.75*len(x))
        # The original Fig. 2 script omitted temperature_mode when the
        # parameter set was labelled auto; the native default is constant.
        if kw["temperature_mode"] == "auto":
            kw.pop("temperature_mode")
        model, elapsed = train_encoder(x[:cut], y[:cut], kw, seed, False)
        z_train, z_test, z_b = [model.transform(v) for v in (x[:cut], x[cut:], b)]
        dec = KNeighborsClassifier(n_neighbors=32, metric="cosine").fit(z_train, y[:cut])
        scores_a = decoding_metrics(dec, z_test, y[cut:])
        scores_b = decoding_metrics(dec, z_b, yb)
        row = dict(an_train_frames=cut, an_test_frames=len(x)-cut,
                   within_an=scores_a["balanced"], within_an_ordinary=scores_a["ordinary"],
                   transfer_full_b1=scores_b["balanced"],
                   transfer_full_b1_ordinary=scores_b["ordinary"])
    else:
        local = mode == "local"
        model, elapsed = train_encoder(xa[tr].reshape(-1, xa.shape[-1]),
                                       labels(len(tr)*10), kw, seed, local)
        if local:
            z = lambda trials: embed(model, trials)
        else:
            z = lambda trials: model.transform(trials.reshape(-1, trials.shape[-1]))
        z_train = z(xa[tr])
        dec = KNeighborsClassifier(n_neighbors=32, metric="cosine").fit(z_train, labels(len(z_train)))
        row = dict(an_train_frames=len(tr)*10, an_test_frames=len(te)*10)
        for metric, trial_data in (("within_an", xa[te]), ("within_common", xa[common_test]),
                                   ("transfer_heldout_b1", xb[vb]), ("transfer_full_b1", xb)):
            embedded = z(trial_data)
            scores = decoding_metrics(dec, embedded, labels(len(embedded)))
            row[metric] = scores["balanced"]
            row[metric+"_ordinary"] = scores["ordinary"]

    row.update(boundary_scores(args, rat, sessions, model, dec, mode))
    row.update(rat=rat, seed_index=seed_index, variant=name, train_fraction=fraction,
               dimensions=dimensions, indexing=mode, seed=seed,
               parameters=json.dumps(kw, sort_keys=True), fit_seconds=elapsed)
    atomic_csv(pd.DataFrame([row]), path)
    print(rat, name, seed_index, row, flush=True)


def summarize(args, cfg):
    expected = [args.out / f"{rat}_seed{i}_{name}.csv"
                for rat in cfg["rats"] for i in range(cfg["model_seeds"])
                for name, *_ in VARIANTS]
    missing = [p.name for p in expected if not p.is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} baseline fits: {', '.join(missing[:8])}")
    raw = pd.concat([pd.read_csv(p) for p in expected], ignore_index=True)
    atomic_csv(raw, args.out/"baseline_bridge_runs.csv")
    columns = ["within_an", "within_common", "transfer_heldout_b1", "transfer_full_b1",
               "transfer_full_b1_ordinary", "task_native", "task_continuous",
               "sham_native", "sham_continuous"]
    animal = raw.groupby(["rat", "variant"], as_index=False)[columns].mean()
    atomic_csv(animal, args.out/"baseline_bridge_animals.csv")
    group = animal.groupby("variant")[columns].agg(["mean", "sem"])
    group.columns = ["_".join(x) for x in group.columns]
    atomic_csv(group.reset_index(), args.out/"baseline_bridge_group.csv")


if __name__ == "__main__":
    p = options(__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--index", type=int)
    mode.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    cfg = config(args)
    if args.summarize:
        summarize(args, cfg)
    else:
        rat, seed_index = [(rat, seed) for rat in cfg["rats"]
                           for seed in range(cfg["model_seeds"])][args.index]
        sessions = {session: load_session(args.data, rat, session) for session in ("An", "B1")}
        for variant in VARIANTS:
            run(args, rat, seed_index, variant, sessions)

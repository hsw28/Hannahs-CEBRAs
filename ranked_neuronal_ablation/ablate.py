"""Plan and run independent ablation conditions with per-session checkpoints."""
import hashlib
import json

import numpy as np
import pandas as pd

from common import STRATEGIES, atomic_csv, config, digest, exclusive_run, load_session, options, trial_starts
from model import phase_labels, decoder, embed, fit, geometry, parameters, rho, score


def conditions(cfg, with_activity):
    for rat in cfg["rats"]:
        for seed in range(cfg["model_seeds"]):
            yield rat, seed, 0, "baseline", 0
            for fraction in cfg["fractions"][1:]:
                for strategy in STRATEGIES:
                    for rep in range(cfg["random_subsets"] if strategy == "random" else 1):
                        yield rat, seed, fraction, strategy, rep
                if with_activity:
                    yield rat, seed, fraction, "highest_activity", 0
                    for rep in range(cfg["activity_matched_subsets"]):
                        yield rat, seed, fraction, "activity_matched", rep


def checkpoint(root, session, train, test, cross, kw, seed, key):
    path = root / f"{session}.npz"
    if path.exists():
        with np.load(path) as saved:
            if str(saved["key"]) != key:
                raise ValueError(f"Model checkpoint mismatch in {path}")
            return dict(saved)
    model, timings = fit(train, kw, seed)
    row = dict(key=key, train=embed(model, train), test=embed(model, test), **timings)
    if cross is not None:
        row["cross"] = embed(model, cross)
    # Persist weights separately; the atomic NPZ is the completion marker.
    weights = root / f"{session}.pt"
    tmp = weights.with_suffix(".tmp")
    model.save(str(tmp))
    tmp.replace(weights)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **row)
    temporary.replace(path)
    return row


def run(args, cfg, index, condition):
    rat, seed_index, fraction, strategy, rep = condition
    xa, ca, fa, ta, va = load_session(args.data, rat, "An", args.fig2)
    xb, cb, fb, tb, vb = load_session(args.data, rat, "B1", args.fig2)
    n = len(ca)
    if n != len(cb):
        raise ValueError(f"{rat}: registration count mismatch")
    print(f"{rat}: {n} eligible neurons, {strategy} {fraction:.0%}, seed {seed_index}", flush=True)
    remove = int(np.floor(fraction*n + 0.5))
    if n-remove < cfg["min_cells"]:
        raise ValueError(f"{rat}: {fraction:.0%} leaves {n-remove}; lower the shared maximum fraction")
    rank_path = args.out / rat / "ranking" / "ranking0.csv"
    ranking = pd.read_csv(rank_path).sort_values("registered_row")
    kw = parameters(rat, args)
    rank_key = digest(cfg, kw, ca.tolist(), trial_starts(fa, ta),
                      hashlib.sha256(xa[ta].tobytes()).hexdigest())
    if (not np.array_equal(ranking.an_cell, ca) or
            ranking.key.unique().tolist() != [rank_key]):
        raise ValueError("Ranking provenance mismatch")
    order = ranking.sort_values("rank").registered_row.to_numpy()-1
    seed = 20000 + 100*seed_index
    if strategy == "least":
        order = order[::-1]
    if strategy == "random":
        order = np.random.default_rng([int(rat[-4:]), 2810, rep]).permutation(n)
    if strategy in {"highest_activity", "activity_matched"}:
        features = pd.read_csv(args.out / rat / "cell_features.csv").sort_values("registered_row")
        activity = features[cfg["activity_metric"]].to_numpy()
        if not np.array_equal(features.an_cell, ca) or not np.isfinite(activity).all():
            raise ValueError("Activity controls require valid aligned measurements for all cells")
        sorted_activity = np.argsort(-activity, kind="stable")
        if strategy == "highest_activity":
            order = sorted_activity
        else:
            # Shuffle identities within equal-count activity bins. The removal
            # sequence preserves each prefix's activity-bin counts exactly.
            rng = np.random.default_rng([int(rat[-4:]), 3610, rep])
            for group in np.array_split(sorted_activity, 5):
                mask = np.flatnonzero(np.isin(order, group))
                order[mask] = rng.permutation(order[mask])
    keep = np.sort(order[remove:])
    root = args.out / "conditions" / f"{index:04d}"
    root.mkdir(parents=True, exist_ok=True)
    metadata = dict(index=index, rat=rat, seed_index=seed_index, fraction=fraction,
                    strategy=strategy, repetition=rep, eligible=n, retained=len(keep),
                    actual_fraction=remove/n, registered_rows=json.dumps((keep+1).tolist()),
                    an_cells=json.dumps(ca[keep].tolist()), b1_cells=json.dumps(cb[keep].tolist()),
                    an_train=json.dumps(trial_starts(fa, ta)), an_test=json.dumps(trial_starts(fa, va)),
                    b1_train=json.dumps(trial_starts(fb, tb)), b1_test=json.dumps(trial_starts(fb, vb)),
                    an_seed=seed+1, b1_seed=seed+2, parameters=json.dumps(kw, sort_keys=True),
                    ranking_path=str(rank_path), an_model=str(root/"An.pt"), b1_model=str(root/"B1.pt"))
    if args.fig2:
        # Original hold_out(...,75) cuts by frame, including partial trials.
        xa = xa.reshape(-1, n)
        xb = xb.reshape(-1, n)
        ac, bc = int(.75*len(xa)), int(.75*len(xb))
        for session, frames, cut in [("an", fa, ac), ("b1", fb, bc)]:
            ids = frames.ravel() + 1
            metadata[session+"_train"] = json.dumps(ids[:cut].tolist())
            metadata[session+"_test"] = json.dumps(ids[cut:].tolist())
        metadata.update(protocol="fig2", split_unit="frame_1based", transfer_frames=len(xb))
    key = digest(metadata, rank_key, hashlib.sha256(xa.tobytes()+xb.tobytes()).hexdigest())
    result_path = root / "result.csv"
    if result_path.exists():
        if pd.read_csv(result_path).key.unique().tolist() != [key]:
            raise ValueError(f"Condition checkpoint mismatch in {result_path}")
        return
    if args.fig2:
        a = checkpoint(root, "An", xa[:ac, keep], xa[ac:, keep], xb[:, keep], kw, seed+1, key)
        b = checkpoint(root, "B1", xb[:bc, keep], xb[bc:, keep], None, kw, seed+2, key)
        dec = decoder(a["train"])
        within = dec.score(a["test"], phase_labels(len(a["test"]), ac))
        transfer = dec.score(a["cross"], phase_labels(len(xb)))
    else:
        ac = bc = 0
        a = checkpoint(root, "An", xa[ta][:, :, keep], xa[va][:, :, keep],
                       xb[vb][:, :, keep], kw, seed+1, key)
        b = checkpoint(root, "B1", xb[tb][:, :, keep], xb[vb][:, :, keep], None, kw, seed+2, key)
        dec = decoder(a["train"])
        within, transfer = score(dec, a["test"]), score(dec, a["cross"])
    da, ma, sa = geometry(a["train"], a["test"], ac)
    db, mb, sb = geometry(b["train"], b["test"], bc)
    row = dict(metadata, key=key, within_an=within, transfer_b1=transfer,
               geometry=rho(da, db), an_distances=json.dumps(da.tolist()),
               b1_distances=json.dumps(db.tolist()), an_mean_centroid_distance=ma,
               b1_mean_centroid_distance=mb, an_dispersion=sa, b1_dispersion=sb,
               an_standardized_mean=da.mean(), b1_standardized_mean=db.mean())
    for name, result in [("an", a), ("b1", b)]:
        for field in ["fit_seconds", "fit_peak_bytes"]:
            row[f"{name}_{field}"] = np.asarray(result[field]).item()
    atomic_csv(pd.DataFrame([row]), result_path)


if __name__ == "__main__":
    p = options(__doc__)
    p.add_argument("--activity", action="store_true")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--count", action="store_true")
    mode.add_argument("--index", type=int)
    mode.add_argument("--all", action="store_true")
    args = p.parse_args()
    cfg = config(args)
    work = list(conditions(cfg, args.activity))
    if args.count:
        print(len(work))
    elif args.all:
        for index, condition in enumerate(work):
            with exclusive_run(args.out / "conditions" / f"{index:04d}" / ".lock"):
                run(args, cfg, index, condition)
    else:
        with exclusive_run(args.out / "conditions" / f"{args.index:04d}" / ".lock"):
            run(args, cfg, args.index, work[args.index])

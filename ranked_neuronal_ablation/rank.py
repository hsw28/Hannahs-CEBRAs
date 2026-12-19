"""Rank cells from A(n) outer training trials alone."""
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from common import atomic_csv, config, digest, exclusive_run, load_session, options, trial_starts
from model import TrialCEBRA, decoder, embed, fit, parameters, rho, score


def run(args, rat, cfg):
    x, cells, frames, outer, _ = load_session(args.data, rat, "An", args.fig2)
    print(f"{rat}: {len(cells)} eligible neurons", flush=True)
    kw = parameters(rat, args)
    key = digest(cfg, kw, cells.tolist(), trial_starts(frames, outer),
                 hashlib.sha256(x[outer].tobytes()).hexdigest())
    root = args.out / rat / "ranking"

    rankings = []
    for repeat in range(cfg["ranking_repeats"]):
        folds = KFold(cfg["folds"], shuffle=True, random_state=6140+repeat)
        results = []
        for fold, (train, val) in enumerate(folds.split(outer)):
            path = root / f"repeat{repeat}_fold{fold}.csv"
            if path.exists():
                saved = pd.read_csv(path)
                if saved["key"].unique().tolist() != [key]:
                    raise ValueError(f"Ranking checkpoint mismatch in {path}")
                results.append(saved)
                continue
            seed = 13700 + 100*repeat + fold
            train, val = outer[train], outer[val]
            weights = path.with_suffix(".pt")
            stamp = path.with_suffix(".fit.json")
            if stamp.exists():
                meta = json.loads(stamp.read_text())
                if meta.pop("key") != key:
                    raise ValueError(f"Ranking model provenance mismatch in {stamp}")
                timing = meta
                from model import CEBRA
                model = (CEBRA if args.fig2 else TrialCEBRA).load(str(weights))
            else:
                model, timing = fit(x[train], kw, seed)
                root.mkdir(parents=True, exist_ok=True)
                tmp = weights.with_suffix(".tmp")
                model.save(str(tmp))
                tmp.replace(weights)
                tmp = stamp.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(dict(timing, key=key)))
                tmp.replace(stamp)
            dec = decoder(embed(model, x[train]))
            val_x = x[val]
            baseline = score(dec, embed(model, val_x))
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            rows = []
            for column, cell in enumerate(cells):
                # Bound memory with one neuron per batch, pooling its perturbations.
                count = cfg["permutations"]
                shifted = np.broadcast_to(val_x, (count, *val_x.shape)).copy()
                for perm in range(count):
                    rng = np.random.default_rng([seed, int(cell), perm])
                    shifts = rng.integers(1, 10, size=len(val))
                    indices = (np.arange(10)[None, :] - shifts[:, None]) % 10
                    shifted[perm, :, :, column] = np.take_along_axis(val_x[:, :, column], indices, axis=1)
                transformed = embed(model, shifted).reshape(count, -1, kw["output_dimension"])
                for perm, z in enumerate(transformed):
                    accuracy = score(dec, z)
                    rows.append(dict(rat=rat, repeat=repeat, fold=fold, seed=seed,
                                     registered_row=column+1, an_cell=cell, permutation=perm,
                                     baseline=baseline, permuted=accuracy, importance=baseline-accuracy))
            seconds = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else 0
            result = pd.DataFrame(rows).assign(
                key=key, model_path=str(weights), model_parameters=json.dumps(kw, sort_keys=True),
                train_starts=str(trial_starts(frames, train)),
                validation_starts=str(trial_starts(frames, val)),
                permutation_seconds=seconds, permutation_peak_bytes=peak, **timing)
            atomic_csv(result, path)
            results.append(result)
            print(f"{rat}: completed ranking repeat {repeat}, fold {fold}, "
                  f"baseline {baseline:.3f}, permutation seconds {seconds:.1f}", flush=True)
        values = pd.concat(results).groupby(["registered_row", "an_cell"], as_index=False).importance.mean()
        values["percentile"] = 100 * (values.importance.rank() - 1) / (len(values)-1)
        values = values.sort_values(["importance", "registered_row"], ascending=[False, True])
        values["rank"] = np.arange(1, len(values)+1)
        atomic_csv(values.assign(key=key), root / f"ranking{repeat}.csv")
        rankings.append(values.sort_values("registered_row"))
    first = rankings[0]
    top = int(np.ceil(len(cells)/4))
    primary_top = set(first.nsmallest(top, "rank").registered_row)
    summary = [dict(rat=rat, repeat=i, negative_count=(r.importance < 0).sum(),
                    negative_fraction=(r.importance < 0).mean(),
                    spearman_vs_primary=rho(first.importance, r.importance),
                    top_quartile_overlap=len(primary_top & set(r.nsmallest(top, "rank").registered_row)) / top)
               for i, r in enumerate(rankings)]
    atomic_csv(pd.DataFrame(summary), root / "reliability.csv")


if __name__ == "__main__":
    p = options(__doc__)
    p.add_argument("--index", type=int)
    args = p.parse_args()
    cfg = config(args)
    for rat in cfg["rats"] if args.index is None else [cfg["rats"][args.index]]:
        with exclusive_run(args.out / rat / "ranking" / ".lock"):
            run(args, rat, cfg)

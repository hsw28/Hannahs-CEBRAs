"""Extrapolate GPU-active fit and permutation time from a production pilot."""
import argparse
import json
from pathlib import Path

import pandas as pd

from ablate import conditions
from common import PARAMETERS, atomic_csv, load_session


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--activity", action="store_true")
    args = p.parse_args()
    config = json.loads(Path(__file__).with_name("full.json").read_text())
    pilot = pd.read_csv(args.out/"runtime.csv").set_index("rat").loc["rat0314"]
    manifest = pd.read_csv(args.out/"manifest.csv")
    if any(json.loads(params)["device"] != "cuda" or json.loads(params)["max_iterations"] != 18000
           for params in manifest.parameters):
        raise ValueError("Forecast requires the full-iteration GPU pilot")
    _, cells, _, outer, _ = load_session(args.data, "rat0314", "An")
    fit_rate = pilot.median_ablation_fit_seconds/18000
    rank_rate = pilot.ranking_fit_seconds/(pilot.ranking_models*18000)
    perm_rate = pilot.permutation_seconds/(2*len(cells)*len(outer)*10*10)
    work = list(conditions(config, args.activity))
    rows = []
    for rat in config["rats"]:
        _, cells, _, outer, _ = load_session(args.data, rat, "An")
        nfits = 2*sum(condition[0] == rat for condition in work)
        nrank = config["folds"]*config["ranking_repeats"]
        steps = PARAMETERS[rat][2]
        fit_hours = (fit_rate*nfits + rank_rate*nrank)*steps/3600
        perm_hours = perm_rate*(len(cells)*len(outer)*10*config["permutations"]*
                                config["ranking_repeats"])/3600
        rows.append(dict(rat=rat, ablation_fits=nfits, ranking_fits=nrank, fit_hours=fit_hours,
                         permutation_hours=perm_hours, total_gpu_hours=fit_hours+perm_hours))
    atomic_csv(pd.DataFrame(rows), args.out/"projected_full_gpu_hours.csv")

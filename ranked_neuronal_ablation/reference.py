"""Write historical rat0314 comparators from local manuscript outputs."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from common import atomic_csv, labels, options, variables


def historical_rat0314(data, out):
    folder = variables(data, "rat0314")
    rows = []
    for path in sorted(folder.glob("cond5_lr0.0075_mt1.67_mi18000_deuclidean_modeconstant_*_DIM_GRID.csv")):
        frame = pd.read_csv(path)
        frame = frame[frame.output_dimension_accuracy == 2]
        for i, row in frame.iterrows():
            rows.append(dict(source=str(path), run=i,
                             within_an=row.B1An_held_out_recall, transfer_b1=row.B1_recall))
    checkpoint = folder/"consistency_heldout_CSUS5"/"checkpoints"
    for path in sorted(checkpoint.glob("dim2_run*_real_session1.npz")):
        vectors = []
        for source in [path, path.with_name(path.name.replace("session1", "session2"))]:
            with np.load(source) as file:
                z = file["embedding"]
            y = labels(len(z))
            center = np.stack([z[y == bin_id].mean(axis=0) for bin_id in range(1, 6)])
            sd = center.std(axis=0)
            vectors.append(pdist((center-center.mean(axis=0))/np.where(sd == 0, 1, sd)))
        rows.append(dict(source=str(path), geometry=spearmanr(*vectors)[0]))
    if not rows:
        raise FileNotFoundError("Rat0314 historical Fig. 2 or Fig. 3 exports unavailable")
    atomic_csv(pd.DataFrame(rows), out/"historical_rat0314.csv")


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    historical_rat0314(args.data, args.out)

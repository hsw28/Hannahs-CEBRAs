"""Summarize Fig. 4 contrasts using delete-one-rat jackknife intervals."""
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr, t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = Path("/Users/Hannah/Programming/data_eyeblink/figure4_heldout_models")
RATS = ("0222", "0307", "0313", "0314", "0816")


def interval(estimate, leave):
    leave = np.asarray(leave)
    n = len(leave)
    se = np.sqrt((n - 1) / n * np.sum((leave - leave.mean()) ** 2))
    margin = t.ppf(.975, n - 1) * se
    return estimate, se, estimate - margin, estimate + margin


def main():
    rows = []
    def add(kind, comparison, dimension, unit, estimate, se, low, high):
        rows.append(dict(kind=kind, comparison=comparison, dimensions=dimension,
                         unit=unit, difference=estimate, jackknife_se=se,
                         ci_low=low, ci_high=high, df=4))

    with (OUT / "figure4_consistency_jackknife.csv").open() as f:
        for row in csv.DictReader(f):
            delta = float(row["AcrossMinusWithinPP"])
            se = (float(row["CIHigh"]) - float(row["CILow"])) / (2 * t.ppf(.975, 4))
            add("consistency", "CSUS" + row["CSUS"], row["Latents"], "percentage points",
                delta, se, float(row["CILow"]), float(row["CIHigh"]))

    # The revised comparison fits normalization, anchors and decoders on
    # original training trials, and scores on original held-out trials.
    folder = OUT / "figure4f_heldout_pca_lda_cebra"
    pairs = []
    for scope in ("cross_animal", "within_animal"):
        with (folder / f"{scope}_pair_scores.csv").open() as f:
            pairs.extend(csv.DictReader(f))
    for method, comparison in product(("CEBRA", "PCA", "LDA"), ("A_to_A", "A_to_B", "B_to_B")):
        values = [(r["train_rat"], r["test_rat"], float(r["accuracy"]))
                  for r in pairs if r["comparison"] == comparison and r["method"] == method
                  and r["condition"] == "actual"]
        assert len(values) == 25 and len({(a, b) for a, b, _ in values}) == 25
        def difference(omit=None):
            across = [v for a, b, v in values if a != b and omit not in (a, b)]
            within = [v for a, b, v in values if a == b and omit != a]
            return 100 * (np.mean(across) - np.mean(within))
        add("decoding accuracy " + method, comparison, 2, "percentage points",
            *interval(difference(), [difference(r) for r in RATS]))

    # Fig. 4d reports across-rat geometry only. Compute the matched A/B
    # within-rat contrast using its identical CSUS5, 2D centroid procedure.
    distances = {}
    for rat, session, run in product(RATS, ("An", "B1"), range(20)):
        path = DATA / f"rat{rat}/CSUS5/heldout_embeddings/{session}_dim2_run{run:03d}.npz"
        with np.load(path, allow_pickle=False) as data:
            z = np.asarray(data["embedding_test"], dtype=float)
            y = data["labels_test"].ravel()
        c = np.stack([z[y == k].mean(0) for k in range(1, 6)])
        scale = c.std(0)
        scale[scale == 0] = 1
        distances[rat, session, run] = pdist((c - c.mean(0)) / scale)
    def corr(a, s, b, u, run):
        return spearmanr(distances[a, s, run], distances[b, u, run]).statistic
    within = {r: np.mean([corr(r, "An", r, "B1", k) for k in range(20)]) for r in RATS}
    across = {(a, b): np.mean([(corr(a, "An", b, "B1", k) + corr(b, "An", a, "B1", k)) / 2
                              for k in range(20)]) for a, b in combinations(RATS, 2)}
    def geometry_difference(omit=None):
        return (np.mean([v for (a, b), v in across.items() if omit not in (a, b)])
                - np.mean([v for r, v in within.items() if r != omit]))
    print("Geometry A/B across, within:", np.mean(list(across.values())), np.mean(list(within.values())))
    add("geometry (derived matched A/B)", "A_to_B", 2, "Spearman r",
        *interval(geometry_difference(), [geometry_difference(r) for r in RATS]))

    with (OUT / "figure4_contrasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

"""Score Figure 4f on trials excluded from CEBRA fitting and decoder calibration."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import KFold

from cross_rat_latent_decoder import (
    _make_decoder,
    apply_procrustes_transform,
    apply_zscore_transform,
    compute_task_bin_centroids,
    fit_procrustes_transform,
    fit_zscore_transform,
)


RATS = ("0222", "0307", "0313", "0314", "0816")
SESSIONS = ("An", "B1")
EXPORT_SESSION_ORDER = ("A1", "An", "B1", "B2")
COMPARISONS = (("An", "An", "A_to_A"), ("An", "B1", "A_to_B"), ("B1", "B1", "B_to_B"))
CLASSES = np.arange(1, 6)
SAMPLES_PER_TRIAL = 2 * len(CLASSES)
DEFAULT_INPUT = Path("/Users/Hannah/Programming/data_eyeblink/figure4_heldout_models")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs" / "figure4f_heldout"


@dataclass
class Session:
    embeddings: list[np.ndarray]
    labels: np.ndarray
    trial_ids: np.ndarray
    roles: list[tuple[np.ndarray, np.ndarray, np.ndarray]]


def sample_trial_ids(ids, n_samples, n_trials, path, split):
    """Normalize either saved ID format to one ID per embedding row."""
    if n_trials < 1 or n_samples != n_trials * SAMPLES_PER_TRIAL:
        raise ValueError(f"Invalid {split} sample/trial counts in {path}: "
                         f"{n_samples} samples, {n_trials} trials")
    ids = np.asarray(ids).ravel()
    if not np.isfinite(ids).all():
        raise ValueError(f"Nonfinite {split} trial IDs in {path}")
    if len(ids) == n_trials:
        ids = np.repeat(ids, SAMPLES_PER_TRIAL)
    if len(ids) != n_samples:
        raise ValueError(f"Unexpected number of {split} trial IDs in {path}: {len(ids)}")
    blocks = ids.reshape(n_trials, SAMPLES_PER_TRIAL)
    if not np.all(blocks == blocks[:, :1]) or len(np.unique(blocks[:, 0])) != n_trials:
        raise ValueError(f"Expected contiguous, unique {split} trial blocks in {path}")
    return ids


def restore_legacy_ids(train, test, meta, session, path):
    """Reconstruct IDs only when both partitions match the legacy exporter."""
    train, test = np.asarray(train).ravel(), np.asarray(test).ravel()
    info = meta["sessions"][session]
    n_train, n_test = info["train_trials"], info["heldout_trials"]
    if len(train) != n_train or len(test) != n_test or not np.intersect1d(train, test).size:
        return train, test

    # The legacy exporter indexed a vector of repeated IDs with trial indices,
    # storing floor(original_trial_index/10) in place of the actual ID.
    n = info["available_trials"]
    seed = meta.get("split_seed", 42) + EXPORT_SESSION_ORDER.index(session)
    order = np.random.RandomState(seed).permutation(n)
    if (n != n_train+n_test or n_train != int(n*meta["train_fraction"])
            or not np.array_equal(np.r_[train, test], order // SAMPLES_PER_TRIAL)):
        raise ValueError(f"Overlapping trial IDs do not match the known legacy split in {path}")
    return order[:n_train], order[n_train:]


def load_session(root, rat, session, n_folds, rng, dimension=3):
    folder = root / f"rat{rat}" / "CSUS5"
    meta = json.loads((folder / "metadata.json").read_text())
    if str(meta["rat"]) != rat or meta["divisions"] != 5 or dimension not in meta["dimensions"]:
        raise ValueError(f"Unexpected CSUS5/{dimension}D metadata in {folder}")
    info = meta["sessions"][session]
    runs = []
    for run in range(meta["iterations"]):
        path = folder / "heldout_embeddings" / f"{session}_dim{dimension}_run{run:03d}.npz"
        with np.load(path, allow_pickle=False) as data:
            z = np.asarray(data["embedding_test"], dtype=float)
            y = np.asarray(data["labels_test"]).ravel()
            train_ids_saved, test_ids_saved = restore_legacy_ids(
                data["trial_ids_train"], data["trial_ids_test"], meta, session, path)
            train = sample_trial_ids(train_ids_saved, len(data["labels_train"]),
                                     info["train_trials"], path, "training")
            test = sample_trial_ids(test_ids_saved, len(y), info["heldout_trials"], path, "held-out")
            if int(data["run"]) != run or int(data["dimension"]) != dimension:
                raise ValueError(f"Unexpected run or dimension in {path}")
        if z.shape != (len(test), dimension) or len(y) != len(test) or not np.isfinite(z).all():
            raise ValueError(f"Expected a finite {len(y)} x {dimension} held-out embedding in {path}, "
                             f"got shape {z.shape}")
        if np.intersect1d(train, test).size:
            raise ValueError(f"CEBRA training and held-out trial IDs overlap in {path}")
        ids = np.unique(test)
        expected_labels = np.tile(np.repeat(CLASSES, 2), len(ids))
        if not np.array_equal(y, expected_labels):
            raise ValueError(f"Expected two ordered samples per CSUS5 bin in {path}")
        if not runs:
            labels, trial_ids, train_ids = y, test, train
        elif not (np.array_equal(y, labels) and np.array_equal(test, trial_ids)
                  and np.array_equal(train, train_ids)):
            raise ValueError(f"Trial assignments differ across runs in {path}")
        runs.append(z)
    if not runs or len(ids) < n_folds:
        raise ValueError(f"Not enough runs or held-out trials in {folder}/{session}")
    seed = int(rng.integers(0, 2**32 - 1))
    folds = [ids[ix] for _, ix in KFold(n_folds, shuffle=True, random_state=seed).split(ids)]
    roles = []
    for k, evaluation in enumerate(folds):
        calibration = folds[(k + 1) % n_folds]
        cal = np.isin(trial_ids, calibration)
        test = np.isin(trial_ids, evaluation)
        roles.append((cal, ~(cal | test), test))
    return Session(runs, labels, trial_ids, roles)


def prepare(session, run, fold):
    calibration, fit, test = session.roles[fold]
    z = session.embeddings[run]
    z = apply_zscore_transform(z, fit_zscore_transform(z[calibration]))
    centroids, classes = compute_task_bin_centroids(z[calibration], session.labels[calibration])
    if not np.array_equal(classes, CLASSES) or np.linalg.matrix_rank(centroids - centroids.mean(0)) < 2:
        raise ValueError("Calibration trials do not provide full-rank CSUS5 anchors")
    return z, centroids, fit, test


def score_sessions(sessions, n_folds, n_shuffles, decoder, logreg_c, rng):
    run_counts = {len(s.embeddings) for s in sessions.values()}
    if len(run_counts) != 1:
        raise ValueError("All sessions must contain the same number of fitted runs")
    n_runs = run_counts.pop()
    rows = []
    for run in range(n_runs):
        for fold in range(n_folds):
            prepared = {key: prepare(session, run, fold) for key, session in sessions.items()}
            fitted = {}
            for key, (z, _, fit, _) in prepared.items():
                session = sessions[key]
                y = session.labels[fit].astype(int)
                trials = session.trial_ids[fit]
                blocks = [trials == trial for trial in np.unique(trials)]
                models = []
                for shuffle in range(-1, n_shuffles):
                    shuffled_y = y.copy()
                    if shuffle >= 0:
                        # Permute whole CSUS5 bin identities separately within each source trial.
                        for block in blocks:
                            shuffled_y[block] = rng.permutation(CLASSES)[y[block] - 1]
                    model = _make_decoder(decoder, random_state=0, logreg_c=logreg_c)
                    models.append(model.fit(z[fit], shuffled_y))
                fitted[key] = models
            for source_env, target_env, comparison in COMPARISONS:
                for source_rat, target_rat in product(RATS, repeat=2):
                    source, target = (source_rat, source_env), (target_rat, target_env)
                    z, anchors, _, test = prepared[target]
                    if source == target:
                        # Same model and coordinate space. The shared fold assignment
                        # also keeps decoder-fitting trials disjoint from scoring trials.
                        test_z = z[test]
                    else:
                        transform = fit_procrustes_transform(anchors, prepared[source][1])
                        test_z = apply_procrustes_transform(z[test], transform)
                    y = sessions[target].labels[test]
                    for shuffle, model in enumerate(fitted[source], start=-1):
                        pred = model.predict(test_z)
                        rows.append((comparison, source_rat, target_rat, run, fold, shuffle,
                                     len(y) // SAMPLES_PER_TRIAL, accuracy_score(y, pred),
                                     balanced_accuracy_score(y, pred)))
    return pd.DataFrame(rows, columns=["comparison", "train_rat", "test_rat", "run",
                                      "fold", "shuffle", "test_trials", "accuracy",
                                      "balanced_accuracy"])


def pair_scores(folds):
    # Each target trial is scored once per run and shuffle. Trial weighting
    # compensates for unequal fold sizes. Every trial has all five classes.
    metrics = ["accuracy", "balanced_accuracy"]
    data = folds.assign(condition=np.where(folds.shuffle < 0, "actual", "source_label_shuffle"))
    weighted = data[metrics].multiply(data.test_trials, axis=0)
    data[metrics] = weighted
    sums = data.groupby(["comparison", "train_rat", "test_rat", "condition"], as_index=False)[
        metrics + ["test_trials"]
    ].sum()
    sums[metrics] = sums[metrics].divide(sums.test_trials, axis=0)
    return sums.drop(columns="test_trials")


def summarize(pairs):
    bars, contrasts = [], []
    n = len(RATS)
    critical = t.ppf(0.975, n - 1)

    def estimates(frame):
        within = frame.train_rat.eq(frame.test_rat)
        actual = frame.condition.eq("actual")
        return np.array([frame.loc[~within & actual, metric].mean(),
                         frame.loc[~within & ~actual, metric].mean(),
                         frame.loc[within & actual, metric].mean()])

    def jackknife_se(values):
        return np.sqrt((n - 1) / n * np.sum((values - values.mean(axis=0)) ** 2, axis=0))

    names = ("Across-rat actual", "Across-rat shuffle", "Within-rat actual")
    for comparison, group in pairs.groupby("comparison", sort=False):
        for metric in ("accuracy", "balanced_accuracy"):
            mean = estimates(group)
            leave = np.stack([estimates(group[~(group.train_rat.eq(r) | group.test_rat.eq(r))])
                              for r in RATS])
            se = jackknife_se(leave)
            for name, m, s in zip(names, mean, se):
                bars.append((comparison, metric, name, m, s, m-critical*s, m+critical*s))
            for a, b in ((0, 1), (0, 2), (2, 1)):
                diff = mean[a] - mean[b]
                s = jackknife_se(leave[:, a] - leave[:, b])
                p = 2*t.sf(abs(diff/s), n-1) if s > 0 else np.nan
                contrasts.append((comparison, metric, names[a], names[b], diff, diff-critical*s,
                                  diff+critical*s, p, n-1))
    return (
        pd.DataFrame(bars, columns=["comparison", "metric", "group", "mean", "jackknife_se",
                                     "ci_low", "ci_high"]),
        pd.DataFrame(contrasts, columns=["comparison", "metric", "first", "second", "difference",
                                          "ci_low", "ci_high", "p_unadjusted", "df"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--dimension", type=int, choices=(2, 3), default=3)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--shuffles", type=int, default=25, help="Source-label shuffles per run/fold")
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--decoder", choices=("logreg", "lda", "knn"), default="logreg")
    p.add_argument("--logreg-c", type=float, default=1.0)
    args = p.parse_args()
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT.with_name(f"figure4f_heldout_{args.dimension}d")
    if args.folds < 3 or args.shuffles < 1 or args.logreg_c <= 0:
        p.error("Use at least three folds, one shuffle, and positive --logreg-c.")
    rng = np.random.default_rng(args.seed)
    sessions = {(r, s): load_session(args.data_root, r, s, args.folds, rng, args.dimension)
                for r, s in product(RATS, SESSIONS)}
    folds = score_sessions(sessions, args.folds, args.shuffles, args.decoder, args.logreg_c, rng)
    pairs = pair_scores(folds)
    bars, contrasts = summarize(pairs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("fold_scores", folds), ("pair_scores", pairs),
                        ("bar_stats", bars), ("contrasts", contrasts)):
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    settings = dict(vars(args), rat_ids=RATS, scheme="CSUS5", dimension=args.dimension,
                    runs=len(next(iter(sessions.values())).embeddings))
    (args.output_dir / "settings.json").write_text(json.dumps(settings, default=str, indent=2))
    print(bars[bars.metric == "balanced_accuracy"].to_string(index=False))
    print("\nDifferences in balanced accuracy (approximate two-sided tests, rat jackknife):")
    print(contrasts[contrasts.metric == "balanced_accuracy"].to_string(index=False,
          formatters={"p_unadjusted": lambda p: f"{p:.15g}"}))


if __name__ == "__main__":
    main()

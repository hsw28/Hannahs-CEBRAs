"""Compare PCA, regularized Fisher LDA and saved CEBRA on matched trials."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

from figure4f_heldout_decoding import (
    CLASSES, COMPARISONS, DEFAULT_INPUT, DEFAULT_OUTPUT, RATS, SAMPLES_PER_TRIAL,
    SESSIONS, restore_legacy_ids, sample_trial_ids,
)
from cross_rat_latent_decoder import (
    _make_decoder, apply_procrustes_transform, apply_zscore_transform,
    compute_task_bin_centroids, fit_procrustes_transform, fit_zscore_transform, plt,
)
from scripts.cond_consistency_across_rats_heldout import load_session as load_neural_session

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import t
from sklearn.decomposition import PCA


METHODS = ("PCA", "LDA", "CEBRA")
DIMENSION = 3
LDA_SHRINKAGE = 0.1
OUTPUT = DEFAULT_OUTPUT.with_name("figure4f_heldout_pca_lda_cebra_3d")
COMPARISON_LABELS = {"A_to_A": "A(n) → A(n)", "A_to_B": "A(n) → B(1)", "B_to_B": "B(1) → B(1)"}


@dataclass
class Recording:
    trial_ids: tuple[np.ndarray, np.ndarray]
    labels: tuple[np.ndarray, np.ndarray]
    cebra: list[tuple[np.ndarray, np.ndarray]]
    baselines: dict[str, tuple[np.ndarray, np.ndarray]]
    legacy_ids: bool


def fit_baselines(x_train, x_test, y_train):
    pca = PCA(n_components=DIMENSION, svd_solver="full").fit(x_train)
    if pca.singular_values_[-1] <= np.finfo(float).eps * max(x_train.shape) * pca.singular_values_[0]:
        raise ValueError("Insufficient training rank for PCA")

    # Port of fig4_regularized_lda.m: Fisher directions after whitening with
    # a fixed trace-scaled covariance shrinkage, fitted on training rows.
    mean = x_train.mean(axis=0)
    class_means = np.stack([x_train[y_train == label].mean(0) for label in CLASSES])
    residual = x_train - class_means[y_train - 1]
    covariance = residual.T @ residual / (len(y_train) - len(CLASSES))
    variance = np.trace(covariance) / covariance.shape[0]
    regularized = (1 - LDA_SHRINKAGE) * covariance
    regularized.flat[:: covariance.shape[0] + 1] += LDA_SHRINKAGE * variance
    lower = cholesky(regularized, lower=True)
    counts = np.bincount(y_train)[CLASSES]
    between = np.sqrt(counts[:, None] / len(y_train)) * (class_means - mean)
    whitened = solve_triangular(lower, between.T, lower=True).T
    if np.linalg.matrix_rank(whitened) < DIMENSION:
        raise ValueError("Insufficient training discriminant rank for LDA")
    _, _, axes = np.linalg.svd(whitened, full_matrices=False)
    projection = solve_triangular(lower.T, axes[:DIMENSION].T)
    return {"PCA": (pca.transform(x_train), pca.transform(x_test)),
            "LDA": ((x_train - mean) @ projection, (x_test - mean) @ projection)}


def load_recording(data_root, neural_root, rat, session):
    folder = data_root / f"rat{rat}" / "CSUS5"
    meta = json.loads((folder / "metadata.json").read_text())
    if (str(meta["rat"]) != rat or meta["divisions"] != len(CLASSES)
            or DIMENSION not in meta["dimensions"] or meta["iterations"] < 1):
        raise ValueError(f"Unexpected metadata in {folder}")
    info = meta["sessions"][session]
    neural_dir = neural_root / f"rat{int(rat) if rat == '0314' else rat}" / "cebra_variables"
    x, y, n_trials = load_neural_session(neural_dir, session, len(CLASSES))
    if (n_trials, x.shape[1]) != (info["available_trials"], info["neurons"]):
        raise ValueError(f"{neural_dir}/{session} does not match CEBRA input dimensions")
    x = x.reshape(n_trials, SAMPLES_PER_TRIAL, x.shape[1])
    y = y.reshape(n_trials, SAMPLES_PER_TRIAL)
    runs = []
    for run in range(meta["iterations"]):
        path = folder / "heldout_embeddings" / f"{session}_dim{DIMENSION}_run{run:03d}.npz"
        with np.load(path, allow_pickle=False) as saved:
            if (int(saved["run"]) != run or int(saved["dimension"]) != DIMENSION):
                raise ValueError(f"Unexpected run or dimension in {path}")
            saved_ids = [saved[f"trial_ids_{role}"].ravel() for role in ("train", "test")]
            ids = restore_legacy_ids(*saved_ids, meta, session, path)
            legacy_ids = not all(np.array_equal(a, b) for a, b in zip(saved_ids, ids))
            trial_ids, labels, embeddings = [], [], []
            for role, count, role_ids in zip(("train", "test"),
                                             (info["train_trials"], info["heldout_trials"]), ids):
                z = np.asarray(saved[f"embedding_{role}"], dtype=float)
                label = saved[f"labels_{role}"].ravel()
                sample_ids = sample_trial_ids(role_ids, len(label), count, path, role)
                trials = sample_ids[::SAMPLES_PER_TRIAL]
                if not np.equal(trials, np.floor(trials)).all() or np.any((trials < 0) | (trials >= n_trials)):
                    raise ValueError(f"Out-of-range or noninteger {role} trial IDs in {path}")
                trials = trials.astype(int)
                if not np.array_equal(y[trials].ravel(), label):
                    raise ValueError(f"Raw and saved {role} labels disagree in {path}")
                if z.shape != (len(label), DIMENSION) or not np.isfinite(z).all():
                    raise ValueError(f"Invalid {role} embedding in {path}")
                trial_ids.append(trials)
                labels.append(label.astype(int))
                embeddings.append(z)
        if not np.array_equal(np.sort(np.concatenate(trial_ids)), np.arange(n_trials)):
            raise ValueError(f"Trial IDs do not partition the full recording in {path}")
        if runs and not all(np.array_equal(a, b) for a, b in zip(trial_ids, common_ids)):
            raise ValueError(f"Trial assignments differ across saved runs in {path}")
        common_ids = tuple(trial_ids)
        runs.append(tuple(embeddings))
    train, test = (x[ids].reshape(-1, x.shape[-1]).astype(float) for ids in common_ids)
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError(f"Nonfinite neural activity in {neural_dir}/{session}")
    return Recording(common_ids, tuple(labels), runs, fit_baselines(train, test, labels[0]), legacy_ids)


def prepare(embeddings, labels):
    train, test = embeddings
    normalization = fit_zscore_transform(train)
    train = apply_zscore_transform(train, normalization)
    test = apply_zscore_transform(test, normalization)
    anchors, classes = compute_task_bin_centroids(train, labels)
    if not np.array_equal(classes, CLASSES) or np.linalg.matrix_rank(anchors - anchors.mean(0)) < DIMENSION:
        raise ValueError(f"Training phase centroids cannot constrain a {DIMENSION}D alignment")
    return train, test, anchors


def score(recordings, n_shuffles, logreg_c, seed):
    run_counts = {len(recording.cebra) for recording in recordings.values()}
    if len(run_counts) != 1:
        raise ValueError("All recordings must have the same number of CEBRA runs")
    rng = np.random.default_rng(seed)
    rows = []
    fixed = {method: {key: prepare(r.baselines[method], r.labels[0]) for key, r in recordings.items()}
             for method in ("PCA", "LDA")}
    for run in range(run_counts.pop()):
        # Reuse each within-trial phase permutation across all three methods.
        shuffled = {}
        for key, recording in recordings.items():
            y = recording.labels[0].reshape(-1, SAMPLES_PER_TRIAL)
            shuffled[key] = [y.ravel()] + [
                np.concatenate([rng.permutation(CLASSES)[trial - 1] for trial in y])
                for _ in range(n_shuffles)
            ]
        prepared = dict(fixed, CEBRA={key: prepare(r.cebra[run], r.labels[0])
                                     for key, r in recordings.items()})
        for method in METHODS:
            latent = prepared[method]
            models = {key: [_make_decoder("logreg", random_state=0, logreg_c=logreg_c).fit(train, y)
                            for y in shuffled[key]]
                      for key, (train, _, _) in latent.items()}
            for source_session, target_session, comparison in COMPARISONS:
                for source_rat, target_rat in product(RATS, repeat=2):
                    source = (source_rat, source_session)
                    target = (target_rat, target_session)
                    _, test, target_anchors = latent[target]
                    if source != target:
                        transform = fit_procrustes_transform(target_anchors, latent[source][2])
                        test = apply_procrustes_transform(test, transform)
                    scope = "within_animal" if source_rat == target_rat else "cross_animal"
                    y = recordings[target].labels[1]
                    for shuffle, model in enumerate(models[source], start=-1):
                        accuracy = np.mean(model.predict(test) == y)
                        rows.append((comparison, scope, source_rat, target_rat, method, run, shuffle,
                                     len(y) // SAMPLES_PER_TRIAL, accuracy))
    return pd.DataFrame(rows, columns=["comparison", "scope", "train_rat", "test_rat", "method",
                                       "run", "shuffle", "test_trials", "accuracy"])


def jackknife_sem(leave_one_out):
    n = len(leave_one_out)
    return np.sqrt((n - 1) / n * np.sum((leave_one_out - leave_one_out.mean(0)) ** 2, axis=0))


def summarize(pairs):
    means, tests = [], []
    df = len(RATS) - 1
    critical = t.ppf(0.975, df)
    for (comparison, scope, condition), group in pairs.groupby(["comparison", "scope", "condition"]):
        paired = group.pivot(index=["train_rat", "test_rat"], columns="method", values="accuracy")
        expected = [pair for pair in product(RATS, repeat=2) if (pair[0] == pair[1]) == (scope == "within_animal")]
        paired = paired.reindex(index=pd.MultiIndex.from_tuples(expected), columns=list(METHODS))
        if paired.isna().any().any():
            raise ValueError(f"Incomplete method pairing for {comparison}/{scope}/{condition}")
        mean = paired.mean().to_numpy()
        source, target = (paired.index.get_level_values(i) for i in range(2))
        # Deleting all pairs incident to a rat accounts for its reuse in both roles.
        leave = np.stack([paired.loc[(source != rat) & (target != rat)].mean().to_numpy()
                          for rat in RATS])
        for method, estimate, sem in zip(METHODS, mean, jackknife_sem(leave)):
            means.append((comparison, scope, condition, method, len(paired), len(RATS), estimate, sem))
        if condition == "actual":
            for a, b in combinations(range(len(METHODS)), 2):
                difference = mean[b] - mean[a]
                sem = jackknife_sem(leave[:, b] - leave[:, a])
                p = 2 * t.sf(abs(difference / sem), df) if sem else (0.0 if difference else 1.0)
                tests.append((comparison, scope, METHODS[b], METHODS[a], difference, sem,
                              difference - critical * sem, difference + critical * sem, p, df))
    means = pd.DataFrame(means, columns=["comparison", "scope", "condition", "method",
                                         "n_pairs", "n_rats", "mean", "sem"])
    tests = pd.DataFrame(tests, columns=["comparison", "scope", "first", "second", "difference",
                                         "sem", "ci_low", "ci_high", "p_unadjusted", "df"])
    # Holm adjustment over all session and method contrasts within each scope.
    for _, group in tests.groupby("scope"):
        p = group.p_unadjusted.sort_values()
        adjusted = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
        tests.loc[p.index, "p_holm"] = adjusted
    return means, tests


def plot_comparison(pairs, summary, output):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6), sharex=True, sharey=True)
    colors = ["#3d74a5", "#1a8476", "#b44254"]
    ticks = np.arange(len(METHODS))
    for row, scope in enumerate(("cross_animal", "within_animal")):
        for col, comparison in enumerate(("A_to_A", "B_to_B", "A_to_B")):
            ax = axes[row, col]
            data = pairs[(pairs.scope == scope) & (pairs.comparison == comparison) & (pairs.condition == "actual")]
            values = data.pivot(index=["train_rat", "test_rat"], columns="method", values="accuracy")[list(METHODS)]
            ax.axhline(0.20, color="#65707a", linestyle="--", linewidth=0.9, zorder=0)
            for offset, values_row in zip(np.linspace(-0.09, 0.09, len(values)), values.to_numpy()):
                ax.plot(ticks + offset, values_row, "o-", color="#738092",
                        alpha=0.39, linewidth=0.8, markersize=3, zorder=1)
            estimates = summary[(summary.scope == scope) & (summary.comparison == comparison)
                                & (summary.condition == "actual")].set_index("method").loc[list(METHODS)]
            for i, color in enumerate(colors):
                ax.errorbar(i, estimates["mean"].iloc[i], yerr=estimates["sem"].iloc[i], fmt="D",
                            color=color, markeredgecolor="white", markersize=7, capsize=4, zorder=4)
            ax.set(ylim=(0, 1.03), xlim=(-0.29, 2.29), xticks=ticks, xticklabels=METHODS)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="x", labelbottom=True, length=0)
            if row == 0:
                ax.set_title(COMPARISON_LABELS[comparison], fontweight="medium")
            if col == 0:
                ax.set_ylabel(("Cross-animal" if row == 0 else "Within-animal") + " accuracy")
    fig.suptitle("Held-out five-phase decoding", fontsize=15, fontweight="semibold")
    fig.text(0.5, 0.025, "Lines connect matched observations   •   Diamonds show mean ± rat jackknife SEM"
             "   •   Dashed line shows 0.20 chance", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    fig.savefig(output / "comparison.png", dpi=220)
    fig.savefig(output / "comparison.pdf")
    fig.savefig(output / "comparison.svg")
    plt.close(fig)


def main():
    global DIMENSION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--neural-root", type=Path, default=DEFAULT_INPUT.parent)
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=3)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--shuffles", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--logreg-c", type=float, default=0.1, help="C from the historical comparison")
    args = parser.parse_args()
    DIMENSION = args.dimension
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT.with_name(f"figure4f_heldout_pca_lda_cebra_{DIMENSION}d")
    if args.shuffles < 1 or not np.isfinite(args.logreg_c) or args.logreg_c <= 0:
        parser.error("Use at least one shuffle and a positive finite --logreg-c.")
    output = args.output_dir.resolve()
    if output in {DEFAULT_OUTPUT.resolve(), (OUTPUT.parent / "fig4_pca_matlab").resolve()} or (
        OUTPUT.parent / "fig4_pca_matlab"
    ).resolve() in output.parents:
        parser.error("Choose a separate directory for the held-out comparison.")

    recordings = {}
    audit = []
    for rat, session in product(RATS, SESSIONS):
        print(f"Validating inputs for rat {rat} {session}", flush=True)
        r = load_recording(args.data_root, args.neural_root, rat, session)
        recordings[rat, session] = r
        for role, trials in zip(("train", "heldout"), r.trial_ids):
            audit.extend((rat, session, role, order, trial, r.legacy_ids)
                         for order, trial in enumerate(trials))
    scored = score(recordings, args.shuffles, args.logreg_c, args.seed)
    keys = ["comparison", "scope", "train_rat", "test_rat", "method", "condition"]
    pairs = (scored.assign(condition=np.where(scored.shuffle < 0, "actual", "source_label_shuffle"))
             .groupby(keys, as_index=False).accuracy.mean())
    summary, contrasts = summarize(pairs)
    output.mkdir(parents=True, exist_ok=True)
    for scope in ("cross_animal", "within_animal"):
        for name, frame in (("run_scores", scored), ("pair_scores", pairs)):
            frame[frame.scope == scope].to_csv(output / f"{scope}_{name}.csv", index=False)
    summary.to_csv(output / "mean_sem.csv", index=False)
    contrasts.to_csv(output / "paired_contrasts.csv", index=False)
    pd.DataFrame(audit, columns=["rat", "session", "partition", "order", "trial_index_zero_based",
                                 "legacy_ids_restored"]).to_csv(output / "trial_partitions.csv", index=False)
    settings = dict(vars(args), dimension=DIMENSION, lda_shrinkage=LDA_SHRINKAGE,
                    runs=len(next(iter(recordings.values())).cebra), scheme="CSUS5",
                    fitting_partition="original CEBRA training trials for embeddings, normalization, centroids and decoder",
                    evaluation_partition="original CEBRA held-out trials",
                    metric="sample accuracy (equals balanced accuracy with two samples per class per trial)",
                    inference="delete-one-rat jackknife; paired t approximation with df=4; Holm across nine contrasts per scope")
    (output / "settings.json").write_text(json.dumps(settings, default=str, indent=2) + "\n")
    plot_comparison(pairs, summary, output)
    print(summary[summary.condition == "actual"].to_string(index=False))
    print(contrasts.to_string(index=False))


if __name__ == "__main__":
    main()

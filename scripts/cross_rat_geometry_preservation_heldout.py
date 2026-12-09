#!/usr/bin/env python3
"""Held-out Figure 4d cross-rat geometry from saved model outputs."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


def centroids(z, labels):
    labels = np.asarray(labels).reshape(-1)
    return np.vstack([np.mean(z[labels == b], axis=0) for b in sorted(np.unique(labels))])


def score(a, b):
    return float(spearmanr(pdist(a), pdist(b)).correlation)


def main(args):
    files = [Path(x) for x in args.rat_npz]
    data = []
    for path in files:
        d = np.load(path, allow_pickle=True)
        rat = str(np.asarray(d['rat_id']).item())
        data.append((rat, np.asarray(d['embeddingAn_runs']), np.asarray(d['embeddingB1_runs']),
                     np.asarray(d['labelsAn']), np.asarray(d['labelsB1'])))
    rows = []
    rng = np.random.default_rng(args.seed)
    for (ra, aa, ab, la, lb), (rb, ba, bb, lba, lbb) in combinations(data, 2):
        for family, left, right, ll, rr in [('A_vs_A', aa, ba, la, lba),
                                             ('A_vs_B', aa, bb, la, lbb),
                                             ('B_vs_B', ab, bb, lb, lbb)]:
            nr = min(len(left), len(right))
            for run in range(nr):
                ca, cb = centroids(left[run], ll), centroids(right[run], rr)
                real = score(ca, cb)
                null = []
                for _ in range(args.shuffles):
                    null.append(score(ca, cb[rng.permutation(len(cb))]))
                rows.append({'rat_pair': f'{ra}__{rb}', 'comparison': family,
                             'run': run, 'real': real, 'shuffle_mean': np.mean(null),
                             'shuffle_scores': ';'.join(map(str, null))})
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'cross_rat_geometry_heldout_results.csv', index=False)
    frame.groupby('comparison').agg(real_mean=('real','mean'), real_sem=('real', lambda x: x.std(ddof=1)/np.sqrt(len(x))),
                                    shuffle_mean=('shuffle_mean','mean'), n=('real','count')).reset_index().to_csv(
                                        out / 'cross_rat_geometry_heldout_summary.csv', index=False)
    print(frame.groupby('comparison')['real'].mean())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('rat_npz', nargs='+')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--shuffles', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    main(p.parse_args())

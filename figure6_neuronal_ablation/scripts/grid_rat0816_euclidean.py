"""First-stage 3D forward Euclidean search for rat0816."""
import argparse
import itertools
import json
import os
from pathlib import Path

import grid_forward_transfer_rat0816 as grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['initial', 'followup'], default='initial')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--data', type=Path, default=Path(os.environ.get('DATA', Path.home() / 'Programming/data_eyeblink')))
    parser.add_argument('--chunk-seconds', type=int, default=21600)
    args = parser.parse_args()
    if args.out is None:
        suffix = '_followup' if args.stage == 'followup' else ''
        args.out = Path('results/grid_rat0816_forward_transfer_euclidean_3d' + suffix)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'followup':
        rates = (0.0055, 0.009)
        temperatures = (1.67,)
        iterations = (200_000, 250_000, 300_000)
    else:
        rates = (0.001, 0.003, 0.0055, 0.0066, 0.009)
        temperatures = (0.01, 0.1, 0.33, 0.66, 1.0, 1.67, 2.66)
        iterations = (75_000, 150_000)
    seeds = (20001, 20101)
    spec = dict(rat='rat0816', context='forward', output_dimension=3,
                distance='euclidean', temperature_mode='auto',
                split_protocol='first 75% of complete A(n) trials for training; all valid B(1) trials for transfer',
                decoder='32-neighbor cosine KNN', learning_rates=list(rates),
                min_temperatures=list(temperatures), iterations=list(iterations),
                seeds=list(seeds), total_fits=len(rates)*len(temperatures)*len(iterations)*len(seeds))
    spec_path = args.out / 'grid.json'
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError(f'Grid definition changed in {args.out}')
    grid.atomic_json(spec_path, spec)
    sessions = grid.load_data(args.data)
    return grid.run_shared(sessions, args.out, list(itertools.product(rates, temperatures, iterations, seeds)),
                           3, args.chunk_seconds, distance='euclidean')


if __name__ == '__main__':
    raise SystemExit(main())

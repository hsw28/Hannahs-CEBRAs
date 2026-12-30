"""Refined 3D forward cosine search for rat0816."""
import argparse
import itertools
import json
import os
from pathlib import Path

import grid_forward_transfer_rat0816 as grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('results/grid_rat0816_forward_transfer_cosine_refined_3d'))
    parser.add_argument('--data', type=Path, default=Path(os.environ.get('DATA', Path.home() / 'Programming/data_eyeblink')))
    parser.add_argument('--chunk-seconds', type=int, default=21600)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rates = (0.004, 0.00475, 0.0055, 0.006, 0.0065)
    temperatures = (1.2, 1.45, 1.67, 1.9, 2.2)
    iterations = (100_000, 200_000, 250_000, 300_000, 400_000)
    seeds = (20001, 20101)
    spec = dict(rat='rat0816', context='forward', output_dimension=3,
                distance='cosine', temperature_mode='auto',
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
                           3, args.chunk_seconds, distance='cosine')


if __name__ == '__main__':
    raise SystemExit(main())

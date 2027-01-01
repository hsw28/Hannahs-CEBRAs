"""Focused 3D forward cosine search for rat0314 on Quest."""
import argparse
import itertools
import json
import os
from pathlib import Path

import grid_forward_transfer_rat0816 as grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(os.environ.get('DATA', Path.home() / 'Programming/data_eyeblink')))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--chunk-seconds', type=int, default=151200)
    args = parser.parse_args()
    grid.RAT = 'rat0314'
    rates = (0.0001, 0.0003, 0.00055, 0.001)
    temperatures = (0.33, 0.66, 1.0, 1.67)
    iterations = (75_000, 150_000, 300_000)
    seeds = (20001, 20101)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = dict(rat='rat0314', context='forward', output_dimension=3,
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

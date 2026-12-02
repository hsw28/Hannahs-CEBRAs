"""Reuse matching-group An results; fit only An-1 real/shuffled models and compare.

Run from the animal's cebra_variables directory:
  python /path/to/repo/scripts/pos_consistencyAA_script.py --parameter_set_name set0222

Defaults: traceA1An_A1.mat and PosA1.mat are the user-confirmed An-1 inputs.
Search position_consistency_results recursively for this animal's selected-group/dim3
results, without requiring a job ID. Multiple matches require an explicit
--reference-an directory. Optional positional inputs override the MAT defaults.
Default raw preprocessing matches the AB runner:
cells x time traces, time/x/y positions, sigma-2 position smoothing, every
second position frame, ending-frame speed >=4 with the existing velocity code.
No additional task exclusion is introduced relative to that AB analysis.
Defaults: group 2 (use --parameter-group 1 for group 1), matching hyperparameters, 3 dimensions, 20 fits per new model.
Existing An/An_shuffled best embeddings and all run archives are copied, never
trained or transformed again. Their original .pt weights remain in the source.
All scores are descriptive in-sample linear R2 on mutual nearest-position
matches (2 coordinate-unit tolerance, at least 100 unique sample pairs).
The original An population remains fixed; the An-1 input defines its own
population. Neurons need not be matched for this independently fitted latent
comparison; this is not a registered-cell coordinate decoder.
"""
import argparse
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pos_consistencyAB import parameter_sets, prepare_session
from pos_consistencyAA import load_reference, resolve_reference, run_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traceAnminus1', type=Path, nargs='?', default=Path('traceA1An_A1.mat'))
    parser.add_argument('PosAnminus1', type=Path, nargs='?', default=Path('PosA1.mat'))
    parser.add_argument('--reference-an', type=Path, default=Path('position_consistency_results'),
                        help='Search root, job directory, or exact matching-group result directory.')
    parser.add_argument('--parameter_set_name', choices=list(parameter_sets()['2']), required=True)
    parser.add_argument('--parameter-group', choices=['1', '2'], default='2')
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--dimension', type=int, default=3)
    parser.add_argument('--device', default='cuda_if_available')
    parser.add_argument('--prepared', action='store_true')
    parser.add_argument('--min-speed', type=float, default=4.)
    parser.add_argument('--max-match-distance', type=float, default=2.)
    parser.add_argument('--min-pairs', type=int, default=100)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/position_consistency_AA'))
    args = parser.parse_args()
    if (args.iterations < 1 or args.dimension < 1 or args.min_pairs < 2 or
            not 0 < args.max_match_distance < float('inf') or
            not 0 <= args.min_speed < float('inf')):
        parser.error('Invalid number of runs, dimension, speed or matching settings.')
    for path in (args.traceAnminus1, args.PosAnminus1):
        if not path.is_file():
            parser.error('Missing An-1 input: %s' % path)
    reference = resolve_reference(args.reference_an, args.parameter_set_name, args.dimension, args.parameter_group)
    manifest, saved = load_reference(reference, args.parameter_set_name, args.dimension,
                                     args.iterations, args.prepared, args.min_speed, args.parameter_group)
    import cebra
    session = prepare_session(cebra.load_data(file=str(args.traceAnminus1)),
                               cebra.load_data(file=str(args.PosAnminus1)),
                               prepared=args.prepared, min_speed=args.min_speed)
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    destination = args.output_dir / ('%s_group%s_dim%d_%s' %
                                   (args.parameter_set_name, args.parameter_group, args.dimension, stamp))
    metadata = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    print('Reusing An and An_shuffled from:', reference, flush=True)
    print('Training only An-1 real/shuffled models using group', args.parameter_group, manifest['config'], flush=True)
    run_analysis(reference, manifest, saved, session, destination, args.parameter_set_name,
                 args.iterations, args.device, args.max_match_distance, args.min_pairs, metadata, parameter_group=args.parameter_group)
    print('Saved:', destination, flush=True)


if __name__ == '__main__':
    main()

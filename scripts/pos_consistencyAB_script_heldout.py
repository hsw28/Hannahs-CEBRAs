"""Fit held-out An/B1 position models, or reuse An for An/An-1 via the AA runner."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pos_consistencyAA import resolve_reference
from pos_consistencyAB import array_digest, parameter_sets
from pos_consistency_heldout import PARTITIONS, STREAM, read_partition, run_analysis, split_session


def main(within_a=False):
    parser = argparse.ArgumentParser(description=(
        'Reuse held-out An fits and compare them with An-1.' if within_a
        else 'Fit and score held-out An/B1 position consistency.'))
    if within_a:
        parser.add_argument('traceAnminus1', type=Path, nargs='?', default=Path('traceA1An_A1.mat'))
        parser.add_argument('PosAnminus1', type=Path, nargs='?', default=Path('PosA1.mat'))
        parser.add_argument('--reference-an', type=Path, default=Path('position_consistency_results_heldout'))
    else:
        for name in ('traceAn', 'traceB1', 'PosAn', 'PosB1'):
            parser.add_argument(name, type=Path)
    groups = parameter_sets()
    parser.add_argument('--parameter_set_name', choices=list(groups['2']), required=True)
    parser.add_argument('--parameter-group', choices=('1', '2') if within_a else ('1', '2', 'both'),
                        default='2' if within_a else 'both')
    dimension_flags = ('--dimension',) if within_a else ('--dimensions', '--dimension')
    parser.add_argument(*dimension_flags, dest='dimensions', type=int,
                        nargs=1 if within_a else '+', default=[3])
    parser.add_argument('--iterations', type=int, default=20, help='Number of independent CEBRA fits per model')
    parser.add_argument('--device', default='cuda_if_available')
    parser.add_argument('--prepared', action='store_true', help='Use preprocessed arrays in chronological order')
    parser.add_argument('--min-speed', type=float, default=4.)
    parser.add_argument('--test-fraction', type=float, default=.5,
                        help='Final contiguous fraction of each recording held out before preprocessing')
    parser.add_argument('--max-match-distance', type=float, default=2.)
    parser.add_argument('--min-pairs', type=int, default=100,
                        help='Minimum mutual position matches in each partition')
    suffix = 'AA_heldout' if within_a else 'heldout'
    default_output = Path('outputs') / f'position_consistency_{suffix}'
    parser.add_argument('--output-dir', type=Path, default=default_output)
    # A global search root survives resubmission under a new SLURM job ID.
    default_root = 'position_consistency_AA_results_heldout' if within_a else 'position_consistency_results_heldout'
    parser.add_argument('--resume-search-root', type=Path, default=Path(default_root))
    parser.add_argument('--resume-from', type=Path,
                        help='Exact held-out results directory, or auto to find the unique animal/group/dimension')
    if not within_a:
        parser.add_argument('--seed', type=int, default=42)
        parser.add_argument('--max-iterations', type=int, help='Override training length, for example for a smoke test')
    args = parser.parse_args()
    if (args.iterations < 1 or min(args.dimensions) < 1 or not 0 < args.test_fraction < 1
            or not 0 < args.max_match_distance < float('inf') or args.min_pairs < 2
            or not 0 <= args.min_speed < float('inf')):
        parser.error('Invalid iterations, dimensions, split, matching, or minimum speed.')
    if not within_a and (args.seed < 0 or (args.max_iterations is not None and args.max_iterations < 1)):
        parser.error('Use a nonnegative seed and positive --max-iterations.')
    if args.resume_from and (len(args.dimensions) != 1 or args.parameter_group == 'both'):
        parser.error('--resume-from requires exactly one parameter group and dimension.')

    animal = args.parameter_set_name
    split = dict(prepared=args.prepared, min_speed=args.min_speed, test_fraction=args.test_fraction)
    second = 'Anminus1' if within_a else 'B1'
    options = dict(animal=animal, repeats=args.iterations, split=split,
                   min_pairs=args.min_pairs, max_match_distance=args.max_match_distance)
    reference = None
    if within_a:
        group, dimension = args.parameter_group, args.dimensions[0]
        reference = resolve_reference(args.reference_an, animal, dimension, group)
        ref = json.loads((reference / 'manifest.json').read_text())
        expected = dict(stream=STREAM, animal=animal, parameter_group=group, split=split,
                        repeats=args.iterations, sessions=['An', 'B1'])
        for key, value in expected.items():
            if ref.get(key) != value:
                raise ValueError(f'An reference mismatch for {key} in {reference}: expected {value!r}')
        if ref['config']['output_dimension'] != dimension:
            raise ValueError(f'An reference does not have dimension {dimension}: {reference}')
        saved_an = read_partition(reference, 'An')
        for key in PARTITIONS:
            expected_hash = ref['input_fingerprints']['An'][key][1:]
            if [array_digest(a) for a in (saved_an.positions[key], saved_an.frames[key])] != expected_hash:
                raise ValueError(f'An {key} partition differs from the reference manifest in {reference}')
        sessions = {'An': saved_an}
        inputs = {second: (args.traceAnminus1, args.PosAnminus1)}
        options.update(seed=ref['seed'], reference_manifest=ref)
    else:
        sessions = {}
        inputs = {'An': (args.traceAn, args.PosAn), 'B1': (args.traceB1, args.PosB1)}
        options['seed'] = args.seed

    import cebra
    for name, (trace, position) in inputs.items():
        try:
            sessions[name] = split_session(cebra.load_data(file=str(trace)),
                                           cebra.load_data(file=str(position)), **split)
        except ValueError as error:
            raise ValueError(f'{name} ({trace}, {position}): {error}') from error
    options['inputs'] = {name: [str(p.resolve()) for p in paths] for name, paths in inputs.items()}

    selected_groups = ('1', '2') if args.parameter_group == 'both' else (args.parameter_group,)
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    for group in selected_groups:
        for dimension in args.dimensions:
            if within_a:
                config = dict(ref['config'], device=args.device)
            else:
                config = dict(groups[group][animal], model_architecture='offset10-model', batch_size=512,
                              output_dimension=dimension, conditional='time_delta', device=args.device,
                              num_hidden_units=32, time_offsets=1, verbose=False)
                if args.max_iterations is not None:
                    config['max_iterations'] = args.max_iterations
            output = args.output_dir / f'{animal}_group{group}_dim{dimension}_{stamp}'
            if args.resume_from:
                output = args.resume_from
                if output == Path('auto'):
                    output = resolve_reference(args.resume_search_root, animal, dimension, group)
            manifest = dict(options, config=config, parameter_group=group)
            run_analysis(output, second, sessions, manifest, resume=args.resume_from is not None,
                         reference=reference)


if __name__ == '__main__':
    main()

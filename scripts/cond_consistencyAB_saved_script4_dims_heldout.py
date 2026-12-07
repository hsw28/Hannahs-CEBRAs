import argparse
import numpy as np
import cebra
import sys

sys.path.extend(['/home/hsw967/Programming/Hannahs-CEBRAs',
                 '/home/hsw967/Programming/Hannahs-CEBRAs/scripts',
                 '/Users/Hannah/Programming/Hannahs-CEBRAs'])
from cond_consistencyAB_saved4_dims_heldout import main

PARAMETERS = {
    'set0222': dict(learning_rate=.0055, min_temperature=1.5, max_iterations=77000, distance='euclidean', temp_mode='constant'),
    'set0307': dict(learning_rate=.0025, min_temperature=4., max_iterations=70000, distance='euclidean', temp_mode='constant'),
    'set0313': dict(learning_rate=.0035, min_temperature=1.67, max_iterations=20000, distance='cosine', temp_mode='auto'),
    'set0314': dict(learning_rate=.0075, min_temperature=1.67, max_iterations=18000, distance='euclidean', temp_mode='constant'),
    'set0816': dict(learning_rate=.0095, min_temperature=2.66, max_iterations=25000, distance='cosine', temp_mode='constant'),
    'test': dict(learning_rate=.02, min_temperature=.02, max_iterations=10, distance='cosine', temp_mode='auto'),
}

p = argparse.ArgumentParser()
for name in ['traceA1', 'traceAn', 'traceB1', 'traceB2', 'trainingA1', 'trainingAn', 'trainingB1', 'trainingB2']:
    p.add_argument(name)
p.add_argument('how_many_divisions', type=int)
p.add_argument('pretrial_y_or_n', type=int)
p.add_argument('--iterations', type=int, default=20)
p.add_argument('--parameter_set_name', choices=PARAMETERS, default='set0222')
p.add_argument('--output-dir', default='.')
p.add_argument('--train-fraction', type=float, default=.5)
a = p.parse_args()

traces = [cebra.load_data(file=getattr(a, n)) for n in ['traceA1', 'traceAn', 'traceB1', 'traceB2']]
labels = [cebra.load_data(file=getattr(a, n))[0, :].flatten()
          for n in ['trainingA1', 'trainingAn', 'trainingB1', 'trainingB2']]
main(*traces, *labels, a.iterations, PARAMETERS[a.parameter_set_name],
     a.parameter_set_name, a.how_many_divisions, a.output_dir, a.train_fraction)

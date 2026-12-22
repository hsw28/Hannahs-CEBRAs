"""Intact rat0313, matched task-only splits and seeds, single-frame CEBRA."""
from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch
from train import Encoder
from sklearn.neighbors import KNeighborsClassifier
from common import PARAMETERS, labels
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist

rat = 'rat0313'
output = Path('results/offset1_rat3')
output.mkdir(parents=True, exist_ok=True)
lr, temp, steps, distance, mode = PARAMETERS[rat]
rows = []

def distances(embedding):
    phase = labels(len(embedding)).astype(int)
    centers = np.array([embedding[phase == k].mean(0) for k in range(1, 6)], dtype=float)
    sd = centers.std(0)
    return pdist((centers - centers.mean(0)) / np.where(sd == 0, 1, sd))

with np.load('results/' + rat + '.npz') as data:
    for base_seed in [20001, 20101]:
        fitted = {}
        for session in ['An', 'B1']:
            seed = base_seed + int(session == 'B1')
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            train = data[session][data[session+'tr']]
            test = data[session][data[session+'te']]
            kwargs = dict(model_architecture='offset1-model', batch_size=512,
                          learning_rate=lr, output_dimension=2, max_iterations=steps,
                          distance=distance, conditional='time_delta', device='cuda',
                          num_hidden_units=32, time_offsets=1, verbose=False,
                          temperature_mode=mode)
            kwargs['min_temperature' if mode == 'auto' else 'temperature'] = temp
            model = Encoder(**kwargs)
            model.blocks = None
            model.fit(train.reshape(-1, train.shape[-1]), labels(train.size // train.shape[-1]))
            train_z = model.transform(train.reshape(-1, train.shape[-1]))
            test_z = model.transform(test.reshape(-1, test.shape[-1]))
            fitted[session] = (model, train_z, test_z)
        model, train_z, test_z = fitted['An']
        decoder = KNeighborsClassifier(n_neighbors=32, metric='cosine').fit(train_z, labels(len(train_z)))
        b = data['B1'][data['B1te']]
        cross = model.transform(b.reshape(-1, b.shape[-1]))
        row = dict(seed=base_seed, within=decoder.score(test_z, labels(len(test_z))),
                   transfer=decoder.score(cross, labels(len(cross))),
                   geometry=spearmanr(distances(test_z), distances(fitted['B1'][2]))[0])
        rows.append(row)
        print(row, flush=True)
        pd.DataFrame(rows).to_csv(output/'scores.csv', index=False)

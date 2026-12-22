"""Compare five-frame task-only and continuous context for intact rat0313."""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from cebra.integrations.sklearn.dataset import SklearnDataset
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.neighbors import KNeighborsClassifier
from common import PARAMETERS, labels
from train import Encoder


class FiveFrameDataset(SklearnDataset):
    def __getitem__(self, index):
        phase = index % 10
        offsets = torch.arange(-2, 3, device=index.device)
        return self.raw_blocks[(index // 10)[:, None], phase[:, None] + 5 + offsets].transpose(1, 2)


class FiveFrameEncoder(Encoder):
    def _prepare_data(self, X, y):
        dataset, multi = super()._prepare_data(X, y)
        if self.blocks is not None:
            assert not multi and isinstance(dataset, SklearnDataset)
            dataset.__class__ = FiveFrameDataset
            dataset.raw_blocks = torch.as_tensor(self.blocks, device=self.device_)
        return dataset, multi


def distances(z):
    phase = labels(len(z))
    centers = np.array([z[phase == k].mean(0) for k in range(1, 6)], dtype=float)
    sd = centers.std(0)
    return pdist((centers - centers.mean(0)) / np.where(sd == 0, 1, sd))


def embed(model, data, context):
    z = model.transform(data.reshape(-1, data.shape[-1]))
    if context == 'continuous':
        return z.reshape(len(data), 19, 2)[:, 5:15].reshape(-1, 2)
    return z


def main():
    output = Path('results/offset5_rat3')
    output.mkdir(parents=True, exist_ok=True)
    lr, temp, steps, distance, mode = PARAMETERS['rat0313']
    rows = []
    with np.load('results/rat0313.npz') as data:
        for context in ['concat', 'continuous']:
            for base_seed in [20001, 20101]:
                embeddings = {}
                for session in ['An', 'B1']:
                    seed = base_seed + int(session == 'B1')
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
                    kwargs = dict(model_architecture='offset5-model', batch_size=512,
                                  learning_rate=lr, output_dimension=2, max_iterations=steps,
                                  distance=distance, conditional='time_delta', device='cuda',
                                  num_hidden_units=32, time_offsets=1, verbose=False,
                                  temperature_mode=mode)
                    kwargs['min_temperature' if mode == 'auto' else 'temperature'] = temp
                    model = FiveFrameEncoder(**kwargs)
                    train_ids, test_ids = data[session+'tr'], data[session+'te']
                    train = data[session][train_ids]
                    test = data[session][test_ids]
                    model.blocks = None
                    if context == 'continuous':
                        assert data[session+'ok'][train_ids].all()
                        assert data[session+'ok'][test_ids].all()
                        model.blocks = data[session+'ctx'][train_ids]
                        assert np.array_equal(model.blocks[:, 5:15], train)
                        assert np.array_equal(data[session+'ctx'][test_ids, 5:15], test)
                    model.fit(train.reshape(-1, train.shape[-1]), labels(len(train)*10))
                    assert (model.offset_.left, model.offset_.right) == (2, 3)
                    test_input = data[session+'ctx'][test_ids] if context == 'continuous' else test
                    embeddings[session] = embed(model, test_input, context)
                    if session == 'An':
                        train_input = model.blocks if context == 'continuous' else train
                        train_z = embed(model, train_input, context)
                        decoder = KNeighborsClassifier(n_neighbors=32, metric='cosine')
                        decoder.fit(train_z, labels(len(train_z)))
                        cross_input = data['B1ctx'][data['B1te']] if context == 'continuous' else data['B1'][data['B1te']]
                        cross_z = embed(model, cross_input, context)
                a, b = embeddings['An'], embeddings['B1']
                row = dict(context=context, seed=base_seed,
                           within=decoder.score(a, labels(len(a))),
                           transfer=decoder.score(cross_z, labels(len(cross_z))),
                           geometry=spearmanr(distances(a), distances(b))[0])
                rows.append(row)
                print(row, flush=True)
                pd.DataFrame(rows).to_csv(output/'scores.csv', index=False)


if __name__ == '__main__':
    main()

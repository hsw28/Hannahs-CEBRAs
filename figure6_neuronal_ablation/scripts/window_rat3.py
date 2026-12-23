"""Compare temporal contexts on matched intact rat0313 task frames."""
import argparse
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
import cebra
from cebra.models.model import _OffsetModel
from cebra.models import register
from cebra.integrations.sklearn.dataset import SklearnDataset
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from common import PARAMETERS
from train import Encoder


def architecture(width):
    # Use the standard CEBRA architectures where available.
    if width in (1, 5, 10):
        return f'offset{width}-model'

    name = f'window{width}-model'

    @register(name)
    class WindowModel(_OffsetModel):
        def __init__(self, num_neurons, num_units, num_output, normalize=True):
            super().__init__(
                nn.Conv1d(num_neurons, num_units, width), nn.GELU(),
                nn.Conv1d(num_units, num_output, 1),
                num_input=num_neurons, num_output=num_output, normalize=normalize)

        def get_offset(self):
            return cebra.data.Offset(width // 2, width - width // 2)

    return name


class WindowDataset(SklearnDataset):
    def __getitem__(self, index):
        return self.windows[index].transpose(1, 2)


class WindowEncoder(Encoder):
    def _prepare_data(self, X, y):
        dataset, multi = super()._prepare_data(X, y)
        assert not multi and isinstance(dataset, SklearnDataset)
        dataset.__class__ = WindowDataset
        dataset.windows = torch.as_tensor(self.windows, device=self.device_)
        return dataset, multi


def make_windows(recorded, blocks, trial_ids, phases, width, context):
    """Return windows and target positions, using identical eligible targets."""
    left = width // 2
    right = width - left
    target = (trial_ids[:, None] * 10 + phases).ravel()
    if context == 'concat':
        positions = np.arange(len(trial_ids))[:, None] * 10 + phases
        indices = (positions.ravel()[:, None] - left + np.arange(width)).clip(0, len(trial_ids)*10-1)
        windows = recorded[trial_ids].reshape(-1, recorded.shape[-1])[indices]
        centers = np.full(len(target), left)
    elif context == 'within_trial':
        starts = (phases - left).clip(0, 10-width)
        indices = starts[:, None] + np.arange(width)
        windows = recorded[trial_ids[:, None, None], indices[None, :, :]].reshape(-1, width, recorded.shape[-1])
        centers = np.tile(phases - starts, len(trial_ids))
    else:
        starts = 5 + phases - (left if context == 'centered' else 0)
        indices = starts[:, None] + np.arange(width)
        assert indices.min() >= 0 and indices.max() < blocks.shape[1]
        windows = blocks[trial_ids[:, None, None], indices[None, :, :]].reshape(-1, width, recorded.shape[-1])
        centers = np.full(len(target), left if context == 'centered' else 0)
    return np.ascontiguousarray(windows), centers, target


def embed(model, windows, centers, left):
    # Place each window's target at the model's standard output position.
    z = model.transform(windows.reshape(-1, windows.shape[-1]))
    z = z.reshape(len(windows), windows.shape[1], -1)
    return z[:, left]


def distance_vector(z, y):
    centers = np.array([z[y == k].mean(0) for k in range(1, 6)], dtype=float)
    sd = centers.std(0)
    return pdist((centers - centers.mean(0)) / np.where(sd == 0, 1, sd))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--offset', type=int, default=5, help='Number of imaging frames, 1–5 with all task targets')
    parser.add_argument('--contexts', nargs='+', choices=['concat','centered','forward','within_trial'],
                        default=['concat','centered','forward','within_trial'])
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    width = args.offset
    if not 1 <= width <= 5:
        parser.error('Use 1–5 frames: the cached recording has four frames after the task window.')
    # Cached continuous windows cover five frames before and four after each trial.
    phases = np.arange(10)
    if len(phases) < 5 or len(set(phases//2)) != 5:
        parser.error('Available forward context must retain all five phases.')
    name = architecture(width)
    output = Path(f'results/window{width}_rat3')
    output.mkdir(parents=True, exist_ok=True)
    lr, temp, steps, distance, mode = PARAMETERS['rat0313']
    rows = []
    with np.load('results/rat0313.npz') as data:
        for context in args.contexts:
            for base_seed in (20001, 20101):
                embeddings = {}
                for session in ('An', 'B1'):
                    seed = base_seed + int(session == 'B1')
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
                    kwargs = dict(model_architecture=name, batch_size=512, learning_rate=lr,
                                  output_dimension=2, max_iterations=steps, distance=distance,
                                  conditional='time_delta', device=args.device, num_hidden_units=32,
                                  time_offsets=1, verbose=False, temperature_mode=mode)
                    kwargs['min_temperature' if mode == 'auto' else 'temperature'] = temp
                    model = WindowEncoder(**kwargs)
                    model.blocks = None
                    recorded, blocks = data[session], data[session+'ctx']
                    train_ids, test_ids = data[session+'tr'], data[session+'te']
                    def windows_for(ids):
                        assert data[session+'ok'][ids].all()
                        return make_windows(recorded, blocks, ids, phases, width, context)
                    train_w, train_c, train_t = windows_for(train_ids)
                    test_w, test_c, test_t = windows_for(test_ids)
                    train_y = (train_t % 10 // 2 + 1).astype('float32')
                    test_y = (test_t % 10 // 2 + 1).astype('float32')
                    centers = train_w[np.arange(len(train_w)), train_c]
                    model.windows = train_w
                    model.fit(centers, train_y)
                    embeddings[session] = (embed(model, test_w, test_c, width//2), test_y)
                    if session == 'An':
                        train_z = embed(model, train_w, train_c, width//2)
                        decoder = KNeighborsClassifier(n_neighbors=32, metric='cosine').fit(train_z, train_y)
                        cross_w, cross_c, cross_t = make_windows(
                            data['B1'], data['B1ctx'], data['B1te'], phases, width, context)
                        cross_z = embed(model, cross_w, cross_c, width//2)
                        cross_y = (cross_t % 10 // 2 + 1).astype('float32')
                a, ay = embeddings['An']
                b, by = embeddings['B1']
                row = dict(offset=width, context=context, seed=base_seed,
                           within=balanced_accuracy_score(ay, decoder.predict(a)),
                           transfer=balanced_accuracy_score(cross_y, decoder.predict(cross_z)),
                           geometry=spearmanr(distance_vector(a, ay), distance_vector(b, by))[0],
                           targets_per_trial=len(phases))
                rows.append(row)
                print(row, flush=True)
                pd.DataFrame(rows).to_csv(output/'scores.csv', index=False)


if __name__ == '__main__':
    main()

"""Compare temporal contexts on matched intact task frames."""
import argparse
import os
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
from common import RATS, PARAMETERS, load_session, variables, read_mat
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


def make_windows(recorded, blocks, trial_ids, phases, width, context, padding):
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
        starts = padding + phases - (left if context == 'centered' else 0)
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
    parser.add_argument('--rat', choices=list(RATS), default='rat0313')
    parser.add_argument('--offset', type=int, default=5, help='Number of imaging frames, 1–10')
    parser.add_argument('--contexts', nargs='+', choices=['concat','centered','forward','within_trial'],
                        default=['concat','centered','forward','within_trial'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--data', type=Path, default=Path(os.environ.get(
        'DATA', Path.home() / 'Programming/data_eyeblink')),
        help='Original data_eyeblink directory containing rat314/cebra_variables')
    args = parser.parse_args()
    width = args.offset
    if not 1 <= width <= 10:
        parser.error('Choose an offset between 1 and 10.')
    phases = np.arange(10)
    if len(phases) < 5 or len(set(phases//2)) != 5:
        parser.error('Available forward context must retain all five phases.')
    name = architecture(width)
    rat = args.rat
    label = {'rat0313': 'rat3', 'rat0816': 'rat5'}.get(rat, rat)
    output = Path(f'results/window{width}_{label}')
    output.mkdir(parents=True, exist_ok=True)
    lr, temp, steps, distance, mode = PARAMETERS[rat]
    rows = []
    padding = width - 1
    with np.load(f'results/{rat}.npz') as data:
        recordings = {}
        for session in ('An', 'B1'):
            original, _, frames, _, _ = load_session(args.data, rat, session)
            assert np.array_equal(original, data[session]), 'Original and cached task frames differ'
            raw = read_mat(variables(args.data, rat), 'traceAnB1_' + session).T
            indices = frames[:, :1] + np.arange(-padding, 10 + padding)
            train_ids, test_ids = data[session+'tr'], data[session+'te']
            valid = (indices.min(1) >= 0) & (indices.max(1) < len(raw))
            train_ids = train_ids[valid[train_ids]]
            test_ids = test_ids[valid[test_ids]]
            # Keep evaluation neighborhoods disjoint from all training neighborhoods.
            train_frames = np.unique(indices[train_ids])
            test_ids = np.array([i for i in test_ids if not np.isin(indices[i], train_frames).any()], dtype=int)
            if not len(train_ids) or not len(test_ids):
                raise ValueError(f'{session}: no disjoint complete windows remain')
            blocks = np.zeros((len(frames), indices.shape[1], raw.shape[1]), dtype=np.float32)
            blocks[valid] = raw[indices[valid]].astype(np.float32)
            assert np.array_equal(blocks[valid, padding:padding+10], original[valid])
            recordings[session] = (original, blocks, train_ids, test_ids)
            print(session, 'training trials', len(train_ids), 'evaluation trials', len(test_ids), flush=True)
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
                    recorded, blocks, train_ids, test_ids = recordings[session]
                    def windows_for(ids):
                        return make_windows(recorded, blocks, ids, phases, width, context, padding)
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
                            recordings['B1'][0], recordings['B1'][1], recordings['B1'][3],
                            phases, width, context, padding)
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

"""CEBRA 0.4 trial-local training and inference with the Fig. 2 decoder."""
import random
import time
from types import MethodType

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score

from common import PARAMETERS, labels
from cond_consistencyAB_saved4_dims_heldout import CEBRA, model_kwargs


def trial_windows(dataset, index):
    start = (index // 10)[:, None] * 10
    offset = torch.arange(-dataset.offset.left, dataset.offset.right, device=index.device)
    local = (index[:, None] % 10 + offset).clamp(0, 9)
    return start + local


class SeededNativeCEBRA(CEBRA):
    """Standard CEBRA indexing with the same explicit RNG seeding as TrialCEBRA."""
    def _prepare_loader(self, dataset, max_iterations, is_multisession):
        loader, solver = super()._prepare_loader(dataset, max_iterations, is_multisession)
        loader.distribution.generator.manual_seed(torch.initial_seed())
        loader.distribution.prior.generator.manual_seed(torch.initial_seed() + 1)
        return loader, solver


class TrialCEBRA(CEBRA):
    def _prepare_data(self, X, y):
        dataset, multi = super()._prepare_data(X, y)
        if multi or len(X) % 10:
            raise ValueError("Expected a single session of complete ten-frame trials")
        dataset.expand_index = MethodType(trial_windows, dataset)
        return dataset, multi

    def _prepare_loader(self, dataset, max_iterations, is_multisession):
        loader, solver = super()._prepare_loader(dataset, max_iterations, is_multisession)
        distribution = loader.distribution
        distribution.generator.manual_seed(torch.initial_seed())
        distribution.prior.generator.manual_seed(torch.initial_seed() + 1)
        # Use only genuine within-trial behavioral differences in time_delta.
        keep = torch.arange(len(dataset), device=self.device_) % 10 >= self.time_offsets
        distribution.time_difference = distribution.time_difference[keep]
        return loader, solver


def parameters(rat, args):
    lr, temperature, steps, distance, mode = PARAMETERS[rat]
    kw = dict(model_kwargs(dict(learning_rate=lr, min_temperature=temperature,
                                  max_iterations=args.smoke_iterations or steps,
                                  distance=distance, temp_mode=mode), 2),
                device=args.device)
    if getattr(args, "fig2", False):
        kw["output_dimension"] = 3
        if mode == "auto":
            kw.pop("temperature_mode")  # same omission as cond_compare_iterations5.py
    return kw


def fit(x, kw, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cuda = kw["device"].startswith("cuda")
    if cuda:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    flat = x.reshape(-1, x.shape[-1])
    if kw["output_dimension"] == 3:
        model = SeededNativeCEBRA(**kw).fit(flat, phase_labels(len(flat)))
    else:
        model = TrialCEBRA(**kw).fit(flat, labels(len(flat)))
    if cuda:
        torch.cuda.synchronize()
    return model, dict(fit_seconds=time.perf_counter()-started,
                       fit_peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0)


@torch.inference_mode()
def embed(model, trials, batch_frames=2048):
    if not isinstance(model, TrialCEBRA):
        if trials.ndim == 4:
            # Keep independent perturbations separate at convolution boundaries.
            return np.stack([embed(model, v) for v in trials])
        return model.transform(trials.reshape(-1, trials.shape[-1]))
    net = model.model_.eval()
    x = torch.as_tensor(trials, device=model.device_).reshape(-1, 10, trials.shape[-1])
    offsets = torch.arange(-model.offset_.left, model.offset_.right, device=x.device)
    windows = (torch.arange(10, device=x.device)[:, None] + offsets).clamp(0, 9)
    chunks = []
    for group in x.split(max(1, batch_frames // 10)):
        values = group[:, windows].flatten(0, 1).transpose(1, 2)
        chunks.append(net(values.contiguous()).cpu().numpy())
    embedding = np.concatenate(chunks)
    if not np.isfinite(embedding).all():
        raise ValueError("Nonfinite encoder output")
    return embedding


def phase_labels(n, start=0):
    return ((np.arange(start, start+n) % 10) // 2 + 1).astype(np.float32)


def decoder(z):
    return KNeighborsClassifier(n_neighbors=32, metric="cosine").fit(z, phase_labels(len(z)))


def score(dec, z):
    return balanced_accuracy_score(labels(len(z)), dec.predict(z))


def geometry(train, test, start=0):
    def centroids(z, offset=0):
        y = phase_labels(len(z), offset)
        return np.stack([z[y == phase].mean(axis=0) for phase in range(1, 6)])
    ref = centroids(train)
    center = centroids(test, start)
    scale = ref.std(axis=0)
    distance = pdist((center - ref.mean(axis=0)) / np.where(scale == 0, 1, scale))
    raw = pdist(center)
    residual = test - center[phase_labels(len(test), start).astype(int)-1]
    dispersion = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    return distance, raw.mean(), dispersion


def rho(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y)[0])

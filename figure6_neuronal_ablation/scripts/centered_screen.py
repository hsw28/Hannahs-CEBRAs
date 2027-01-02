"""Five-rat centered continuous CSUS5 screen. One shared queue per filesystem."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time
from functools import lru_cache

import cebra
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from common import RATS
import grid_forward_transfer_rat0816 as grid
from window_rat3 import WindowEncoder

OLD_STEPS = (25000, 50000, 75000, 100000, 150000)
STEPS = (1000, 5000, 10000, 15000, *OLD_STEPS, 200000, 250000)
SEEDS = (20001, 20101, 20201)
STOP = False


def stop(*_):
    global STOP
    STOP = True


def plan(site, rates=(.0055, .00055, .009, .003),
         fixed=(1.67, .66, 2.66), floors=(1.67, .66, .1)):
    # Rotate seed assignment so each site sees every setting and animal.
    jobs = []
    for i, seed in enumerate(SEEDS):
        for j, lr in enumerate(rates):
            for k in range(len(fixed)):
                for d, distance in enumerate(('cosine', 'euclidean')):
                    for m, mode in enumerate(('constant', 'auto')):
                        floor = floors[k] if m else None
                        start = max(1., 2*floor) if m else fixed[k]
                        for r, rat in enumerate(RATS):
                            if (i+j+k+d+m+r) % 2 != int(site == 'quest'):
                                continue
                            jobs.append(dict(rat=rat, seed=seed, distance=distance,
                                             temperature_mode=mode, temperature=start,
                                             min_temperature=floor, learning_rate=lr))
    return jobs


# (learning rate, historical task temperature, position LR, position floor).
# Task temperatures are tested as fixed values even for rat0313, whose
# historical auto start was below its floor. Also test genuine auto separately.
ANCHORS = {
    'rat0222': (.0055, 1.5, .000055, 1e-9),
    'rat0307': (.0025, 4., .000663, 1.5),
    'rat0313': (.0035, 1.67, .00055, .95),
    'rat0314': (.0075, 1.67, .001, 1e-9),
    'rat0816': (.0095, 2.66, .001, .15),
}


def targeted_plan(site):
    jobs = []
    for r, (rat, (lr, temp, pos_lr, pos_floor)) in enumerate(ANCHORS.items()):
        settings = [
            (lr, 'constant', temp), (lr, 'auto', temp),
            (lr, 'constant', .15), (lr, 'auto', .15),
            (lr, 'constant', .33), (lr, 'auto', .33),
            (pos_lr, 'auto', pos_floor), (pos_lr, 'constant', .15),
            (.00055, 'constant', .33), (.00055, 'auto', .33),
        ]
        for k, (rate, mode, value) in enumerate(settings):
            for i, seed in enumerate(SEEDS):
                for d, distance in enumerate(('cosine', 'euclidean')):
                    if (i+k+d+r) % 2 != int(site == 'quest'):
                        continue
                    auto = mode == 'auto'
                    jobs.append(dict(rat=rat, seed=seed, distance=distance,
                                     temperature_mode=mode, learning_rate=rate,
                                     temperature=max(1., 2*value) if auto else value,
                                     min_temperature=value if auto else None))
    return jobs


def additional_plan(site):
    # Previous targeted fits may belong to either cluster. Keep their IDs.
    def key(job):
        return tuple(sorted(job.items()))
    covered = {key(job) for cluster in ('mit', 'quest') for job in targeted_plan(cluster)}
    extra = plan(site, (.0055, .00055, .009, .003, .0015, .0066),
                 fixed=(.1, .33, 1.), floors=(1e-9, .33, 1.))
    return [job for job in extra if key(job) not in covered]


@lru_cache(None)
def inputs(root, rat):
    data = {}
    digest = hashlib.sha256()
    for session in ('An', 'B1'):
        original, _, frames, _, _ = grid.load_session(root, rat, session)
        folder = grid.variables(root, rat)
        raw = grid.read_mat(folder, 'traceAnB1_' + session).T
        labels = grid.read_mat(folder, 'eyeblink' + session)[0].ravel()
        # Offset10 assigns the sixth input to the target. No clipping or padding.
        indices = frames[:, :, None] + np.arange(-5, 5)
        valid = (indices.min((1,2)) >= 0) & (indices.max((1,2)) < len(raw))
        ids = np.flatnonzero(valid)
        outside = np.column_stack((indices[ids,0,:5], indices[ids,-1,6:]))
        if np.any(labels[outside] > 0):
            raise ValueError(f'{rat} {session}: neighboring task inside centered context')
        if session == 'An':
            cut = int(.75 * len(frames))
            train, held = ids[ids < cut], ids[ids >= cut]
            if np.intersect1d(indices[train], indices[held]).size:
                raise ValueError(f'{rat}: overlapping A(n) train and validation windows')
            splits = [('train', train), ('held_an', held)]
        else:
            splits = [('transfer', ids)]
        for key, selected in splits:
            w = np.ascontiguousarray(raw[indices[selected].reshape(-1, 10)], dtype=np.float32)
            t = (selected[:, None]*10 + np.arange(10)).ravel()
            if not len(w) or not np.isfinite(w).all() or not np.array_equal(
                    w[:,5], original[selected].reshape(len(w), -1)):
                raise ValueError(f'{rat} {key}: invalid centered windows')
            digest.update(w.tobytes())
            digest.update(t.tobytes())
            data[key] = (w, (t % 10 // 2 + 1).astype('float32'), t)
    print(rat, {k:len(v[0])//10 for k,v in data.items()}, flush=True)
    return data, digest.hexdigest()


@torch.no_grad()
def score(net, data, device):
    net.eval()
    result = {}
    for name, (w, y, _) in data.items():
        z = net(torch.as_tensor(w, device=device).transpose(1, 2)).reshape(len(w), 3).cpu().numpy()
        if name == 'train':
            decoder = KNeighborsClassifier(n_neighbors=32, metric='cosine').fit(z, y)
        pred = decoder.predict(z)
        result[name] = float(balanced_accuracy_score(y, pred))
        result[name+'_frame_accuracy'] = (pred == y).reshape(-1, 10).mean(0).tolist()
        result[name+'_counts'] = confusion_matrix(y, pred, labels=np.arange(1,6)).tolist()
    net.train()
    return result


def fit(job, root, folder, device, deadline, smoke=False):
    data, digest = inputs(root, job['rat'])
    w, y, _ = data['train']
    seed = job['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cuda = device == 'cuda'
    steps = (8,) if smoke else STEPS
    params = dict(model_architecture='offset10-model', batch_size=512, output_dimension=3,
                  conditional='time_delta', time_offsets=1, num_hidden_units=32,
                  device=device, verbose=False, max_iterations=max(steps))
    params.update({k:v for k,v in job.items() if k not in ('seed','rat') and v is not None})
    model = WindowEncoder(**params)
    model.windows, model.blocks = w, None
    solver, net, loader, multi = model._prepare_fit(w[:,5], y)
    assert not multi
    net.train()
    generators = [loader.distribution.generator, loader.distribution.prior.generator]
    temp = lambda: float(solver.criterion.temperature)
    if not np.isclose(temp(), job['temperature']):
        raise RuntimeError('Unexpected initial temperature')
    meta = dict(context='centered', offsets=list(range(-5,5)), job=job, parameters=params, input_sha256=digest, cebra=cebra.__version__,
                torch=str(torch.__version__), steps=list(steps),
                trials={k:(v[2][::10]//10).tolist() for k,v in data.items()})
    run = dict(gpu=torch.cuda.get_device_name() if cuda else 'cpu',
               slurm=os.getenv('SLURM_JOB_ID'), cuda=torch.version.cuda,
               jit=os.getenv('PYTORCH_JIT','default'))
    history, scores, workers = [], [], []
    start = 0
    elapsed = 0.
    if not smoke:
        # Legacy live A100 workers look only for resume.pt.
        path = folder/('resume-h100.pt' if os.getenv('CENTERED_H100')=='1' else 'resume.pt')
        if path.exists():
            # Only read our own locally generated optimizer checkpoints.
            import inspect
            opts = {'weights_only':False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
            state = torch.load(path, map_location='cpu', **opts)
            old = state['meta']
            if old['steps'] == list(OLD_STEPS) and old['parameters']['max_iterations'] == max(OLD_STEPS):
                # Same optimizer and constant LR. Only extend the loop and scoring schedule.
                old = dict(old, steps=list(steps),
                           parameters=dict(old['parameters'], max_iterations=max(steps)))
            if old != meta:
                raise ValueError('Checkpoint inputs or software changed: '+str(path))
            for key in ['model','criterion','optimizer']:
                getattr(solver,key).load_state_dict(state[key])
            random.setstate(state['random'])
            np.random.set_state(state['numpy'])
            torch.set_rng_state(state['cpu'])
            if cuda:
                torch.cuda.set_rng_state(state['cuda'])
            for gen, value in zip(generators,state['generators']):
                gen.set_state(value)
            history, scores, workers = state['history'], state['scores'], state['workers']
            start, elapsed = state['step'], state['seconds']
    workers.append(dict(run, start_step=start))
    begin = time.monotonic()
    for n, batch in enumerate(loader, start+1):
        stats = solver.step(batch)
        if n == 1 and job['temperature_mode']=='auto':
            grad = solver.criterion.log_inverse_temperature.grad
            if grad is None or not torch.isfinite(grad).all() or not grad.abs().sum().item():
                raise RuntimeError('Automatic temperature has no initial gradient')
            workers[-1]['initial_temp_gradient'] = grad.item()
        if n % 100 and n not in steps and n != 1:
            continue
        if not np.isfinite(float(stats['total'])):
            raise FloatingPointError(str(job))
        if n in steps:
            scores.append(dict(step=n, temperature=temp(), **score(net,data,device)))
            print(job, scores[-1]['step'], scores[-1]['transfer'], flush=True)
            if smoke:
                return True
        pause = STOP or time.monotonic() >= deadline
        if n == 1 or n % 1000 == 0 or n in steps or pause:
            recent = solver.history[-1000:]
            history.append(dict(step=n, temperature=temp(), lr=solver.optimizer.param_groups[0]['lr'],
                                loss=float(np.mean(recent)), loss_sd=float(np.std(recent)),
                                samples=len(recent), seconds=elapsed+time.monotonic()-begin,
                                components={k:float(v) for k,v in stats.items()}))
        if n % 5000 and n not in steps and not pause:
            continue
        payload = dict(meta=meta, workers=workers, history=history, scores=scores,
                       seconds=elapsed+time.monotonic()-begin, step=n)
        if n == max(steps):
            grid.atomic_json(folder/'done.json',payload)
            for p in (path, folder/'progress.json'):
                if p.exists():
                    p.unlink()
            return True
        tmp = folder/'resume.tmp'
        torch.save(dict(payload, model=net.state_dict(), optimizer=solver.optimizer.state_dict(),
                        criterion=solver.criterion.state_dict(), random=random.getstate(),
                        numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state() if cuda else None,
                        generators=[g.get_state() for g in generators]), tmp)
        tmp.replace(path)
        grid.atomic_json(folder/'progress.json',payload)
        if pause:
            return False
    raise RuntimeError('Loader ended early')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('site',choices=['mit','quest'])
    parser.add_argument('root',type=Path)
    parser.add_argument('--seconds',type=int,required=True)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    deadline = time.monotonic()+args.seconds
    signal.signal(signal.SIGUSR1,stop)
    signal.signal(signal.SIGTERM,stop)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    jobs = plan(args.site)
    prefix = 'centered_screen_250k_' if os.getenv('CENTERED_FRESH_250K') == '1' else 'centered_screen_v1_'
    out = args.root/(prefix+args.site)
    print(torch.cuda.get_device_name(),torch.__version__,cebra.__version__,out)
    for rat in RATS:
        inputs(args.root,rat)
    for job in jobs:
        if job['rat']=='rat0816' and job['seed']==SEEDS[0] and job['learning_rate'] in (.0055,.00055) and job['temperature'] in (1.67,3.34):
            fit(job,args.root,None,'cuda',deadline,True)
    print('GPU checks passed',flush=True)
    if args.check:
        return 0
    # Preserve all original folder IDs and the manifest used by live v1 workers.
    manifest = out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != jobs:
        raise ValueError('Grid changed, use a new output directory')
    if not manifest.exists():
        grid.atomic_json(manifest,jobs)
    original_count = len(jobs)
    jobs += plan(args.site, (.0015, .0066))
    extended = out/'manifest_250k.json'
    if extended.exists() and json.loads(extended.read_text()) != jobs:
        raise ValueError('Extended grid changed')
    grid.atomic_json(extended, jobs)
    # Interleave new rates with original settings and rotate seeds in each block.
    def priority(i):
        count = original_count if i < original_count else len(jobs)-original_count
        local = i if i < original_count else i-original_count
        seed, offset = divmod(local, count//len(SEEDS))
        return offset//10, seed, i
    order = sorted(range(len(jobs)), key=priority)
    if os.getenv('CENTERED_FRESH_250K') == '1':
        # Append to preserve prior checkpoint IDs. Alternate targeted and core
        # blocks, cycling through every rat before advancing to the next seed.
        base = len(jobs)
        jobs += targeted_plan(args.site)
        expanded = out/'manifest_targeted.json'
        if expanded.exists() and json.loads(expanded.read_text()) != jobs:
            raise ValueError('Targeted grid changed')
        grid.atomic_json(expanded, jobs)
        targeted = sorted(range(base, len(jobs)), key=lambda i: (i-base) % 30)
        order = [idx for j in range(0,base,10)
                 for idx in targeted[j//2:j//2+5] + order[j:j+10]]
        start_extra = len(jobs)
        jobs += additional_plan(args.site)
        wide = out/'manifest_wide.json'
        if wide.exists() and json.loads(wide.read_text()) != jobs:
            raise ValueError('Expanded grid changed')
        grid.atomic_json(wide, jobs)
        # Interleave new temperatures with the existing queue from the outset.
        from itertools import zip_longest
        order = [idx for pair in zip_longest(range(start_extra, len(jobs)), order)
                 for idx in pair if idx is not None]
        print(f'Expanded grid: {len(jobs)} fits on {args.site}', flush=True)
    backfill = False
    while not STOP and time.monotonic()<deadline:
        busy = False
        for i in order:
            job = jobs[i]
            folder = out/f'{i:04d}'
            if not backfill and (folder/'done.json').exists():
                continue
            folder.mkdir(exist_ok=True)
            with (folder/'lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    busy = True
                    continue
                done = folder/'done.json'
                if done.exists():
                    if not backfill:
                        continue
                    record = json.loads(done.read_text())
                    if [s['step'] for s in record['scores']] == list(STEPS):
                        continue
                    # No weights remain for completed runs. Keep the old result
                    # and replace it with a single full trajectory, never spliced scores.
                    archive = folder/'original_scores.json'
                    if archive.exists():
                        raise ValueError('Unexpected second incomplete run: '+str(folder))
                    done.replace(archive)
                    for name in ('resume.pt','resume-h100.pt','progress.json'):
                        (folder/name).unlink(missing_ok=True)
                # Check under the same lock as training and result publication.
                other = 'resume.pt' if os.getenv('CENTERED_H100')=='1' else 'resume-h100.pt'
                if (folder/other).exists():
                    continue
                if not fit(job,args.root,folder,'cuda',deadline):
                    return 75
                break
        else:
            if not backfill:
                backfill = True
                continue
            # Keep a regular worker available for interrupted preemptable fits.
            if busy and os.getenv('SLURM_ARRAY_TASK_ID')=='0' and os.getenv('SLURM_JOB_PARTITION')=='mit_normal_gpu':
                time.sleep(30)
                continue
            return 0
    return 75


if __name__=='__main__':
    raise SystemExit(main())

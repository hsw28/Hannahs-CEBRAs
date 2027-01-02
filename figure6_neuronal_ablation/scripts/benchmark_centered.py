"""Measure aggregate centered training throughput on one GPU, outside the grid."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import time


def worker(args, rank, barrier, queue):
    try:
        import centered_screen as screen
        torch = screen.torch
        torch.set_num_threads(1)
        cuda = args.device == 'cuda'
        if cuda:
            name = torch.cuda.get_device_name()
            if torch.cuda.device_count() != 1 or 'H100' not in name:
                raise RuntimeError(f'Expected one visible H100, got {name}')
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Same workload across concurrency levels, with independent seeds.
        job = dict(rat=args.rat, seed=20001+100*rank, distance='cosine',
                   temperature_mode='auto', temperature=1., min_temperature=.33,
                   learning_rate=.0055)
        screen.STEPS = (args.warmup, args.warmup+args.steps)
        original = screen.score
        times = []

        def timed_score(net, data, device):
            if times:
                if cuda:
                    torch.cuda.synchronize()
                end = time.monotonic()
                used = 0
                if cuda:
                    free, total = torch.cuda.mem_get_info()
                    used = (total-free)/2**30
                queue.put((times[0], end, used))
                barrier.wait(timeout=300)
            result = original(net, data, device)
            if not times:
                if cuda:
                    torch.cuda.synchronize()
                barrier.wait(timeout=300)
                times.append(time.monotonic())
            return result

        # Only this spawned process uses the timing wrapper. All files are temporary.
        screen.score = timed_score
        with tempfile.TemporaryDirectory() as tmp:
            screen.fit(job, args.root, Path(tmp), args.device, float('inf'))
    except BaseException:
        barrier.abort()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--rat', default='rat0314')
    parser.add_argument('--warmup', type=int, default=250)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--counts', nargs='+', type=int, default=[1,2,3,4,1])
    args = parser.parse_args()
    if min(args.steps,args.warmup)<1 or args.counts[0]!=1 or not all(1<=n<=4 for n in args.counts):
        parser.error('Use positive step counts and start with one worker, maximum four.')
    ctx = mp.get_context('spawn')
    baseline = None
    for n in args.counts:
        barrier, queue = ctx.Barrier(n), ctx.Queue()
        children = [ctx.Process(target=worker,args=(args,i,barrier,queue)) for i in range(n)]
        try:
            for child in children:
                child.start()
            while any(p.is_alive() for p in children):
                if any(p.exitcode not in (0,None) for p in children):
                    raise RuntimeError(f'Benchmark failed at {n} workers')
                time.sleep(.2)
            if any(p.exitcode for p in children):
                raise RuntimeError(f'Benchmark failed at {n} workers')
            rows = [queue.get(timeout=5) for _ in children]
        finally:
            for p in children:
                if p.is_alive():
                    p.terminate()
                if p.pid:
                    p.join()
            queue.close()
        seconds = max(r[1] for r in rows)-min(r[0] for r in rows)
        rate = n*args.steps/seconds
        if baseline is None:
            baseline = rate
        print('BENCH', json.dumps(dict(workers=n, rat=args.rat, steps_per_worker=args.steps,
              aggregate_steps_s=round(rate,2), speedup=round(rate/baseline,3),
              training_fits_per_day=round(rate*86400/250000,1),
              gpu_used_GiB_at_end=round(max(r[2] for r in rows),2))), flush=True)


if __name__ == '__main__':
    main()

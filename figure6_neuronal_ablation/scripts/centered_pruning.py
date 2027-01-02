"""Deterministic, seed-independent audit assignment and B(1) stopping policy."""
from collections import defaultdict
import hashlib
import json


def config_key(job):
    return json.dumps({k:v for k,v in job.items() if k != 'seed'}, sort_keys=True)


def audit_keys(jobs):
    by_rat = defaultdict(set)
    for job in jobs:
        by_rat[job['rat']].add(config_key(job))
    def rank(key):
        return hashlib.sha256(('centered-v1:'+key).encode()).digest()
    return {key for keys in by_rat.values()
            for key in sorted(keys, key=rank)[:round(len(keys)/10)]}


def decision(scores):
    """First eligible stop, using only the checkpoints observed up to that point."""
    anchor = float('-inf')
    stale = 0
    peak = float('-inf')
    for s in scores:
        n, value = s['step'], s['transfer']
        peak = max(peak, value)
        if value >= anchor + .01 - 1e-12:
            anchor, stale = value, 0
        else:
            stale += 1
        if n >= 50000 and peak <= .23 + 1e-12:
            return n, 'low_transfer'
        if n >= 25000 and stale >= 4:
            return n, 'patience'
    return None, None


def summary(scores, audit):
    step, reason = decision(scores)
    best = max(scores, key=lambda s:s['transfer'])
    return dict(audit=audit, policy_step=step, policy_reason=reason,
                best_step=best['step'], best_transfer=best['transfer'],
                missed_gain_pp=None if not step else 100*(best['transfer']-max(
                    s['transfer'] for s in scores if s['step'] <= step)))

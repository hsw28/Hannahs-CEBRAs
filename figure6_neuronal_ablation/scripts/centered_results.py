"""Summarize one or both centered_screen_v1 folders without importing CEBRA."""
import csv
from centered_pruning import audit_keys, config_key, summary
import json
from pathlib import Path
import statistics
import sys
from collections import defaultdict

if len(sys.argv)<2:
    sys.exit('Pass one or both centered_screen_v1 directories')
rows, traces, stops = [], [], []
groups = defaultdict(dict)
hashes = {}
for arg in sys.argv[1:]:
    root = Path(arg)
    manifest = root/'manifest_250k.json'
    if (root/'manifest_targeted.json').exists():
        manifest = root/'manifest_targeted.json'
    if (root/'manifest_wide.json').exists():
        manifest = root/'manifest_wide.json'
    jobs = json.loads((manifest if manifest.exists() else root/'manifest.json').read_text())
    audits = audit_keys(jobs)
    completed = 0
    for i,job in enumerate(jobs):
        folder = root/f'{i:04d}'
        try:
            record = json.loads((folder/'done.json').read_text())
            completed += 1
            status = record.get('stop_reason','legacy_complete')
        except FileNotFoundError:
            try:
                record = json.loads((folder/'progress.json').read_text())
                status = 'in_progress'
            except FileNotFoundError:
                continue
        meta = record['meta']
        rat = job['rat']
        if meta.get('context') != 'centered' or job != meta['job'] or hashes.setdefault(rat,meta['input_sha256']) != meta['input_sha256']:
            sys.exit('Incompatible inputs for '+rat)
        base = dict(job, site=root.name, cebra=meta['cebra'], torch=meta['torch'])
        if record['scores']:
            stops.append(dict(base, status=status, last_step=record['step'],
                              **summary(record['scores'], config_key(job) in audits)))
        for h in record['history']:
            traces.append(dict(base, **h))
        for s in record['scores']:
            key = (rat,job['distance'],job['temperature_mode'],job['learning_rate'],
                   job['temperature'],job['min_temperature'],s['step'])
            if job['seed'] in groups[key]:
                sys.exit('Duplicate seed: '+str(job))
            groups[key][job['seed']] = 100*s['transfer']
            rows.append(dict(base, iterations=s['step'], effective_temperature=s['temperature'],
                             train=s['train'], held_an=s['held_an'], transfer_balanced_accuracy=s['transfer'],
                             **{f'{part}_frame_{i}':v for part in ('held_an','transfer')
                                for i,v in enumerate(s[part+'_frame_accuracy'],1)}))
    print(root, completed,'/',len(jobs),'finished')
for rat in sorted(hashes):
    print(rat,'distance mode LR start floor steps | transfer % ± SD (seeds)')
    ranked = [(k,list(v.values())) for k,v in groups.items() if k[0]==rat]
    ranked.sort(key=lambda kv:(len(kv[1]),statistics.mean(kv[1])),reverse=True)
    for key,v in ranked[:5]:
        sd = statistics.stdev(v) if len(v)>1 else float('nan')
        print(*key[1:],f'| {statistics.mean(v):.2f} ± {sd:.2f} ({len(v)}/3)')
checks = [s for s in stops if s['audit'] and s['last_step']==250000 and s['policy_step']]
if checks:
    gains = [s['missed_gain_pp'] for s in checks]
    print('Completed audit fits that would have stopped:',len(gains),
          'later gain >=1 pp:',sum(x>=1-1e-9 for x in gains),'max gain pp:',round(max(gains),2))
for name,table in [('centered_stops.csv',stops),('centered_scores.csv',rows),('centered_history.csv',traces)]:
    if table:
        with open(name,'w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

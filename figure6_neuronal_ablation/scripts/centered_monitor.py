"""Read-only grid monitoring. Writes only under OUT/monitor. Standard library only."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import statistics as stats
import subprocess
import time
import traceback

from centered_pruning import audit_keys, config_key, summary

ARRAYS = {'mit':'35540028,35540029', 'quest':'9331145,9331146,9330506,9330507'}


def scheduler(ids, alerts):
    lines = []
    for cmd in (['squeue','-r','-h','-j',ids,'-o','%i %P %T %M %R'],
                ['sacct','-X','-n','-P','-j',ids,'--format=JobID,State,Elapsed,ExitCode']):
        try:
            text = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=35,
                                           universal_newlines=True)
        except (OSError, subprocess.SubprocessError) as exc:
            alerts.append(cmd[0]+' unavailable: '+str(exc))
            continue
        if cmd[0]=='squeue':
            lines.extend(text.strip().splitlines() or ['No jobs in queue for '+ids])
        else:
            for row in text.splitlines():
                parts = row.split('|')
                if len(parts)>1 and parts[1].split('+')[0].split(' ')[0] in (
                    'FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','CANCELLED','PREEMPTED','BOOT_FAIL'):
                    alerts.append('Accounting event (check current queue): '+row)
    return lines


def save(path, text):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(text+'\n')
    tmp.replace(path)


def snapshot(root, ids, cache):
    jobs = json.loads((root/'manifest_wide.json').read_text())
    audits = audit_keys(jobs)
    dest = root/'monitor'
    now = time.time()
    stamp = datetime.fromtimestamp(now).astimezone().isoformat(timespec='seconds')
    alerts, counts, groups = [], Counter(), defaultdict(dict)
    audit = defaultdict(list)
    details, stale, h100 = [], [], defaultdict(list)
    steps = 0
    auto = floor = 0
    for i, job in enumerate(jobs):
        folder = root/('%04d'%i)
        try:
            if i not in cache:
                for file in ('done.json','progress.json','done.json'):
                    p = folder/file
                    try:
                        with p.open() as handle:
                            updated = os.fstat(handle.fileno()).st_mtime
                            rec = json.load(handle)
                        break
                    except FileNotFoundError:
                        continue
                else:
                    continue
                if rec['meta']['job'] != job or rec['meta']['context'] != 'centered':
                    raise ValueError('manifest mismatch')
                if file=='done.json':
                    rec['history'] = rec['history'][-1:]
                    rec['scores'] = [{k:s[k] for k in ('step','transfer','held_an')} for s in rec['scores']]
                    cache[i] = (rec,updated)
            else:
                rec, updated = cache[i]
            done = i in cache
            n = rec['step']
            scores = rec['scores']
            steps += n
            age = max(0,now-updated)/60
            counts['done' if done else 'partial'] += 1
            if done:
                counts[rec.get('stop_reason','legacy')] += 1
            elif age>45:
                stale.append('%04d (%dm)'%(i,age))
            worker = rec['workers'][-1]
            if 'H100' in worker['gpu'] and not done and age<15:
                h100[worker['slurm']].append(i)
            if job['temperature_mode']=='auto' and rec['history']:
                auto += 1
                floor += int(rec['history'][-1]['temperature'] <= job['min_temperature']*1.0001)
            for s in scores:
                key = (job['rat'],job['distance'],job['temperature_mode'],job['learning_rate'],
                       job['temperature'],job['min_temperature'],s['step'])
                groups[key][job['seed']] = (100*s['transfer'],100*s['held_an'])
            if not scores:
                continue
            is_audit = rec.get('audit',config_key(job) in audits)
            info = summary(scores,is_audit)
            if done and rec.get('stop_reason') in ('patience','low_transfer'):
                counts['pruned'] += 1
                counts['best_at_stop'] += int(info['best_step']==n)
            if is_audit:
                full = done and n==250000
                counts['full_audits' if full else 'partial_audits'] += 1
                stop = info['policy_step']
                if stop and scores[-1]['step']>stop:
                    gain = info['missed_gain_pp']
                    audit['complete' if full else 'partial'].append(gain)
                    details.append((gain,i,job['rat'],job['seed'],stop,info['best_step'],n))
                elif stop and not full:
                    counts['waiting'] += 1
        except (ValueError,KeyError,TypeError,IndexError,OSError) as exc:
            alerts.append('%04d: %s'%(i,exc))
    queue = scheduler(ids, alerts)
    if stale:
        alerts.append('Partial files unchanged >45 min (possibly preempted): '+', '.join(stale[:15]))
    history = dest/'history.csv'
    if history.exists():
        with history.open() as f:
            rows = list(csv.DictReader(f))
    else:
        rows = []
    with history.open('a',newline='') as f:
        w = csv.writer(f)
        if not rows:
            w.writerow(['time','epoch','finished','partial','iterations'])
        w.writerow([stamp,now,counts['done'],counts['partial'],steps])
    lines = [root.name+'   '+stamp,
             '%d/%d finished | %d partial | %d iterations saved'%
             (counts['done'],len(jobs),counts['partial'],steps),
             '%d patience | %d low transfer | %d/%d pruned at their best checkpoint'%
             (counts['patience'],counts['low_transfer'],counts['best_at_stop'],counts['pruned'])]
    if rows:
        first = rows[0]
        hours = (now-float(first['epoch']))/3600
        delta = counts['done']-int(first['finished'])
        if hours>0:
            lines.append('Since monitor start: +%d in %.2f h, %.1f fits/h, %.1f saved iterations/s'%
                         (delta,hours,delta/hours,(steps-int(first['iterations']))/(3600*hours)))
            if hours>=1 and delta>0:
                lines.append('Rough remaining hours at observed rate: %.1f (queue and pruning dependent)'%
                             ((len(jobs)-counts['done'])*hours/delta))
        if counts['done']<len(jobs) and any(now-float(row['epoch'])>=2700 and
                int(row['iterations'])==steps for row in rows[-6:]):
            alerts.append('No net iteration progress in at least 45 min')
    if h100:
        lines.append('H100 partial fits updated in last 15 min by job: '+
                     str({k:len(v) for k,v in h100.items()}))
    lines += ['Auto fits at floor at latest saved sample: %d/%d'%(floor,auto),
              '', 'FLAGS'] + (alerts or ['None observed']) + ['', 'SLURM '+ids]+queue
    lines += ['', 'AUDIT | B(1) gain above best available at hypothetical stop',
              '%d finished audit fits, %d partial, %d awaiting follow-up after stop'%
              (counts['full_audits'],counts['partial_audits'],counts['waiting'])]
    for status in ('complete','partial'):
        gains = audit[status]
        lines.append(status+' with follow-up: '+str(len(gains)))
        if gains:
            lines.append('  '+' | '.join('>= %d pp: %d/%d (%.1f%%)'%(threshold,hits,len(gains),
                         100*hits/len(gains)) for threshold in (1,2,5)
                         for hits in [sum(g>=threshold-1e-9 for g in gains)]))
            lines.append('  Median %.2f pp, max %.2f pp'%(stats.median(gains),max(gains)))
    lines.append('Largest gains incl. partial | fit rat seed hypothetical_stop best_step latest_step')
    lines += ['%+.2f pp  %04d %s %d %d %d %d'%row for row in sorted(details,reverse=True)[:10] if row[0]>0]
    lines += ['', 'EXPLORATORY | selected on B(1), local seeds only, more seeds ranked first',
              'rat  distance  mode  LR  start  floor  step  B(1)%  SD(pp)  held-A%  seeds']
    for rat in sorted({j['rat'] for j in jobs}):
        rank = [(k,list(v.values())) for k,v in groups.items() if k[0]==rat]
        rank.sort(key=lambda item:(len(item[1]),stats.mean(x[0] for x in item[1])),reverse=True)
        for k,vals in rank[:3]:
            b,a=zip(*vals)
            sd='%.2f'%stats.stdev(b) if len(b)>1 else '-'
            lines.append(' '.join(map(str,k))+'  %.2f  %s  %.2f  %d'%(stats.mean(b),sd,stats.mean(a),len(b)))
    save(dest/'morning.txt','\n'.join(lines))
    print(stamp,lines[1],alerts,flush=True)
    return counts['done']==len(jobs)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('site',choices=ARRAYS)
    p.add_argument('--ids')
    p.add_argument('--root',type=Path)
    p.add_argument('--hours',type=float,default=12)
    args=p.parse_args()
    base=Path.home()/'Programming' if args.site=='mit' else Path('/projects/p32072')
    root=args.root or base/'data_eyeblink'/('centered_screen_250k_'+args.site)
    if not (root/'manifest_wide.json').is_file():
        p.error('Missing manifest in '+str(root))
    dest=root/'monitor'
    dest.mkdir(exist_ok=True)
    with (dest/'lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Already monitoring '+str(root))
        end=time.monotonic()+3600*args.hours
        cache={}
        while True:
            try:
                if snapshot(root,args.ids or ARRAYS[args.site],cache):
                    break
            except Exception:
                traceback.print_exc()
                if args.hours<=0:
                    raise
            left=end-time.monotonic()
            if left<=0:
                break
            time.sleep(min(900,left))


if __name__=='__main__':
    main()

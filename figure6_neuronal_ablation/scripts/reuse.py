"""Stage only verified task-only files. The worker checks the environment key again."""
import csv,sys,json,hashlib,shutil
from pathlib import Path
pilot=Path(sys.argv[1])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
copied=0
for row in csv.DictReader(open('manifests/reuse.csv')):
    assert row['context']=='concat' and row['rat']=='rat0314'
    dest=Path('models')/row['pair']/row['session']
    src=pilot/dest
    if (dest/'done.json').exists():continue
    try:
        meta=json.loads((src/'done.json').read_text())
        if meta['script']!=sha(Path('scripts/train.py')):continue
        if any(str(meta['row'][k])!=v for k,v in row.items()):continue
        if any(sha(src/f)!=meta[f] for f in ['fit.npz','weights.pt']):continue
    except (ValueError,KeyError,OSError):continue
    dest.mkdir(exist_ok=True,parents=True)
    for name in ['fit.npz','weights.pt','done.json']:
        shutil.copyfile(src/name,dest/(name+'.tmp'))
        (dest/(name+'.tmp')).replace(dest/name)
    copied+=1
print('Staged',copied,'of 176 pilot checkpoints. Missing or incompatible fits will train.')

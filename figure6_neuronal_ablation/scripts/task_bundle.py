"""Build the MIT task-only snapshot without modifying either existing manifest."""
import csv,hashlib,tarfile,tempfile,math
from pathlib import Path
from collections import Counter
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
def write(file,rows):
    file.parent.mkdir(exist_ok=True)
    with file.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
def main():
    data=[x for x in read('manifests/full.csv') if x['context']=='concat']
    old=[x for x in read('manifests/pilot.csv') if x['context']=='concat']
    subsets=[x for x in read('removal_subsets/full.csv') if x['context']=='concat']
    assert len(old)==176 and len(data)==2228 and all(x in data for x in old)
    assert {x['pair'] for x in subsets}=={x['pair'] for x in data}
    costs={r['rat']:float(r['revised_hours'])*3600/int(r['n_fits']) for r in read('results/pilot/cost_projection.csv') if r['scope']=='full'}
    pairs=[data[i:i+2] for i in range(0,len(data),2)]
    assert all(a['pair']==b['pair'] and a['session']=='An' and b['session']=='B1' for a,b in pairs)
    assert len(set(a['pair'] for a,b in pairs))==len(pairs)
    # Serpentine assignment spreads the slower rats across both lanes.
    reused={r['pair'] for r in old}
    def seconds(ab):return 0 if ab[0]['pair'] in reused else costs[ab[0]['rat']]*2
    pairs.sort(key=seconds,reverse=True)
    count=math.ceil(len(pairs)/12)
    chunks=[[] for _ in range(count)]
    for i,pair in enumerate(pairs):
        j=i%count if i//count%2==0 else count-1-i%count
        chunks[j].append(pair)
    chunks.sort(key=len,reverse=True)
    # The last partial pass consists of reused pilot fits. Pack its leftovers.
    flat=[row for chunk in chunks for pair in chunk for row in pair]
    print(count,'tasks, estimated additional GPU hours',sum(map(seconds,pairs))/3600)
    with tempfile.TemporaryDirectory() as tmp,tarfile.open('figure6-task-only.tar.gz','w:gz') as tar:
        root=Path(tmp)
        for path,rows in [('manifests/full.csv',flat),('manifests/reuse.csv',old),('removal_subsets/full.csv',subsets)]:
            write(root/path,rows);tar.add(root/path,arcname=path)
        for rat in costs:
            name='results/'+rat+'.npz'
            assert {q['data_hash'] for q in data if q['rat']==rat}=={hashlib.sha256(Path(name).read_bytes()).hexdigest()}
            tar.add(name)
        for name in ['slurm/train.sbatch','slurm/evaluate.sbatch','slurm/task_only.sh','slurm/fill_normal.sh','manifests/partitions.csv','statistics/full_matching.csv','statistics/fig3_reference.csv','config.json']:
            tar.add(name)
        for mod in ['common','summarize','train','evaluate','plots','curves','reuse']:
            tar.add('scripts/'+mod+'.py')
if __name__=='__main__':main()

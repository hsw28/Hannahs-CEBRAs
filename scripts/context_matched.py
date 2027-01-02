"""MIT three-coordinate intact control, using the frozen Figure 6 inputs."""
from context_probe import (Path, sys, os, json, hashlib, np, pd, torch, network, probe,
                           save, distances, spearmanr, KNeighborsClassifier, argparse)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'figure6_neuronal_ablation/scripts'))
from train import run, labels, RATS, PARAMETERS
from types import SimpleNamespace

def compare(a,b):
    dec=KNeighborsClassifier(32,metric='cosine').fit(a['train'],labels(len(a['train'])))
    def acc(z):
        return 100*np.mean(dec.predict(z)==labels(len(z)))
    return dict(within_pct=acc(a['test']),transfer_pct=acc(a['cross']),
                geometry=spearmanr(distances(a['test']),distances(b['test']))[0])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['probe','train','report'])
    p.add_argument('--root',type=Path,default=Path.home()/'Programming/figure6_3coordinates')
    p.add_argument('--out',type=Path,default=Path.home()/'Programming/context_matched_3d')
    p.add_argument('--index',type=int,choices=range(15))
    args=p.parse_args()
    root=args.root.resolve()
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    os.chdir(out)
    os.environ['CEBRA_OUTPUT_COORDINATES']='3'
    torch.set_num_threads(1)
    m=pd.read_csv(root/'manifests/full.csv')
    sub=pd.read_csv(root/'removal_subsets/full.csv')
    m=m[m.pair.isin(sub.query("strategy=='baseline' and context=='concat'").pair)]
    results=[]; comparisons=[]; geometry=[]
    for ir,rat in enumerate(RATS):
        path=root/'results'/(rat+'.npz')
        with np.load(path) as data: d=dict(data)
        for s in ['An','B1']:
            assert d[s+'ok'].all() and np.array_equal(d[s+'ctx'][:,5:15],d[s])
            assert not np.intersect1d(d[s+'tr'],d[s+'te']).size
        for k,seed in enumerate([20001,20101,20201]):
            if args.action=='probe' and k==2: continue
            if args.action=='train' and args.index!=3*ir+k: continue
            for context in ['concat','continuous']:
                reuse=context=='concat' and k<2
                if args.action=='probe' and not reuse: continue
                fits={}; nets={}
                for s in ['An','B1']:
                    row,=m[(m.rat==rat)&(m.seed==min(seed,20101))&(m.session==s)].itertuples(index=False)
                    assert row.data_hash==hashlib.sha256(path.read_bytes()).hexdigest()
                    assert json.loads(row.ids)==list(range(1,d[s].shape[-1]+1))
                    if not reuse:
                        row=row._replace(pair=f'{rat}-{seed}-{context}',seed=seed,context=context)
                    folder=(root if reuse else out)/'models'/row.pair/s
                    if args.action=='train' and not reuse:
                        run(pd.Series(row._asdict()),SimpleNamespace(device='cuda',smoke=None),d)
                    meta=json.loads((folder/'done.json').read_text())
                    assert meta['kw']['output_dimension']==3 and meta['seed']==seed+(s=='B1')
                    assert meta['row']['context']==context and meta['row']['data_hash']==row.data_hash
                    for file in ['fit.npz','weights.pt']:
                        assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==meta[file]
                    with np.load(folder/'fit.npz') as f: fits[s]=dict(f)
                    assert np.array_equal(fits[s]['test_trials'],d[s+'te']+1)
                    assert np.array_equal(fits[s]['train_trials'],d[s+'tr']+1)
                    if args.action=='probe': nets[s]=network(folder/'weights.pt')
                assert np.array_equal(fits['An']['cross_trials'],fits['B1']['test_trials'])
                key=dict(rat=rat,run=seed)
                comparisons.append(dict(**key,context=context,**compare(fits['An'],fits['B1'])))
                if args.action=='probe':
                    ds=[]
                    for src,target,part in [('An','An','test'),('B1','B1','test'),('An','B1','cross')]:
                        res=probe(nets[src],d[target+'ctx'][d[target+'te']],fits[src]['train'],
                                  fits[src][part],dict(**key,session=src+'_'+target),5)
                        results.append(res);ds.append(res[2])
                    for cond,r in ds[0]:
                        geometry.append(dict(**key,condition=cond,rep=r,
                            rho=spearmanr(ds[0][cond,r],ds[1][cond,r])[0]))
                print(rat,seed,context,flush=True)
    if args.action=='probe':
        save(out/'probe',results)
        pd.DataFrame(geometry).to_csv(out/'probe/geometry.csv',index=False)
    if args.action=='report':
        tab=pd.DataFrame(comparisons)
        tab.to_csv(out/'matched.csv',index=False)
        delta=tab.query("context=='continuous'").set_index(['rat','run']).drop(columns='context')-tab.query("context=='concat'").set_index(['rat','run']).drop(columns='context')
        delta.groupby(level='rat').mean().to_csv(out/'continuous_minus_concat.csv')
        print(tab.groupby('context')[['within_pct','transfer_pct','geometry']].mean())
        print(delta.groupby(level='rat').mean())
if __name__=='__main__': main()

from common import *
from summarize import stat,holm
import pandas as pd,os
from scipy.spatial.distance import pdist,squareform
from scipy.stats import spearmanr
from scipy.integrate import trapezoid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
def geom(z):
    y=labels(len(z)).astype(int)-1
    c=np.array([z[y==k].mean(0) for k in range(5)],dtype=float)
    sd=c.std(0);norm=(c-c.mean(0))/np.where(sd==0,1,sd)
    dist=pdist(norm);raw=pdist(c);disp=np.linalg.norm(z-c[y],axis=1).mean()
    assert len(dist)==10
    return dist,dict(centroids=c.tolist(),normalized=norm.tolist(),distances=dist.tolist(),mean_distance=raw.mean(),minimum=raw.min(),dispersion=disp,ratio=raw.mean()/disp if disp else np.nan,distinct=len(np.unique(c,axis=0)),valid=np.isfinite(dist).sum(),phase_separation=(squareform(raw).sum(1)/4).tolist())
def correlation(a,b):
    return spearmanr(a,b)[0] if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
def matched():
    dimension=int(os.environ.get('CEBRA_OUTPUT_COORDINATES','2'))
    vals=[]
    for rat in RATS:
        base=variables(Path(os.getenv('DATA',Path.home()/'Programming/data_eyeblink')),rat)/'consistency_heldout_CSUS5'
        for i in range(20):
            for folder in ['heldout_embeddings','fit_cache','checkpoints']:
                paths=[base/folder/f'dim{dimension}_run{i:03d}_real_session{s}.npz' for s in (1,2)]
                if folder=="fit_cache":paths=[base/folder/f"dim{dimension}_run{i}_session{s}_real.npz" for s in (1,2)]
                if all(p.exists() for p in paths):
                    u,v=[geom(np.load(p)['embedding'])[0] for p in paths]
                    vals.append(dict(rat=rat,run=i,geometry=correlation(u,v),source=folder));break
    pd.DataFrame(vals).to_csv('statistics/fig3_reference.csv',index=False)
def analyze(data,out):
    metrics=['within','transfer','geometry']
    def group(d,keys):
        g=d.groupby(keys)[metrics];t=g.mean()
        return t.where(g.count().eq(g.size(),axis=0)).reset_index()
    stage=group(data,['rat','context','strategy','fraction','actual','rep'])
    animal=group(stage,['rat','context','strategy','fraction','actual'])
    animal.to_csv(out/'animals.csv',index=False)
    primary=[('top_first','random'),('top_first','activity_matched')]
    secondary=[('top_first','bottom_first'),('bottom_first','random'),('activity_first','top_first')]
    targeted=[('place','place_random'),('place','place_matched')]
    diffs=[];auc=[];early=[];places=[]
    for rat,a in animal[animal.context=='concat'].groupby('rat'):
        for m in metrics:
            scale=1 if m=='geometry' else 100
            base=a[a.strategy=='baseline'][m].item()*scale
            z=a.pivot(index='actual',columns='strategy',values=m)*scale
            for q in ['place','place_random','place_matched']:
                value=a[a.strategy==q][m].mean()*scale
                places.append(dict(rat=rat,outcome=m,strategy=q,value=value,change=value-base))
            for l,r in primary+secondary+targeted:
                if l not in z or r not in z:continue
                common=z[[l,r]].dropna()
                if (l,r) in targeted:
                    delta=common[l].mean()-common[r].mean()
                else:
                    common.loc[0]=base;common=common.sort_index()
                    stop=common.index.max()
                    area=trapezoid(common.values,common.index,axis=0)/stop if stop>0 else [np.nan]*2
                    delta=area[0]-area[1]
                    auc.append(dict(rat=rat,outcome=m,left=l,right=r,left_auc=area[0],right_auc=area[1],drop_left=base-area[0],drop_right=base-area[1],supported=json.dumps(common.index.tolist()),excluded=5-len(common)))
                    if (l,r) in primary:
                        for frac in [.1,.25]:
                            u=a[a.fraction==frac].set_index('strategy')[m]*scale
                            early.append(dict(rat=rat,outcome=m,fraction=frac,control=r,top=u.get(l),comparison=u.get(r),delta=u.get(l,np.nan)-u.get(r,np.nan)))
                diffs.append(dict(rat=rat,outcome=m,left=l,right=r,family='primary' if (l,r) in primary else 'secondary',delta=delta))
    for name,seq in [('auc',auc),('effects',diffs),('early',early),('targeted',places)]:pd.DataFrame(seq).to_csv(out/(name+'.csv'),index=False)
    if animal.rat.nunique()==5:
        tests=[]
        for (family,m,l,r),s in pd.DataFrame(diffs).groupby(['family','outcome','left','right']):
            assert s.rat.is_unique
            tests.append(dict(family=family,outcome=m,left=l,right=r,**stat(s.delta)))
        t=pd.DataFrame(tests)
        assert sum(t.family=='primary')==6
        t['holm']=t.groupby('family').p.transform(holm);t.to_csv(out/'tests.csv',index=False)
def evaluate(scope):
    test=scope=='smoke'
    out=Path('results')/scope;out.mkdir(exist_ok=True)
    sub=pd.read_csv('removal_subsets/'+('pilot' if test else scope)+'.csv')
    if test:sub=sub[(sub.fraction==0)&(sub.seed==20001)]
    scores=[];qc=[];prov=[]
    for key,s in sub.groupby('pair'):
        models={};ds=[]
        for session in ['An','B1']:
            d=Path('smoke' if test else 'models')/key/session
            meta=json.loads((d/'done.json').read_text())
            assert meta['row']['pair']==key and meta['row']['session']==session
            assert hashlib.sha256((d/'fit.npz').read_bytes()).hexdigest()==meta['fit.npz']
            with np.load(d/'fit.npz') as a:fit=models[session]=dict(a)
            assert not set(fit['train_trials'])&set(fit['test_trials'])
            v,info=geom(fit['test']);ds.append(v)
            qc.append(dict(pair=key,session=session,**info))
            prov.append(dict(pair=key,session=session,elapsed=meta['elapsed'],loss=fit['loss'][-1],peak=meta['peak'],version=meta['cebra']))
        a,b=models.values()
        assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['cross_trials'],b['test_trials'])
        dec=KNeighborsClassifier(n_neighbors=32,metric='cosine').fit(a['train'],labels(len(a['train'])))
        row=dict(pair=key,geometry=correlation(*ds))
        row['undefined']=not np.isfinite(row['geometry'])
        for name,x in [('within',a['test']),('transfer',a['cross'])]:
            cm=confusion_matrix(labels(len(x)),dec.predict(x),labels=np.arange(1,6))
            recall=cm.diagonal()/cm.sum(1)
            row.update({name:recall.mean(),name+'_recall':json.dumps(recall.tolist()),name+'_matrix':json.dumps(cm.tolist())})
        scores.append(row)
    data=sub.merge(pd.DataFrame(scores),validate='many_to_one')
    data.to_csv(out/'scores.csv',index=False)
    pd.DataFrame(qc).to_csv(out/'geometry.csv',index=False)
    pd.DataFrame(prov).to_csv(out/'provenance.csv',index=False)
    if not test:analyze(data,out)
if __name__=='__main__':
    if sys.argv[1]=='reference':matched()
    else:evaluate(sys.argv[1])

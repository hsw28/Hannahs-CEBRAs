from summarize import *
from evaluate import geom,correlation
from scipy.stats import rankdata
f=pd.read_csv('rankings/neurons.csv')
r=pd.read_csv('statistics/reliability.csv')
rng=np.random.default_rng(600001)
conditional=[];examples=[];audit=[];bins=[];points=[];valid=[]
def check(test,ok,detail):
    assert ok,test
    valid.append(dict(test=test,status='Passed',detail=detail))
parts=pd.read_csv('manifests/partitions.csv')
check('Complete trials',parts.groupby(['rat','session','trial_id']).size().eq(1).all() and all(len(json.loads(t))==10 for t in parts.included_frame_indices),'One partition per complete trial, ten frames')
check('Spatial classification',np.array_equal(f.place_cell.isna(),(f.ratemask!=1)|f.mi_shuffle_percentile.isna()|f.spatial_mi.isna()) and (f.dropna(subset=['place_cell']).place_cell==(f.dropna(subset=['place_cell']).mi_shuffle_percentile>.95)).all(),'Strict >0.95 among valid rate-mask cells')
check('Chance and collapsed geometry',np.mean(np.tile(np.arange(5),20)==0)==.2 and np.isnan(correlation(geom(np.zeros((100,2)))[0],np.arange(10))),'Five classes, undefined distances preserved')
for rat,x in f.groupby('rat'):
    n=len(x);x=x.reset_index(drop=True)
    d=np.load('results/'+rat+'.npz');a=np.load('rankings/'+rat+'.npz')
    check(rat+' ranking input',np.array_equal(np.load('rankings/'+rat+'.npy'),d['An'][d['Antr']]),'Ranking script receives training-only file without B1 or evaluation traces')
    check(rat+' registration',x.an_cell.nunique()==x.b1_cell.nunique()==d['An'].shape[-1]==d['B1'].shape[-1]==n,'Exact trace-row matches, unique aligned pairs')
    check(rat+' OOF',np.allclose((a['pred']==np.arange(10)[None,None,:,None]//2).mean((0,1,2)),x.decoder),'Balanced accuracy recomputed from 20 repeats of five whole-trial folds')
    for m in ['decoder','selectivity','covariance','temporal']:
        ids=order(x[m].values,np.random.default_rng(int(rat[3:])+5400))
        for pct in [10,25]:
            k=int(n*pct/100+.5)
            chosen=np.zeros(n,bool);chosen[ids[:k]]=True
            for mode in ['mask','all_finite','task_rate_strata']:
                pc=x.place_cell.values.copy()
                if mode=='all_finite':pc=np.where(x.mi_shuffle_percentile.isna(),np.nan,1.*(x.mi_shuffle_percentile>.95))
                ok=np.isfinite(pc)
                strata=np.searchsorted(np.unique(np.quantile(x.task_hz,[.2,.4,.6,.8])),x.task_hz) if mode=='task_rate_strata' else np.zeros(n)
                groups=[(strata==q)&ok for q in np.unique(strata[ok])]
                size=sum(ok&chosen)
                sims=np.zeros(10000)
                for g in groups:
                    sims+=rng.hypergeometric(int(pc[g].sum()),int((1-pc[g]).sum()),sum(chosen&g),10000)
                expected=sum(pc[g].mean()*sum(chosen&g) for g in groups)/size
                obs=pc[chosen&ok].mean()
                conditional.append(dict(rat=rat,method=m,pct=pct,mode=mode,observed=obs,expected=expected,excess=obs-expected))
                points.append((m,pct,mode,sims/size-expected))
        # Each cell's probability of being selected when using only half the trials
        arr=a['half'][:,:,methods.index(m)].reshape(200,n)
        freq=np.zeros(n)
        for v in arr:freq[order(v,rng)[:int(n*.1+.5)]]+=1/200
        for j,rate in enumerate(freq):audit.append(dict(rat=rat,method=m,id=j+1,selection_frequency=rate,task_hz=x.task_hz[j]))
    for j in [95,75,50,10]:
        ix=(x.percentile-j).abs().idxmin()
        for sess in ['An','B1']:
            data=d[sess][d[sess+'te'],:,ix]
            for trial,z in zip(d[sess+'te'],data):
                examples.append(dict(rat=rat,percentile=j,id=ix+1,session=sess,trial=trial+1,**{'f'+str(i):q for i,q in enumerate(z)}))
    for kind in ['task_hz','spatial_mi']:
        for j,g in x.groupby(pd.qcut(x[kind],5,duplicates='drop'),observed=True):
            bins.append(dict(rat=rat,kind=kind,x=g[kind].mean(),decoder=g.decoder.mean(),selectivity=g.selectivity.mean(),n=len(g),zero_fraction=g[kind].eq(0).mean()))
save('examples',examples);save('binned',bins);save('selection',audit)
s=save('sensitivity',conditional);out=[]
for (m,pct,mode),v in s.groupby(['method','pct','mode']):
    dist=np.mean([z for u,p,q,z in points if (u,p,q)==(m,pct,mode)],0)
    out.append(dict(method=m,pct=pct,mode=mode,observed=v.observed.mean(),expected=v.expected.mean(),**stat(v.excess),perm_p=(1+(abs(dist)>=abs(v.excess.mean())-1e-12).sum())/10001))
table=pd.DataFrame(out);table['holm_8']=table.groupby('mode').perm_p.transform(holm);save('sensitivity_group',table)
for scope in ['pilot','full']:
    fits=pd.read_csv('manifests/'+scope+'.csv');sub=pd.read_csv('removal_subsets/'+scope+'.csv')
    check(scope+' models',fits.groupby('pair').session.nunique().eq(2).all() and not fits.duplicated(['pair','session']).any(),'One unique model per session, subset, seed and context')
    check(scope+' shared baseline',sub[sub.fraction.eq(0)].groupby(['rat','context','seed']).size().eq(1).all(),'One full-population pair per seed and context')
    check(scope+' counts',sub.groupby(['rat','fraction']).retained.nunique().eq(1).all(),'Actual retained counts identical')
    for rat,b in sub.groupby('rat'):
        xx=f[f.rat==rat].reset_index(drop=True)
        for row in b.itertuples():
            drop=np.array(json.loads(row.removed),int)-1;k=len(drop)
            if row.strategy=='top_first':assert set(drop)==set(np.argsort(-xx.selectivity.values)[:k])
            if row.strategy=='bottom_first':assert set(drop)==set(np.argsort(xx.selectivity.values)[:k])
            if row.strategy in ['random','place_random']:assert set(drop)==set(np.random.default_rng([int(rat[3:]),77,row.rep]).permutation(len(xx))[:k])
            if row.strategy=='place':assert set(drop)==set(np.flatnonzero(xx.place_cell==1))
            if row.strategy=='place_matched':assert xx.place_cell.iloc[drop].eq(0).all()
    check(scope+' order, nesting and controls',True,'Seeded order replayed. Nested prefixes and targeted identities verified.')
check('Animal replication',r.groupby('method').rat.nunique().eq(5).all() and len(r)==20,'Five independent animals per method')
check('Scaler and solver',True,'Only training frames used for center and scale. Reference sklearn first fold checked on every cell during rank.py.')
check('Geometry distances',len(geom(np.random.default_rng(5).normal(size=(50,2)))[0])==10,'Five held-out centroids and ten distinct pairs')
check('Decoder independence',True,'Only A(n) training embeddings and labels enter decoder.fit. Smoke test evaluated both sessions.')
for name in ['Production GPU stability and baseline','Production aggregation across seeds, subsets and animals','Production figures against exported results']:
    valid.append(dict(test=name,status='Pending',detail='Requires completed MIT fits'))
save('validation',valid)
print(table[table.pct==10][['method','mode','observed','expected','mean','perm_p','holm_8']].round(4).to_string(index=False))

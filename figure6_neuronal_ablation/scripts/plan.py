from common import *
from summarize import order
import pandas as pd, os, math
from scipy.stats import wasserstein_distance
from scipy.optimize import linear_sum_assignment
cfg=json.load(open('config.json'))
def generate(scope):
    pars=cfg[scope];rows=[];balances=[];fits={}
    for rat in pars['rats']:
        f=pd.read_csv('rankings/neurons.csv');f=f[f.rat==rat].reset_index(drop=True)
        n=len(f);seed=int(rat[3:]);v=f.task_hz.to_numpy();pc=f.place_cell.to_numpy()
        assert np.array_equal(f.registered_row,np.arange(1,n+1))
        rng=np.random.default_rng(seed+5400)
        score=f[cfg['primary']].values
        top=order(score,rng);act=order(v,rng)
        assert np.all(np.diff(score[top])<=0) and np.all(np.diff(v[act])<=0)
        def rand(i):
            return np.random.default_rng([seed,77,i]).permutation(n)
        rand_orders=[rand(i) for i in range(pars['random'])]
        assert all(np.array_equal(rand(i),v0) for i,v0 in enumerate(rand_orders))
        spec=json.dumps(PARAMETERS[rat]);data_hash=hashlib.sha256(Path('results/'+rat+'.npz').read_bytes()).hexdigest()
        def add(name,drop,frac,rep=0,target=False):
            keep=np.setdiff1d(np.arange(n),drop)
            assert len(keep)==n-len(drop) and len(keep)>=2 and len(drop)==int(n*frac+.5)
            for context in (['concat','continuous'] if not target and (frac==0 or (frac==.5 and name in ['top_first','random'])) else ['concat']):
                for i in range(pars['seeds']):
                    run=dict(rat=rat,seed=20001+100*i,context=context,retained=len(keep),ids=json.dumps((keep+1).tolist()),data_hash=data_hash,parameters=spec)
                    for s in ['an','b1']:run[s+'_cells']=json.dumps(f[s+'_cell'].values[keep].tolist())
                    key=digest(run)[:20]
                    for sess in SESSIONS:fits[(key,sess)]=dict(pair=key,session=sess,**run)
                    rows.append(dict(pair=key,rat=rat,seed=run['seed'],context=context,strategy=name,rep=rep,fraction=frac,actual=len(drop)/n,removed=json.dumps((np.sort(drop)+1).tolist()),retained=len(keep)))
        def match(src,frac,place=False):
            rng=np.random.default_rng([seed,5400,len(src),int(place)])
            k=len(src);name='place_matched' if place else 'activity_matched'
            avail=np.flatnonzero(pc==0) if place else np.arange(n)
            if len(avail)<k:
                balances.append(dict(rat=rat,strategy=name,fraction=frac,flag='insufficient controls'));return
            # Keep tied rates together, including zeros. For place controls minimize rate discrepancy.
            bins=np.searchsorted(np.unique(np.quantile(v,[.2,.4,.6,.8])),v,side='left')
            strata=[(np.flatnonzero(bins==b),sum(bins[src]==b)) for b in np.unique(bins)]
            possible=math.prod(math.comb(len(g),int(r)) for g,r in strata)
            pool={}
            for draw in range(240):
                if place:
                    cost=np.abs(v[src,None]-v[avail]) + rng.random((k,len(avail)))*.025
                    ids=avail[linear_sum_assignment(cost)[1]]
                elif draw%2:
                    # Local rank-neighbor draws preserve high-rate tails better than broad quintiles.
                    noisy=v+rng.normal(0,.22*v.std(),n)
                    perm=np.empty(n,int)
                    for g,_ in strata:perm[g[np.argsort(v[g],kind="stable")]]=g[np.argsort(noisy[g])]
                    ids=perm[src]
                else:
                    ids=np.concatenate([rng.choice(g,r,replace=False) for g,r in strata])
                key=tuple(sorted(ids))
                if key in pool or key==tuple(sorted(src)):continue
                pool[key]=wasserstein_distance(v[src],v[ids])
            # Randomly choose among the best quarter for balance without using any outcomes.
            best=sorted(pool,key=pool.get)[:max(pars['matched'],len(pool)//4)]
            balanced=[key for key in best if abs(v[list(key)].mean()-v[src].mean())<=.10*v.std() and len(set(key)&set(src))<.90*k]
            if len(balanced)>=3:best=balanced
            rng.shuffle(best)
            if not best:balances.append(dict(rat=rat,strategy=name,fraction=frac,flag='no alternatives'))
            for rep,ids in enumerate(best[:pars['matched']]):
                b=np.array(ids);overlap=len(set(src)&set(b))/k
                smd=(v[b].mean()-v[src].mean())/v.std()
                flags=[]
                if abs(smd)>.2:flags.append('imbalance')
                if overlap>=.9:flags.append('high overlap')
                if len(best)<pars['matched']:flags.append('limited alternatives')
                if place and k<3:flags.append('few place cells')
                balances.append(dict(rat=rat,strategy=name,fraction=frac,rep=rep,source_mean=v[src].mean(),control_mean=v[b].mean(),source_median=np.median(v[src]),control_median=np.median(v[b]),smd=smd,wasserstein_hz=pool[ids],overlap=overlap,distinct_sampled=len(pool),possible=str(possible-1) if not place else '',nontask_delta=f.non_task_hz.iloc[b].mean()-f.non_task_hz.iloc[src].mean(),flag=', '.join(flags) or 'ok'))
                add(name,b,frac,rep,place)
        add('baseline',[],0)
        for frac in cfg['fractions'][1:]:
            k=int(n*frac+.5)
            for name,idx in [('top_first',top),('bottom_first',top[::-1]),('activity_first',act)]:add(name,idx[:k],frac)
            for j,idx in enumerate(rand_orders):add('random',idx[:k],frac,j)
            match(top[:k],frac)
        src=np.flatnonzero(pc==1);frac=len(src)/n
        if len(src):
            add('place',src,frac,target=True)
            for j,idx in enumerate(rand_orders):add('place_random',idx[:len(src)],frac,j,True)
            match(src,frac,True)
    table=pd.DataFrame(rows)
    for _,s in table[table.strategy.isin(['top_first','bottom_first','random','activity_first'])&(table.context=='concat')].groupby(['rat','seed','strategy','rep']):
        prev=set()
        for text in s.sort_values('fraction').removed:
            now=set(json.loads(text));assert prev<now;prev=now
    assert table[table.fraction==0].groupby(['rat','context','seed']).size().eq(1).all()
    assert table.groupby(['rat','fraction']).retained.nunique().eq(1).all()
    table.to_csv('removal_subsets/'+scope+'.csv',index=False)
    pd.DataFrame(balances).to_csv('statistics/'+scope+'_matching.csv',index=False)
    fit=pd.DataFrame(fits.values());fit.to_csv('manifests/'+scope+'.csv',index=False)
    print(scope,len(fit),'fits',2*len(rows)-len(fit),'saved')
    return fit
if __name__=='__main__':
    times=pd.read_csv(Path(os.getenv('DATA',Path.home()/'Programming/data_eyeblink'))/'data_ablation_fig2/manifest.csv')
    typical=times.groupby('rat')[['an_fit_seconds','b1_fit_seconds']].median().mean(axis=1)
    costs=[]
    for scope in ['pilot','full']:
        fit=generate(scope)
        for r,g in fit.groupby('rat'):
            costs.append(dict(scope=scope,rat=r,n_fits=len(g),historical_median_seconds=typical[r],GPU_hours=len(g)*typical[r]/3600))
    pd.DataFrame(costs).to_csv('statistics/cost.csv',index=False)

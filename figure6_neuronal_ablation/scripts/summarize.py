import os,h5py,json
import pandas as pd,numpy as np
from scipy.stats import spearmanr,rankdata,t
from common import RATS,Path
from itertools import combinations
methods=['decoder','temporal','selectivity','covariance']
rates=['task_hz','non_task_hz','running_nontask_event_rate','active_trial_fraction','spatial_mi','mi_shuffle_percentile']
def stat(x):
    v=np.array(x);v=v[np.isfinite(v)];n=len(v)
    mu=v.mean() if n else np.nan
    sd=v.std(ddof=1) if n>1 else np.nan
    se=sd/np.sqrt(n);ci=t.ppf(.975,n-1)*se if n>1 else np.nan
    ts=mu/se if se>0 else np.nan
    return dict(n=n,mean=mu,sd=sd,sem=se,lo=mu-ci,hi=mu+ci,t=ts,df=n-1,p=2*t.sf(abs(ts),n-1))
def holm(p):
    p=np.array(p);i=np.argsort(p);out=p.copy()
    out[i]=np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(i),0,-1)))
    return out
def order(v,rng):
    return np.lexsort((rng.random(len(v)),-np.nan_to_num(v)))
def rho(a,b):
    v=np.isfinite(a)&np.isfinite(b)
    if sum(v)<3 or np.ptp(np.array(a)[v])==0 or np.ptp(np.array(b)[v])==0:return np.nan
    return spearmanr(np.array(a)[v],np.array(b)[v])[0]
def ties(v):
    return pd.Series(v).duplicated(False).mean()
def epoch(f,rat,day):
    # Secondary, full-day companion gate. No use in ranking.
    g=h[rat];e=g['Ca_peaks']['CA_peaks_'+day][:].T[f.an_cell.values-1]
    cs=g['CS_times']['CS_'+day][:].ravel()
    mod=g['mod']['mod_'+day][:].ravel()[f.an_cell.values-1]
    def count(a,b):
        return ((e>=a)&(e<b)&(e>0)).sum(1)
    rate=(count(cs.min()-60,cs.max()+60)-sum(count(z,z+6) for z in cs))/(np.ptp(cs)+120-6*len(cs))
    z=[]
    for u,v in [(0,.25),(.25,.75),(.75,.85),(.85,2)]:
        lam=rate*len(cs)*(v-u)
        z.append((sum(count(s+u,s+v) for s in cs)-lam)/np.sqrt(np.where(lam>0,lam,np.nan)))
    z=abs(np.array(z).T);mx=z.max(1)
    ok=(f.ratemask==1)&np.isfinite(mod)&(rate>0)
    f['task_modulated']=np.where(np.isfinite(mod),1.*(mod<=.05),np.nan)
    for j,name in enumerate(epoch_names[:4]):
        f[name]=np.where(ok,((mod<=.05)&(mx>0)&((z[:,j]>=np.maximum(1,.5*mx))|(z.argmax(1)==j))).astype(int),np.nan)
    f['multiple']=np.where(ok,(f[epoch_names[:4]].sum(1)>1)*1.,np.nan)
def save(name,rows):
    d=pd.DataFrame(rows);d.to_csv('statistics/'+name+'.csv',index=False);return d
if __name__=='__main__':
 h=h5py.File(Path(os.getenv('DATA',Path.home()/'Programming/data_eyeblink'))/'tebc_paper_data3.mat')
 epoch_names=['CS','trace','US','post','multiple']
 features=pd.read_csv('results/features.csv')
 cells=[];rel=[];agree=[];assoc=[];enrich=[];nulls={};place=[];summary=[];randoms={};sparse=[]
 for rat in RATS:
    seed=int(rat[3:]);rng=np.random.default_rng(63000+seed)
    f=features[features.rat==rat].copy().reset_index(drop=True);n=len(f)
    epoch(f,rat,f.day[0]);a=np.load('rankings/'+rat+'.npz');x=np.load('rankings/'+rat+'.npy')
    assert np.allclose(f.task_hz,f.event_rate_check,atol=.002)
    assert np.array_equal(np.sort(a['orders'],axis=1),np.tile(np.arange(len(x)),(100,1)))
    for j,name in enumerate(methods):f[name]=a['scores'][j]
    f['importance_above_chance']=f.decoder-.2
    f['percentile']=100*(rankdata(f.decoder)-1)/(n-1)
    for k in ['temporal_median','valid','observed','null_mean','null_sd','p','z']:f[k]=a[k]
    f['undefined_fraction']=1-f.valid
    f['preferred_task_epoch']=a['profile'].reshape(5,2,n).mean(1).argmax(0)+1
    f['trace_unique']=[len(np.unique(v)) for v in x.T];f['constant']=f.trace_unique==1
    f.loc[f.constant,'preferred_task_epoch']=np.nan
    f['trace_nonzero']=(x!=0).sum((0,1));f['shuffled']=a['sham'].mean(0)
    f['active_trials']=np.rint(f.active_trial_fraction*len(x)).astype(int)
    for j,z in enumerate(a['profile']):f['frame_'+str(j+1)]=z
    sparse.append(dict(rat=rat,constant=f.constant.sum(),no_events=(f.event_count==0).mean(),under5=(f.event_count<5).mean(),exact_chance=f.decoder.eq(.2).mean(),below=f.decoder.lt(.2).mean(),mean=f.decoder.mean(),median=f.decoder.median(),q10=f.decoder.quantile(.1),q90=f.decoder.quantile(.9),shuffled=f.shuffled.mean()))
    cells.append(f)
    for left,right in combinations(methods+['permutation_importance']+rates,2):
        agree.append(dict(rat=rat,left=left,right=right,rho=rho(f[left],f[right])))
    for m in methods:
        v=f[m]
        good=f[[m,'spatial_mi','task_hz','non_task_hz']].dropna().rank().values
        design=np.c_[np.ones(len(good)),good[:,2:]]
        resid=good[:,:2]-design@np.linalg.lstsq(design,good[:,:2],rcond=None)[0]
        assoc.append(dict(rat=rat,method=m,**{k:rho(v,f[k]) for k in rates},rate_collinearity=rho(f.task_hz,f.non_task_hz),partial_MI=np.corrcoef(resid.T)[0,1]))
        for stratum in [0,1]:
            sub=f[f.place_cell==stratum]
            for col in ([m,'percentile'] if m=='decoder' else [m]):
                place.append(dict(rat=rat,metric=col,place=stratum,n=sub[col].count(),mean=sub[col].mean(),median=sub[col].median()))
        ind=order(v,np.random.default_rng(5400+seed))
        for side in ['top10','top25','bottom10','bottom25']:
            k=int(n*int(side[-2:])/100+.5)
            ids=ind[:k] if side.startswith('top') else ind[-k:]
            for col in ['place_cell','task_modulated']+epoch_names:
                total=f[col].count();pos=int(f[col].sum());base=pos/total if total else np.nan
                size=f.loc[ids,col].count();obs=int(f.loc[ids,col].sum())
                frac=obs/size if size else np.nan
                # Hypergeometric intersection exactly samples within-rat label permutations.
                dist=rng.hypergeometric(pos,total-pos,size,10000)/size-base if size else np.full(10000,np.nan)
                nulls.setdefault((m,side,col),[]).append(dist)
                enrich.append(dict(rat=rat,method=m,subset=side,feature=col,selected=k,observed=obs,known=size,positive=pos,total=total,fraction=frac,baseline=base,ratio=frac/base if base>0 else np.nan,difference=frac-base,p=(1+(abs(dist)>=abs(frac-base)-1e-12).sum())/10001 if size else np.nan))
    for frac in [.1,.25]:
        k=int(frac*n+.5);randoms[rat+str(frac)]=rng.hypergeometric(k,n-k,k,10000)/k
    for i,(halves,held) in enumerate(zip(a['half'],a['general'])):
        for j,m in enumerate(methods):
            v,w=halves[:,j];u,b=[order(z,rng) for z in (v,w)]
            row=dict(rat=rat,split=i,method=m,rho=rho(v,w),tie_half=(ties(v)+ties(w))/2,undefined_half=(np.isnan(v).mean()+np.isnan(w).mean())/2)
            for pct in [10,25]:
                k=int(n*pct/100+.5)
                for side,s in [('top',slice(0,k)),('bottom',slice(-k,None))]:
                    z=len(set(u[s])&set(b[s]));lab=side+str(pct)
                    row.update({lab:z/k,lab+'_jaccard':z/(2*k-z),lab+'_expected':k/n,lab+'_ratio':z*n/k**2,lab+'_k':k})
            k=int(.1*n+.5);mid=(n-k)//2
            for label,s in [('high',slice(k)),('middle',slice(mid,mid+k)),('low',slice(-k,None))]:
                row[label]=(held[0,u[s]].mean()+held[1,b[s]].mean())/2
            rel.append(row)
    for j,m in enumerate(methods):
        v=f[m].values;v1=a['half'][:,:,j]
        for pct in [10,25]:
            k=int(n*pct/100+.5);ref=order(v,np.random.default_rng(5400+seed))[:k]
            sensitivity=np.mean([len(set(ref)&set(order(v,rng)[:k]))/k for _ in range(200)])
            summary.append(dict(rat=rat,method=m,pct=pct,retained=sensitivity,tied=ties(v),undefined=np.isnan(v).mean(),activity=rho(v,f.task_hz)))
 np.savez_compressed('statistics/random_nulls.npz',**randoms)
 pd.concat(cells).to_csv('rankings/neurons.csv',index=False)
 diag=save('distribution',sparse);save('agreement',agree);ac=save('activity',assoc);pl=save('place',place);en=save('enrichment',enrich)
 full=save('tie_sensitivity',summary)
 r=save('splits',rel).groupby(['rat','method'],as_index=False).mean(numeric_only=True).drop(columns='split')
 r=r.merge(full[full.pct==10].drop(columns=['pct','retained']))
 save('reliability',r)
 rows=[]
 for m,s in r.groupby('method'):
    for k in s.columns[2:]:
        rows.append(dict(method=m,metric=k,**stat(s[k])))
 save('reliability_group',rows)
 rows=[]
 for (m,side,col),vs in nulls.items():
    sub=en[(en.method==m)&(en.subset==side)&(en.feature==col)]
    delta=sub.difference.mean();dist=np.nanmean(vs,0)
    rows.append(dict(method=m,subset=side,feature=col,difference=delta,n=sub.difference.count(),p=(1+(abs(dist)>=abs(delta)-1e-12).sum())/10001 if np.isfinite(delta) else np.nan))
 e=pd.DataFrame(rows);e['holm']=e.groupby(['feature','method']).p.transform(holm);save('enrichment_group',e)
 rows=[]
 for col in ['mean','median']:
    for m,s in pl.groupby('metric'):
        t0=s.pivot(index='rat',columns='place',values=col)
        rows.append(dict(metric=m,summary=col,**stat(t0[1]-t0[0])))
 pc=pd.DataFrame(rows);pc['holm']=holm(pc.p);save('place_tests',pc)
 rows=[]
 for m,s in ac.groupby('method'):
    for col in ac.columns[2:]:
        zz=np.arctanh(s[col].clip(-.999999,.999999))
        rows.append(dict(method=m,metric=col,fisher_r=np.tanh(zz.mean()),**stat(zz)))
 save('activity_group',rows)
 print(r.groupby('method')[['rho','top10','top25','activity','tied','high','middle','low']].mean().to_string())

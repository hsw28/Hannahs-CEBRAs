from pathlib import Path
import ctypes,sys
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import RATS
lib=ctypes.CDLL(str(Path(__file__).with_name('logit.so')))
ptr=ctypes.c_void_p
lib.predict.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ctypes.c_int,ptr]
def fit(a,b,check=False):
    z,y=[np.ascontiguousarray(v.reshape(-1,v.shape[-1]).T,dtype=float) for v in (a,b)]
    result=np.zeros_like(y,dtype='uint8')
    if lib.predict(z.ctypes.data,z.shape[1],y.ctypes.data,y.shape[1],len(y),result.ctypes.data):
        raise RuntimeError('Newton fit failed to converge')
    if check:
        for j in range(len(z)):
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',max_iter=2000,tol=1e-10,random_state=12))
            clf.fit(z[j,:,None],np.arange(z.shape[1])%10//2)
            pred=clf.predict(y[j,:,None])
            if np.any(pred!=result[j]):
                proba=clf.predict_proba(y[j,:,None])
                assert np.max(proba.max(1)-proba[np.arange(len(pred)),result[j]])<1e-5
    return result.T.reshape(len(b),10,-1)
def accuracy(p):
    return (p==np.arange(10)[None,:,None]//2).mean(axis=(0,1))
def cv(x,reps,rng,validate=False):
    preds=[];folds=[]
    for r in range(reps):
        p=np.zeros_like(x,dtype='uint8');fold=np.zeros(len(x),int)
        for j,(a,b) in enumerate(KFold(5,shuffle=True,random_state=rng.integers(2**31)).split(x)):
            assert not set(a)&set(b)
            p[b]=fit(x[a],x[b],validate and r==0 and j==0);fold[b]=j
        preds.append(p);folds.append(fold)
    return np.array([accuracy(p) for p in preds]),np.array(preds),np.array(folds)
def metrics(x,rng,full=False):
    n,_,c=x.shape
    oof,pred,fold=cv(x,20 if full else 1,rng,full)
    # Pearson correlations of centered 10-frame profiles
    profiles=x-x.mean(1,keepdims=True)
    w=np.zeros((200,n))
    for r in w:r[rng.permutation(n)[:n//2]]=1
    a,b=[(v@profiles.reshape(n,-1)).reshape(-1,10,c)/v.sum(1)[:,None,None] for v in (w,1-w)]
    cov=(a*b).mean(1)
    den=np.sqrt((a*a).mean(1)*(b*b).mean(1))
    cor=np.divide(cov,den,out=np.full_like(den,np.nan),where=den>1e-24)
    valid=np.isfinite(cor).mean(0)
    temporal=np.tanh(np.nanmean(np.arctanh(cor.clip(-1+1e-7,1-1e-7)),0))
    # Exact null-adjusted eta squared via trial-specific random shifts.
    # Columns are shifted phase-pair means. A common schedule pairs the cells.
    z=x-x.mean((0,1))
    var=(z*z).mean((0,1))
    pair=(z+np.roll(z,-1,axis=1))/2
    def eta(u):
        return (u*u).mean(-2)/np.where(var>0,var,1)
    obs=eta(pair[:,::2].mean(0))
    shifts=rng.integers(10,size=(1000,n))
    null=np.zeros((1000,c))
    for j in range(0,10,2):
        avg=sum(pair[t,(shifts[:,t]+j)%10] for t in range(n))/n
        null+=avg**2/5/np.where(var>0,var,1)
    adj=obs-null.mean(0);sd=null.std(0)
    scores=np.array([oof.mean(0).round(12),temporal,adj,cov.mean(0)])
    if not full:return scores
    return dict(scores=scores,profile=x.mean(0),temporal_median=np.nanmedian(cor,0),valid=valid,observed=obs,null_mean=null.mean(0),null_sd=sd,z=np.divide(adj,sd,out=np.full_like(sd,np.nan),where=sd>1e-15),p=(1+(null>=obs-1e-14).sum(0))/1001,oof=oof,pred=pred,fold=fold)
def process(rat):
    rng=np.random.default_rng(int(rat[3:])+6000)
    x=np.load('rankings/'+rat+'.npy').astype(float)
    if not np.isfinite(x).all(): raise ValueError('Missing input: '+rat)
    full=metrics(x,rng,True)
    splits=[];vals=[];general=[];sham=[]
    for i in range(100):
        order=rng.permutation(len(x));splits.append(order)
        a,b=np.array_split(x[order],2)
        vals.append([metrics(v,rng) for v in [a,b]])
        general.append([accuracy(fit(a,b)),accuracy(fit(b,a))])
        shifts=rng.integers(10,size=(len(x),1))
        fake=x[np.arange(len(x))[:,None],(np.arange(10)+shifts)%10]
        sham.append(cv(fake,1,rng)[0][0])
        if i%20==0:print(rat,i,flush=True)
    np.savez_compressed('rankings/'+rat+'.npz',**full,orders=splits,half=vals,general=general,sham=sham)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:list(pool.map(process,sorted(RATS,key=lambda r:-np.load('rankings/'+r+'.npy').shape[2])))

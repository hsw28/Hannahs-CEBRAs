"""Sensitivity to coarser half-sample CV scores. Reuse the exact disjoint halves."""
from rank import cv
from summarize import *
def run(rat):
    x=np.load('rankings/'+rat+'.npy').astype(float);n=x.shape[-1]
    rng=np.random.default_rng(70000+int(rat[3:]));out=[]
    for i,idx in enumerate(np.load('rankings/'+rat+'.npz')['orders']):
        vals=[cv(v,5,rng)[0].mean(0).round(12) for v in np.array_split(x[idx],2)]
        a,b=[order(v,rng) for v in vals]
        row=dict(rat=rat,repeat=i,rho=rho(*vals),tied=np.mean(list(map(ties,vals))))
        for pct in [10,25]:
            k=int(pct*n/100+.5)
            row['top'+str(pct)]=len(set(a[:k])&set(b[:k]))/k
        out.append(row)
    print(rat,flush=True);return out
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:rows=sum(pool.map(run,['rat0314','rat0816','rat0222','rat0313','rat0307']),[])
    s=save('repeat_sensitivity',rows)
    print(s.groupby('rat').mean().to_string())

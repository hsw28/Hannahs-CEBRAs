"""Within-session non-task donors for frozen offset10 inference."""
import numpy as np
from scipy.spatial.distance import cdist

def pool(raw, labels):
    # Exclude task frames and a 40-frame buffer on either side, including partial trials.
    labels=np.asarray(labels).ravel()
    assert len(labels)==len(raw)
    bad=(labels!=0)|~np.isfinite(raw).all(1)
    ok=np.convolve(bad.astype(int),np.ones(85,int),'valid')==0
    starts=np.flatnonzero(ok)+40
    if len(starts)<20: raise ValueError('Insufficient buffered non-task segments')
    return raw,starts

def controls(w,foreign,pool_data,reps,score,key,audit):
    raw,starts=pool_data
    rng=np.random.default_rng(816)
    # One donor per target trial and side, shared across all overlapping windows.
    trials=w.reshape(-1,10,10,w.shape[-1])
    n=len(trials)
    variants={mode:[w.copy() for _ in range(reps)] for mode in
              ('random_non_task','matched_non_task','low_jump_non_task')}
    for past in [True,False]:
        ids=np.arange(1,n) if past else np.arange(n-1)
        edge=trials[ids,0 if past else 9,5]
        neighbor=trials[ids,0 if past else 9,4 if past else 6]
        target=np.linalg.norm(edge-neighbor,axis=1)
        candidates=starts+4 if past else starts
        dist=cdist(edge,raw[candidates])
        count=min(20,len(starts))
        for mode,arrays in variants.items():
            if mode=='random_non_task':
                indices=rng.integers(len(starts),size=(reps,len(ids)))
            else:
                loss=dist if mode=='low_jump_non_task' else abs(dist-target[:,None])
                best=np.argpartition(loss,count-1,axis=1)[:,:count]
                indices=best[np.arange(len(ids)),rng.integers(count,size=(reps,len(ids)))]
            for r,(a,ix) in enumerate(zip(arrays,indices)):
                anchors=candidates[ix]
                for p,trial in enumerate(ids):
                    rows=slice(10*trial,10*trial+10)
                    u,v=np.where(foreign[rows])
                    rel=u+v-5
                    keep=rel<0 if past else rel>=10
                    a[10*trial+u[keep],v[keep]]=raw[anchors[p]+rel[keep]+(1 if past else -10)]
                    audit.append(dict(**key,condition=mode,rep=r,trial_order=trial,
                        side='past' if past else 'future',donor_frame=int(anchors[p]),
                        original_jump=target[p],replacement_jump=dist[p,ix[p]]))
    for mode,arrays in variants.items():
        for r,a in enumerate(arrays):
            assert np.array_equal(a[~foreign],w[~foreign])
            score(mode,r,a)

def jump_summary(audit,out):
    import pandas as pd
    d=pd.DataFrame(audit)
    d.to_csv(out/'jumps.csv',index=False)
    d['abs_error']=(d.original_jump-d.replacement_jump).abs()
    g=d.groupby(['rat','session','condition','side'])[['original_jump','replacement_jump','abs_error']].mean()
    g['relative_mae']=g.abs_error/g.original_jump
    g.to_csv(out/'jump_match.csv')
    print(g.groupby(['session','condition']).relative_mae.mean().round(3))

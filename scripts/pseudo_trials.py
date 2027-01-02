"""Frozen CSUS5 decoding on paired rearranged and uninterrupted non-task windows."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import KNeighborsClassifier
from context_probe import network, recover_trial_order, load_cpu_model
from cond_consistency_across_rats_heldout import load_session as full_session

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'figure6_neuronal_ablation/scripts'))
from common import RATS, read_mat, variables, labels

def sample(raw,y,n,reps,seed):
    # Every genuine receptive field plus 40 frames on both sides must be non-task.
    bad=(y.ravel()!=0)|~np.isfinite(raw).all(1)
    valid=np.flatnonzero(np.convolve(bad.astype(int),np.ones(99,int),'valid')==0)+45
    rng=np.random.default_rng(seed)
    starts=[]
    for _ in range(reps):
        chosen=[]
        for t in rng.permutation(valid):
            if all(abs(t-u)>=19 for u in chosen):
                chosen.append(t)
                if len(chosen)==n+2: break
        if len(chosen)!=n+2: raise ValueError('Not enough separate non-task windows')
        starts.append(chosen)
    return np.array(starts)

@torch.no_grad()
def encode(net,x):
    return net(torch.from_numpy(np.ascontiguousarray(x)).transpose(1,2)).transpose(1,2).numpy()

def assess(net,train,test,saved,raw,starts,key):
    # Use the same fixed training embeddings for both conditions.
    dec=KNeighborsClassifier(32,metric='cosine').fit(train,labels(len(train)))
    baseline=encode(net,np.pad(test,((5,4),(0,0)),mode='edge')[None])[0]
    error=abs(baseline-saved)
    if not np.isfinite(error).all() or error.max()>.05 or error.mean()>.002:
        raise ValueError((key,error.max(),error.mean()))
    real=100*np.mean(dec.predict(baseline)==labels(len(test)))
    rows=[]
    for first in range(0,len(starts),8):
        a=starts[first:first+8]
        b,n=len(a),a.shape[1]-2
        natural=a[:,1:-1,None]+np.arange(-5,14)
        joined=(a[:,:,None]+np.arange(10)).reshape(b,-1)
        joined=joined[:,5:][:,np.arange(n)[:,None]*10+np.arange(19)]
        assert np.array_equal(joined[:,:,5:15],natural[:,:,5:15])
        for mode,idx in [('joined',joined),('uninterrupted',natural)]:
            w=raw[idx]
            z=encode(net,w.reshape(b*n,19,-1)).reshape(b,n,10,-1)
            pred=dec.predict(z.reshape(-1,z.shape[-1])).reshape(b,n,10)
            if mode=='joined': reference=z[:,:,5].copy()
            else: np.testing.assert_allclose(reference,z[:,:,5],atol=1e-5)
            correct=pred==labels(10)
            jump=np.linalg.norm(w[:,:,5]-w[:,:,4],axis=-1).mean(1)
            for r in range(b):
                rows.append(dict(**key,rep=first+r,condition=mode,real_pct=real,
                    accuracy_pct=100*correct[r].mean(),jump=jump[r],max_error=error.max(),
                    **{f'frame_{j+1}':100*v for j,v in enumerate(correct[r].mean(0))}))
    return rows

def main():
    p=argparse.ArgumentParser()
    home=Path.home()/'Programming'
    p.add_argument('--local5',action='store_true')
    p.add_argument('--data',type=Path,default=home/'data_eyeblink')
    p.add_argument('--root',type=Path,default=home/'figure6_3coordinates')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reps',type=int,default=200)
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    allrows=[]
    if not args.local5:
        sub=pd.read_csv(args.root/'removal_subsets/full.csv').query("strategy=='baseline' and context=='concat'")
    for rat in RATS:
        folder=variables(args.data,rat)
        if not args.local5:
            cache=args.root/'results'/(rat+'.npz')
            with np.load(cache) as f: data=dict(f)
        for target in ['An','B1']:
            raw=read_mat(folder,('trace' if args.local5 else 'traceAnB1_')+target).T.astype('f')
            y=read_mat(folder,'eyeblink'+target)[0]
            if args.local5:
                x,_,_=full_session(folder,target,5)
                base=args.data/'figure4_heldout_models'/rat/'CSUS5'
                name=target+'_dim5_run000'
                model=load_cpu_model(base/'models'/(name+'.pt'))
                with np.load(base/'heldout_embeddings'/(name+'.npz')) as f:
                    train,saved=f['embedding_train'],f['embedding_test']
                _,ids=recover_trial_order(model,x,train,saved)
                test=x.reshape(-1,10,x.shape[-1])[ids].reshape(-1,x.shape[-1])
            else:
                test=data[target][data[target+'te']].reshape(-1,raw.shape[1])
                ix=np.flatnonzero(y==1)[:,None]+np.arange(10)
                np.testing.assert_array_equal(raw[ix],data[target])
            starts=sample(raw,y,len(test)//10,args.reps,100*int(rat[3:])+int(target=='B1'))
            np.save(args.out/f'{rat}_{target}_starts.npy',starts)
            for seed in ([0] if args.local5 else [20001,20101]):
                for src in ([target] if args.local5 or target=='An' else ['An','B1']):
                    if args.local5: net=model.model_.eval()
                    else:
                        pair,=sub[(sub.rat==rat)&(sub.seed==seed)].pair.unique()
                        path=args.root/'models'/pair/src
                        meta=json.loads((path/'done.json').read_text())
                        assert meta['kw']['output_dimension']==3 and meta['row']['context']=='concat'
                        assert meta['row']['data_hash']==hashlib.sha256(cache.read_bytes()).hexdigest()
                        for file in ['weights.pt','fit.npz']:
                            assert hashlib.sha256((path/file).read_bytes()).hexdigest()==meta[file]
                        net=network(path/'weights.pt')
                        with np.load(path/'fit.npz') as f:
                            train,saved=f['train'],f['test' if src==target else 'cross']
                            np.testing.assert_array_equal(f['ids'],np.arange(1,raw.shape[1]+1))
                    key=dict(rat=rat,seed=seed,session=src+'_'+target)
                    allrows.extend(assess(net,train,test,saved,raw,starts,key))
                    print(key,flush=True)
    d=pd.DataFrame(allrows)
    d.to_csv(args.out/'draws.csv',index=False)
    g=d.groupby(['rat','session','condition'])[['accuracy_pct','real_pct','jump']].mean()
    g.to_csv(args.out/'summary.csv')
    t=g.accuracy_pct.unstack()
    t['difference_pp']=t.joined-t.uninterrupted
    t['real_pct']=g.real_pct.unstack().joined
    t.to_csv(args.out/'paired.csv')
    print(t.round(2).to_string(),t.groupby('session').mean().round(2).to_string(),sep='\n')
if __name__=='__main__': main()

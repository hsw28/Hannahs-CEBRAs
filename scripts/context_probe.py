"""Frozen offset10 probes. Run from the repository root."""
import argparse, json, sys, os, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import KNeighborsClassifier
from concatenation_boundary_sensitivity import load_cpu_model, recover_trial_order
from cond_consistency_across_rats_heldout import load_session

def distances(z):
    c=z.reshape(-1,5,2,z.shape[-1]).mean((0,2)).astype(float)
    return pdist(c/np.where(c.std(0)>0,c.std(0),1))

def network(path):
    import cebra
    ck=torch.load(str(path),map_location='cpu',weights_only=False)
    a=ck['args']
    assert a['model_architecture']=='offset10-model'
    net=cebra.models.init(a['model_architecture'],num_neurons=ck['state']['n_features_in_'],
                          num_units=a['num_hidden_units'],num_output=a['output_dimension'])
    net.load_state_dict(ck['state_dict']['model'])
    return net.eval().requires_grad_(False)

from jump_control import pool, controls, jump_summary

def probe(net,blocks,train,saved,key,reps,donors=None,audit=None):
    n=len(blocks)
    x=blocks[:,5:15].reshape(10*n,-1)
    t=np.arange(len(x))
    i=t//10
    j=t%10
    lag=np.arange(-5,5)
    pos=np.clip(t[:,None]+lag,0,len(x)-1)
    foreign=pos//10!=i[:,None]
    w=x[pos]
    genuine=blocks[i[:,None],j[:,None]+np.arange(10)]
    def forward(a):
        return net(a.transpose(1,2)).reshape(len(a),-1)
    def enc(a):
        return forward(torch.from_numpy(a)).detach().numpy()
    v=torch.tensor(w,requires_grad=True)
    z=forward(v)
    jac=sum(torch.autograd.grad(col.sum(),v,retain_graph=True)[0].square().sum(2)
            for col in z.unbind(1)).sqrt().numpy()
    orig=z.detach().numpy()
    err=np.abs(orig-saved)
    if not np.isfinite(err).all() or err.max()>.05 or err.mean()>.002:
        raise ValueError((key,err.max(),err.mean()))
    labels=lambda m: np.arange(m)%10//2+1
    dec=KNeighborsClassifier(32,metric='cosine').fit(train,labels(len(train)))
    y=labels(len(x))
    pred=dec.predict(orig)
    rows=[]; sens=[]; ds={}
    def score(mode,r,a):
        b=orig if a is None else enc(a)
        p=dec.predict(b)
        shift=np.linalg.norm(b-orig,axis=1)
        assert np.allclose(shift[~foreign.any(1)],0,atol=1e-5)
        d=distances(b)
        ds[mode,r]=d
        rho=spearmanr(ds['original',0],d)[0]
        for frame in range(11):
            mask=j==frame-1 if frame else np.ones(len(x),bool)
            rows.append(dict(**key,condition=mode,rep=r,frame=frame,
                accuracy_pct=100*np.mean(p[mask]==y[mask]),
                delta_pp=100*((p[mask]==y[mask]).mean()-(pred[mask]==y[mask]).mean()),
                shift=shift[mask].mean(),flip_pct=100*np.mean(p[mask]!=pred[mask]),
                geometry_vs_original=rho,max_error=err.max()))
    score('original',0,None)
    score('edge',0,x[np.clip(pos,i[:,None]*10,i[:,None]*10+9)])
    for side,mask in [('continuous',foreign),('past',foreign&(lag<0)),('future',foreign&(lag>0))]:
        score(side,0,np.where(mask[:,:,None],genuine,w))
    rng=np.random.default_rng(42)
    for r in range(reps):
        # One contiguous donor segment per trial and side. Exclude both target and actual neighbor.
        prev=(np.arange(n)+rng.integers(1,n-1,n))%n
        nxt=(np.arange(n)+rng.integers(2,n,n))%n
        donor=np.where(lag<0,prev[i,None],nxt[i,None])
        for mode in ['same_phase','shift_phase']:
            ix=pos%10
            if mode=='shift_phase':
                # Move the 5-frame suffix or 4-frame prefix by at least two frames, without wrapping.
                ix=np.where(lag<0,ix-rng.integers(2,6,n)[i,None],ix+rng.integers(2,7,n)[i,None])
            score(mode,r,np.where(foreign[:,:,None],x[donor*10+ix.clip(0,9)],w))
    if donors is not None:
        controls(w,foreign,donors,reps,score,key,audit)
    for k,l in enumerate(lag):
        altered=w.copy()
        altered[:,k]=genuine[:,k]
        shift=np.linalg.norm(enc(altered)-orig,axis=1)
        for f in range(10):
            m=(j==f)
            if foreign[m,k].any(): m=m&foreign[:,k]
            sens.append(dict(**key,frame=f+1,lag=l,n=m.sum(),foreign=foreign[m,k].all(),
                             jacobian_norm=jac[m,k].mean(),single_replacement_shift=shift[m].mean()))
    return rows,sens,ds

def local(args,rat):
    from scipy.io import loadmat
    folder=args.data/'figure4_heldout_models'/rat/'CSUS5'
    rawdir=args.data/('rat314' if rat=='rat0314' else rat)/'cebra_variables'
    for s in ['An','B1']:
        x,y,n=load_session(rawdir,s,5)
        def read(name):
            d=loadmat(rawdir/(name+s+'.mat'))
            return next(v for k,v in d.items() if not k.startswith('_'))
        raw=read('trace').T.astype('f')
        starts=np.flatnonzero(read('eyeblink')[0]==1)
        ix=starts[:,None]+np.arange(-5,14)
        assert ix.min()>=0 and ix.max()<len(raw)
        blocks=raw[ix]
        assert np.array_equal(blocks[:,5:15].reshape(x.shape),x)
        for run in range(args.runs):
            stem=f'{s}_dim5_run{run:03d}'
            path=folder/'models'/(stem+'.pt')
            with np.load(folder/'heldout_embeddings'/(stem+'.npz')) as d:
                tr,te=d['embedding_train'],d['embedding_test']
            model=load_cpu_model(path)
            a,b=recover_trial_order(model,x,tr,te)
            assert not np.intersect1d(ix[a],ix[b]).size
            yield probe(model.model_.eval().requires_grad_(False),blocks[b],tr,te,
                        dict(rat=rat,run=run,session=s),args.reps,pool(raw,read("eyeblink")[0]),args.audit)

def save(out,results):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; sens=[]
    for r,s,d in results:
        rows.extend(r);sens.extend(s)
    table=pd.DataFrame(rows)
    table.to_csv(out/'scores.csv',index=False)
    pd.DataFrame(sens).to_csv(out/'sensitivity.csv',index=False)
    summary=table.query('frame==0').groupby(['rat','session','condition'])[['accuracy_pct','delta_pp','shift','flip_pct','geometry_vs_original']].mean()
    summary.to_csv(out/'summary.csv')
    print(summary.groupby(['session','condition']).mean().round(3).to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path.home()/'Programming/data_eyeblink')
    p.add_argument('--runs',type=int,default=1)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--out',type=Path,default=Path('outputs/jump_probe_5d'))
    args=p.parse_args()
    args.audit=[]
    torch.set_num_threads(1)
    save(args.out,(res for rat in ['rat0222','rat0307','rat0313','rat0314','rat0816'] for res in local(args,rat)))
    jump_summary(args.audit,args.out)

#!/usr/bin/env python3
"""Audit saved non-task embeddings; RDM geometry and exploratory blocked decoding.
No model retraining and no edits to source results.
"""
import argparse
import itertools
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,squareform
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LinearRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cross_rat_latent_decoder import compute_task_bin_centroids,fit_procrustes_transform,apply_procrustes_transform
from cond_nontask_consistency import NAMES,read_array

PERMS=np.array(list(itertools.permutations(range(5))))
UP=np.triu_indices(5,1)


def rdm(z,y):
    centers,labels=compute_task_bin_centroids(z,y)
    if not np.array_equal(labels,np.arange(1,6)):raise ValueError('Expected five phase labels')
    return squareform(pdist(centers,metric='euclidean'))


def correlations(a,b):
    """Pearson of upper-triangle distances; exhaust all 120 target relabelings."""
    va=a[UP];vb=np.array([b[p][:,p][UP] for p in PERMS])
    va=va-va.mean();vb=vb-vb.mean(axis=1,keepdims=True)
    denom=np.linalg.norm(va)*np.linalg.norm(vb,axis=1)
    if (denom==0).any():raise ValueError('Constant RDM distances: correlation undefined')
    return vb@va/denom


def pair_score(a,b):
    n=min(len(a),len(b))
    return .5*(LinearRegression().fit(a[:n],b[:n]).score(a[:n],b[:n])+LinearRegression().fit(b[:n],a[:n]).score(b[:n],a[:n]))


def load(root,data_root):
    all_data={};audit=[];coverage=[];sources={}
    for ratroot in sorted(root.glob('rat*')):
        configs=list(ratroot.glob('*/manifest.json'))
        if len(configs)!=1:raise ValueError('Need exactly one configuration per rat: '+str(ratroot))
        base=configs[0].parent;manifest=json.loads(configs[0].read_text());rat=manifest['rat'];draw=base/'draw_000'
        losses=pd.read_csv(draw/'training_losses.csv');counts=losses.groupby('condition').size().to_dict()
        complete=all(counts.get(c,0)==manifest['repeats'] for c in NAMES)
        coverage.append(dict(rat=rat,complete=complete,counts=counts,path=str(base)))
        if not complete:continue
        if manifest['smoke_test']:raise ValueError('Smoke data supplied as production')
        archive={}
        for f in (base/'cache').glob('*.json'):
            spec=json.loads(f.read_text());archive.setdefault(spec['seed'],[]).append((f,spec))
        folder='314' if rat=='0314' else rat
        rawdir=data_root/('rat'+folder)/'cebra_variables'
        raw={s:read_array(rawdir/('trace'+s+'.mat')).T.astype(np.float32) for s in ['An','B1']}
        result={}
        with np.load(draw/'window_indices.npz') as window_file:
            for c in NAMES:
                idx=window_file[c];x=raw['An' if c.endswith('An') else 'B1'][idx.ravel()]
                y=np.tile(np.repeat(np.arange(1.,6.),2),len(idx))
                digest=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
                runs=[];paths=[]
                selected=losses[losses.condition==c].sort_values('run')
                if selected.run.tolist()!=list(range(manifest['repeats'])):raise ValueError('Invalid run indices')
                for row in selected.itertuples():
                    candidates=[(f,s) for f,s in archive.get(row.seed,[]) if s['data_sha256']==digest and s['kwargs']==manifest['config']]
                    if len(candidates)!=1:raise ValueError('Cache/source fingerprint mismatch '+rat+' '+c)
                    f,spec=candidates[0]
                    with np.load(f.with_suffix('.npz')) as saved:
                        z=saved['embedding'].copy()
                        assert np.array_equal(saved['labels'],y) and int(saved['train_end'])==len(x)
                        assert np.isclose(float(saved['loss']),row.final_loss) and z.shape==(len(x),3) and np.isfinite(z).all()
                    runs.append(z);paths.append(str(f.with_suffix('.npz')))
                best=int(selected.loc[selected.final_loss.idxmin(),'run'])
                result[c]=dict(runs=runs,y=y,x=x,best=best,rdms=[rdm(z,y) for z in runs])
                for run,z in enumerate(runs):
                    centers=np.vstack([z[y==k].mean(0) for k in range(1,6)])
                    total=np.sum((z-z.mean(0))**2)
                    residual=z-centers[y.astype(int)-1]
                    audit.append(dict(rat=rat,condition=c,run=run,phase_mean_variance_fraction=1-np.sum(residual**2)/total,
                                      samples=len(y),cebra_training_samples=len(y),data_sha256=digest))
        # Reproduce the saved selected-model CEBRA scores independently with sklearn OLS.
        saved_pairs=pd.read_csv(draw/'consistency_pairs.csv')
        for a,b in itertools.combinations(NAMES,2):
            expected=saved_pairs[((saved_pairs.source==a)&(saved_pairs.target==b))|((saved_pairs.source==b)&(saved_pairs.target==a))].r2.mean()
            actual=pair_score(result[a]['runs'][result[a]['best']],result[b]['runs'][result[b]['best']])
            if not np.isclose(actual,expected,atol=1e-6):raise ValueError('Stored consistency mismatch')
        all_data[rat]=result;sources[rat]=str(base)
    return all_data,audit,coverage,sources


def decode(source,target,align):
    a,ya=source;b,yb=target
    na=int(.75*(len(ya)//10))*10;nb=int(.75*(len(yb)//10))*10
    test=b[nb:]
    if align:
        ac,_=compute_task_bin_centroids(a[:na],ya[:na]);bc,_=compute_task_bin_centroids(b[:nb],yb[:nb])
        transform=fit_procrustes_transform(bc,ac,allow_scale=False)
        test=apply_procrustes_transform(test,transform)
    classifier=KNeighborsClassifier(n_neighbors=32,metric='cosine')
    classifier.fit(a[:na],ya[:na])
    return float(accuracy_score(yb[nb:],classifier.predict(test)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('/Users/Hannah/Programming/data_eyeblink/cond_nontask_consistency'))
    p.add_argument('--data-root',type=Path,default=Path('/Users/Hannah/Programming/data_eyeblink'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    data,audit,coverage,sources=load(args.input,args.data_root)
    (args.output/'coverage.json').write_text(json.dumps(coverage,indent=2))
    pd.DataFrame(audit).to_csv(args.output/'audit_phase_variance.csv',index=False)
    rats=sorted(data);n_runs={len(v['runs']) for d in data.values() for v in d.values()}
    if len(n_runs)!=1 or len(rats)<2:raise ValueError('Need matching run counts and at least two complete rats')
    n_runs=n_runs.pop();within=[];cross=[];decode_rows=[];raw_rows=[];residuals=[];nulls={}
    for rat,d in data.items():
        for c in NAMES:
            raw_rows.append(dict(rat=rat,condition=c,accuracy=decode((d[c]['x'],d[c]['y']),(d[c]['x'],d[c]['y']),False)))
        for run in range(n_runs):
            for a,b in itertools.combinations(NAMES,2):
                null=correlations(d[a]['rdms'][run],d[b]['rdms'][run]);obs=null[0]
                within.append(dict(rat=rat,run=run,source=a,target=b,r=obs,exact_label_p=float(np.mean(null>=obs-1e-12)),null_mean=float(null.mean())))
                nulls['within_'+rat+'_'+str(run)+'_'+a+'_'+b]=null
                z=[]
                for c in [a,b]:
                    emb=d[c]['runs'][run];y=d[c]['y'];centers=np.array([emb[y==k].mean(0) for k in range(1,6)])
                    z.append(emb-centers[y.astype(int)-1])
                residuals.append(dict(rat=rat,run=run,source=a,target=b,residual_r2=pair_score(*z),original_r2=pair_score(d[a]['runs'][run],d[b]['runs'][run])))
            for a,b in itertools.product(NAMES,repeat=2):
                accuracy=decode((d[a]['runs'][run],d[a]['y']),(d[b]['runs'][run],d[b]['y']),a!=b)
                decode_rows.append(dict(rat=rat,run=run,source=a,target=b,accuracy=accuracy,alignment='none' if a==b else 'training-centroid orthogonal Procrustes',cebra_held_out=False))
        print('Completed geometry/decoding',rat,flush=True)
    # Matched run index, all unordered rat pairs. Cross-condition orientation averaged.
    cross_run=[]
    for a,b in itertools.combinations_with_replacement(NAMES,2):
        for run in range(n_runs):
            pair_null=[]
            for r1,r2 in itertools.combinations(rats,2):
                null=correlations(data[r1][a]['rdms'][run],data[r2][b]['rdms'][run])
                if a!=b:null=(null+correlations(data[r2][a]['rdms'][run],data[r1][b]['rdms'][run]))/2
                pair_null.append(null)
                cross.append(dict(rat_a=r1,rat_b=r2,run=run,source=a,target=b,r=null[0]))
            mean_null=np.mean(pair_null,axis=0)
            cross_run.append(dict(run=run,source=a,target=b,r=mean_null[0],rat_pairs=len(pair_null),exact_label_p=float(np.mean(mean_null>=mean_null[0]-1e-12))))
            nulls['cross_'+str(run)+'_'+a+'_'+b]=mean_null
    tables={'within_rat_geometry':within,'cross_rat_geometry_pairs':cross,'cross_rat_geometry_run_means':cross_run,
            'decoder':decode_rows,'raw_decoder':raw_rows,'residual_consistency':residuals}
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(args.output/(name+'.csv'),index=False)
    np.savez_compressed(args.output/'geometry_label_nulls.npz',**nulls)
    wg=pd.DataFrame(within).groupby(['rat','source','target']).r.mean().reset_index()
    wg.to_csv(args.output/'within_rat_geometry_mean.csv',index=False)
    dec=pd.DataFrame(decode_rows).groupby(['rat','source','target']).accuracy.mean().reset_index()
    dec.to_csv(args.output/'decoder_rat_means.csv',index=False)
    group=pd.DataFrame(cross_run).groupby(['source','target']).r.agg(['mean','std','count']).reset_index()
    group['sem_across_run_means']=group['std']/np.sqrt(group['count'])
    for index,row in group.iterrows():
        distribution=np.mean([nulls['cross_'+str(run)+'_'+row.source+'_'+row.target] for run in range(n_runs)],axis=0)
        group.loc[index,'null_mean']=distribution.mean()
        group.loc[index,'null_025']=np.quantile(distribution,.025)
        group.loc[index,'null_975']=np.quantile(distribution,.975)
        group.loc[index,'exact_label_p']=np.mean(distribution>=row['mean']-1e-12)
    group.to_csv(args.output/'cross_rat_geometry_summary.csv',index=False)
    (args.output/'methods.json').write_text(json.dumps(dict(sources=sources,complete_rats=rats,n_runs=n_runs,
        geometry='Pearson correlation of 10 unique Euclidean distances among five mean phase centroids; no alignment',
        null='Exact enumeration of 120 label permutations in target RDM; identity included. Across rat pairs same permutation applied before pair averaging. No neural shuffle or CEBRA retraining. Uncorrected per-comparison values.',
        across_rats='Pair same run indices; average unordered rat pairs before computing run mean/SEM. Cross-condition averages both rat orientations. Runs and rat pairs are not biological replicates; SEM describes seed variability.',
        decoding='Existing kNN k=32 cosine. First floor(75% of stored whole windows), chronological for task and task-matched order for non-task, fits decoder; final windows test. All windows were used to train CEBRA. Off-diagonal alignment uses training-only phase centroids, orthogonal rotation/reflection and translation, no shear or scaling. Target training labels used for calibration.',
        audit='Raw array and cache hashes verified; all selected consistency scores reproduced via independent sklearn OLS. All model runs used for alternatives, not just selected models.'),indent=2))
    plot(args.output,wg,dec,group,pd.DataFrame(raw_rows))
    print('GEOMETRY',group.to_string(index=False));print('DECODING',dec.groupby(['source','target']).accuracy.mean().to_string())
    print('VARIANCE',pd.DataFrame(audit).groupby('condition').phase_mean_variance_fraction.mean().to_string())
    print('RESIDUAL',pd.DataFrame(residuals)[['original_r2','residual_r2']].mean().to_string())


def plot(out,wg,dec,group,raw):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['Task An','Non-task An','Task B1','Non-task B1']
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    for ax,table,value,title,limits,symmetric in [
        (axes[0],wg,'r','Within-rat centroid-distance geometry',(-1,1),True),
        (axes[1],group,'mean','Across-rat geometry (complete rats)',(-1,1),True),
        (axes[2],dec,'accuracy','Decoder test accuracy*',(0,1),False)]:
        mat=np.full((4,4),np.nan)
        for (a,b),v in table.groupby(['source','target'])[value].mean().items():
            i,j=NAMES.index(a),NAMES.index(b);mat[i,j]=v
            if symmetric:mat[j,i]=v
        im=ax.imshow(mat,vmin=limits[0],vmax=limits[1],cmap='coolwarm' if symmetric else 'Blues')
        for i in range(4):
            for j in range(4):
                ax.text(j,i,'—' if np.isnan(mat[i,j]) else f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=9)
        ax.set_xticks(range(4));ax.set_yticks(range(4));ax.set_xticklabels(labels,rotation=35,ha='right');ax.set_yticklabels(labels);ax.set_title(title,fontsize=10)
        fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle('*Test windows held out of decoder/alignment only, NOT CEBRA; balanced five-class chance = 0.20',fontsize=11)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/('geometry_decoding.'+ext),dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(len(group))
    ax.hlines(x,group.null_025,group.null_975,color='lightgray',linewidth=6,label='95% label-permutation range')
    ax.errorbar(group['mean'],x,xerr=group.sem_across_run_means,fmt='o',capsize=3,label='Observed mean ± seed SEM')
    ax.legend(fontsize=8,loc='lower left')
    ax.set_yticks(x);ax.set_yticklabels([a+' / '+b for a,b in zip(group.source,group.target)])
    ax.set(xlabel='RDM Pearson r (mean ± SEM across run means)',title='Across-rat geometry; rat-pair averages computed first',xlim=(-1,1));fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/('cross_rat_geometry.'+ext),dpi=180)
    plt.close(fig)

if __name__=='__main__':main()

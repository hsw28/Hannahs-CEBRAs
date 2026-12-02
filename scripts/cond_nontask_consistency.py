#!/usr/bin/env python3
"""Four-condition conditioning control, using existing full-trial CEBRA helpers."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cond_extinction_consistency import read_array, model_kwargs, embedding_for, score_pair

NAMES = ['task_An', 'nontask_An', 'task_B1', 'nontask_B1']
RATS = ['0222', '0307', '0313', '0314', '0816']


def config_for(rat, smoke=False):
    # Reuse the conditioning settings (not the position-analysis parameter groups).
    config = model_kwargs(rat if rat in ['0222','0313','0314'] else '0222', smoke)
    if rat in ['0307','0816']:
        lr,temp,iterations,distance = {'0307':(.0025,4.,70000,'euclidean'),
                                     '0816':(.0095,2.66,25000,'cosine')}[rat]
        config.update(learning_rate=lr,temperature=temp,temperature_mode='constant',
                      max_iterations=2 if smoke else iterations,distance=distance)
    return config


def read_session(directory, name):
    trace_path = directory / ('trace'+name+'.mat')
    label_path = directory / ('eyeblink'+name+'.mat')
    position_path = directory / ('pos'+name+'.mat')
    if not position_path.exists():
        position_path = directory / ('Pos'+name+'.mat')
    x = read_array(trace_path).T.astype(np.float32)
    labels = read_array(label_path)
    if labels.shape != (2,len(x)):
        raise ValueError('Need original two-row labels [phase; timestamp], aligned to trace: '+str(label_path))
    raw,t = labels.astype(float)
    if not np.isfinite(x).all() or not np.isfinite(labels).all() or (np.diff(t)<=0).any():
        raise ValueError('Nonfinite data or invalid neural timestamps')
    if not np.isin(raw, np.arange(-1,11)).all():
        raise ValueError('Expected original labels -1,0,1,...,10')
    index = np.flatnonzero(raw>0)
    chunks=np.split(index,np.flatnonzero(np.diff(index)>1)+1)
    dt=float(np.median(np.diff(t)))
    accepted=[];excluded=[]
    for ordinal,chunk in enumerate(chunks):
        reason=None
        if not np.array_equal(raw[chunk],np.arange(1,11)):
            reason='incomplete or reordered phase sequence'
        elif (np.diff(t[chunk])>1.5*dt).any():
            reason='timestamp gap greater than 1.5 median frames'
        if reason:
            excluded.append(dict(trial_ordinal=ordinal,start_frame=int(chunk[0]),reason=reason))
        else:accepted.append(chunk)
    if len(accepted)<2:raise ValueError('Fewer than two complete gap-free trials')
    trials=np.asarray(accepted)
    pos = np.asarray(read_array(position_path),dtype=float)
    if pos.ndim!=2 or pos.shape[1]!=3 or not np.isfinite(pos).all() or (np.diff(pos[:,0])<=0).any():
        raise ValueError('Position must be finite [time,x,y] with increasing timestamps')
    dt=float(np.median(np.diff(t)))
    xy=gaussian_filter1d(pos[:,1:],sigma=2,axis=0)
    aligned=np.column_stack([np.interp(t,pos[:,0],xy[:,i]) for i in range(2)])
    speed=np.r_[np.nan,np.linalg.norm(np.diff(aligned,axis=0),axis=1)/np.diff(t)]
    valid=(t>=pos[0,0])&(t<=pos[-1,0])&np.isfinite(speed)
    speed[~valid]=np.nan
    source=dict(trace=str(trace_path),labels=str(label_path),position=str(position_path),
                median_frame_seconds=dt,trial_count=len(trials),original_trial_count=len(chunks),excluded_trials=excluded,neurons=x.shape[1],
                mean_task_window_seconds=float(np.mean(t[trials[:,-1]]-t[trials[:,0]]+dt)))
    return x,raw,t,trials,speed,source


def sample_windows(raw,t,trials,speed,seed,buffer_seconds=5.,moving_threshold=4.,nearest_pool=10):
    """Randomized greedy speed matching without reusing frames within a draw.

    Candidates must be label zero, outside the buffered span of every nonzero
    label (including pretrial), and free of timestamp gaps or missing position.
    """
    rng=np.random.RandomState(seed)
    dt=float(np.median(np.diff(t))); width=trials.shape[1]
    nonzero=np.flatnonzero(raw!=0)
    insertion=np.searchsorted(t[nonzero],t)
    left=np.clip(insertion-1,0,len(nonzero)-1);right=np.clip(insertion,0,len(nonzero)-1)
    distance=np.minimum(abs(t-t[nonzero[left]]),abs(t-t[nonzero[right]]))
    eligible=(raw==0)&(distance>buffer_seconds)&np.isfinite(speed)
    starts=np.flatnonzero(np.convolve(eligible.astype(int),np.ones(width,dtype=int),'valid')==width)
    candidate=starts[:,None]+np.arange(width)
    # No recording gaps, matched physical duration (within half a median frame).
    if len(candidate):
        gaps=np.diff(t[candidate],axis=1)
        good=(gaps<1.5*dt).all(axis=1)
        candidate=candidate[good];starts=starts[good]
    def features(idx):
        return np.column_stack([np.mean(speed[idx],axis=1),np.mean(speed[idx]>=moving_threshold,axis=1)])
    task_features=features(trials)
    if not np.isfinite(task_features).all():
        raise ValueError('Missing locomotion data during task windows')
    if len(candidate)==0:
        raise ValueError('No eligible non-task windows; inspect buffer and timestamps')
    candidate_features=features(candidate)
    scale=np.std(np.vstack([task_features,candidate_features]),axis=0)
    scale=np.maximum(scale,[1.,.1])
    available=np.ones(len(candidate),bool)
    chosen=np.empty_like(trials);distances=np.empty(len(trials))
    for trial in rng.permutation(len(trials)):
        duration=t[trials[trial,-1]]-t[trials[trial,0]]
        valid=available & (abs((t[candidate[:,-1]]-t[candidate[:,0]])-duration)<=.5*dt)
        ids=np.flatnonzero(valid)
        if not len(ids):
            raise ValueError('Insufficient disjoint non-task windows; no reuse or silent count reduction')
        cost=np.sum(((candidate_features[ids]-task_features[trial])/scale)**2,axis=1)
        order=np.argsort(cost,kind='stable')[:nearest_pool]
        pick=ids[rng.choice(order)]
        chosen[trial]=candidate[pick];distances[trial]=float(np.sqrt(np.sum(((candidate_features[pick]-task_features[trial])/scale)**2)))
        available &= (candidate[:,-1]<candidate[pick,0]) | (candidate[:,0]>candidate[pick,-1])
    rows=[]
    pseudo_features=features(chosen)
    for i,(real,pseudo) in enumerate(zip(trials,chosen)):
        rows.append(dict(trial=i,task_start_frame=int(real[0]),nontask_start_frame=int(pseudo[0]),
                         task_start_seconds=float(t[real[0]]),nontask_start_seconds=float(t[pseudo[0]]),
                         task_mean_speed=float(task_features[i,0]),nontask_mean_speed=float(pseudo_features[i,0]),
                         task_moving_fraction=float(task_features[i,1]),nontask_moving_fraction=float(pseudo_features[i,1]),
                         task_duration_seconds=float(t[real[-1]]-t[real[0]]+dt),
                         nontask_duration_seconds=float(t[pseudo[-1]]-t[pseudo[0]]+dt),
                         standardized_matching_distance=float(distances[i])))
    return chosen,rows


def write_matrix(rows, path, smoke=False):
    matrix=pd.DataFrame(np.nan,index=NAMES,columns=NAMES)
    for row in rows:
        matrix.loc[row['source'],row['target']]=row['r2']
    matrix.to_csv(path/'consistency_matrix.csv',index_label='source')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.4,6))
    img=ax.imshow(matrix.values,vmin=0,vmax=1,cmap='Blues')
    labels=['Task A(n)','Non-task A(n)','Task B1','Non-task B1']
    ax.set_xticks(range(4));ax.set_yticks(range(4));ax.set_xticklabels(labels,rotation=30,ha='right');ax.set_yticklabels(labels)
    for i in range(4):
        for j in range(4):
            v=matrix.iloc[i,j]
            ax.text(j,i,'—' if i==j else f'{v:.3f}',ha='center',va='center',color='white' if v>.6 else 'black')
    ax.set(xlabel='Target',ylabel='Source',title=('SMOKE TEST — ' if smoke else '')+'Task / non-task consistency • selected models')
    fig.colorbar(img,ax=ax,label='Directional CEBRA R² (in-sample)')
    fig.tight_layout()
    for suffix in ['png','svg']:fig.savefig(path/('consistency_matrix.'+suffix),dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rat',choices=RATS,required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--draws',type=int,default=1,help='Independent pseudo-window selections; kept separate')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--buffer-seconds',type=float,default=5.)
    p.add_argument('--moving-threshold',type=float,default=4.)
    p.add_argument('--nearest-pool',type=int,default=10)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--smoke-test',action='store_true')
    args=p.parse_args()
    if min(args.repeats,args.draws,args.nearest_pool)<1 or args.buffer_seconds<0 or args.moving_threshold<=0:
        p.error('Invalid count, buffer, or movement threshold')
    sessions={s:read_session(args.data_dir,s) for s in ['An','B1']}
    config=config_for(args.rat,args.smoke_test)
    provenance={s:dict(source=v[-1],sha256=hashlib.sha256(v[0].tobytes()+v[1].tobytes()+v[2].tobytes()+v[4].tobytes()).hexdigest()) for s,v in sessions.items()}
    spec=dict(rat=args.rat,config=config,repeats=args.repeats,seed=args.seed,buffer_seconds=args.buffer_seconds,
              moving_threshold=args.moving_threshold,nearest_pool=args.nearest_pool,provenance=provenance,
              method='nontask_v1',labels='five divisions, original bins 1:2,3:4,5:6,7:8,9:10',
              matching='mean speed and moving fraction; randomized nearest pool; no hard locomotion caliper',
              scoring='CEBRA between=runs on individual samples; paired relative window position and task-matched trial ordinal; truncate unequal lengths',
              preprocessing='No neural normalization; all positive task samples; sigma-2 smoothed XY interpolated to neural timestamps for sampling only',
              limitations='In-sample linear alignment; no independent regression test. Same labels in all four conditions. Pseudo phases do not imply actual events. Draws and fit pairs are not independent animals.',
              smoke_test=args.smoke_test)
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    root=args.output/('rat'+args.rat)/key;root.mkdir(parents=True,exist_ok=True)
    (root/'manifest.json').write_text(json.dumps(spec,indent=2))
    cache=root/'cache';cache.mkdir(exist_ok=True)
    print('Output:',root,flush=True)
    for draw in range(args.draws):
        dest=root/('draw_%03d'%draw);dest.mkdir(exist_ok=True)
        conditions={};all_matches=[];indices={}
        for session_index,(s,(x,raw,t,trials,speed,source)) in enumerate(sessions.items()):
            pseudo,rows=sample_windows(raw,t,trials,speed,args.seed+100000+draw*100+session_index,
                                       args.buffer_seconds,args.moving_threshold,args.nearest_pool)
            y=np.tile(np.repeat(np.arange(1.,6.),2),len(trials))
            conditions['task_'+s]=(x[trials.ravel()],y)
            conditions['nontask_'+s]=(x[pseudo.ravel()],y)
            indices['task_'+s]=trials;indices['nontask_'+s]=pseudo
            all_matches.extend([dict(session=s,**r) for r in rows])
        np.savez_compressed(dest/'window_indices.npz',**indices)
        matches=pd.DataFrame(all_matches);matches.to_csv(dest/'window_matches.csv',index=False)
        balance=[]
        for session,group in matches.groupby('session'):
            record=dict(session=session,matched_windows=len(group))
            for feature in ['mean_speed','moving_fraction']:
                real=group['task_'+feature];pseudo=group['nontask_'+feature]
                pooled=float(np.sqrt((real.var()+pseudo.var())/2))
                difference=float(pseudo.mean()-real.mean())
                record['task_'+feature]=float(real.mean())
                record['nontask_'+feature]=float(pseudo.mean())
                record[feature+'_difference']=difference
                record[feature+'_standardized_difference']=difference/pooled if pooled>0 else (0. if difference==0 else None)
            balance.append(record)
        pd.DataFrame(balance).to_csv(dest/'matching_balance.csv',index=False)
        print(matches.groupby('session')[['task_mean_speed','nontask_mean_speed','task_moving_fraction','nontask_moving_fraction']].mean().to_string(),flush=True)
        if args.preflight:continue
        embeddings={};best={};losses=[]
        for condition_index,name in enumerate(NAMES):
            x,y=conditions[name];embeddings[name]=[];best_loss=np.inf
            for run in range(args.repeats):
                seed=args.seed+condition_index*10000+run
                z,loss=embedding_for(x,y,len(x),config,seed,cache)
                if not np.isfinite(loss):raise ValueError('Nonfinite final loss')
                embeddings[name].append(z)
                losses.append(dict(condition=name,run=run,seed=seed,final_loss=loss))
                if loss<best_loss:best_loss=loss;best[name]=(z,run,loss)
                print('Draw',draw,name,'fit',run+1,'/',args.repeats,flush=True)
                pd.DataFrame(losses).to_csv(dest/'training_losses.csv',index=False)
        (dest/'selection.json').write_text(json.dumps({k:dict(run=v[1],loss=v[2]) for k,v in best.items()},indent=2))
        pairs=[]
        for i,a in enumerate(NAMES):
            for b in NAMES[i+1:]:
                ab,ba=score_pair(best[a][0],conditions[a][1],best[b][0],conditions[b][1])
                n=min(len(conditions[a][1]),len(conditions[b][1]))
                pairs.extend([dict(source=a,target=b,r2=ab,paired_samples=n),dict(source=b,target=a,r2=ba,paired_samples=n)])
        pd.DataFrame(pairs).to_csv(dest/'consistency_pairs.csv',index=False);write_matrix(pairs,dest,args.smoke_test)
        within=[]
        for name in NAMES:
            y=conditions[name][1]
            for i in range(args.repeats):
                for j in range(i+1,args.repeats):
                    ab,ba=score_pair(embeddings[name][i],y,embeddings[name][j],y)
                    within.append(dict(condition=name,run_a=i,run_b=j,a_to_b=ab,b_to_a=ba,mean_r2=(ab+ba)/2))
        if within:
            table=pd.DataFrame(within);table.to_csv(dest/'within_condition_pairs.csv',index=False)
            table.groupby('condition').mean_r2.agg(['mean','median','std','min','max','count']).to_csv(dest/'within_condition_summary.csv')
    print('Finished:',root,flush=True)

if __name__=='__main__':main()

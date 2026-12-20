from common import *
import pandas as pd,h5py,os
from scipy.io import whosmat
root=Path(__file__).resolve().parents[1]
D=Path(os.getenv('DATA',Path.home()/'Programming/data_eyeblink'))
pop=[];parts=[];features=[]
with h5py.File(D/'tebc_paper_data3.mat') as h:
 for rat in RATS:
    folder=variables(D,rat); old=D/'data_ablation'/rat
    f=pd.read_csv(old/'cell_features.csv').sort_values('registered_row')
    g=h[rat];day=f.day.iloc[0];row=dict(rat=rat)
    cache={}
    for sess in SESSIONS:
        x,c,frames,tr,te=load_session(D,rat,sess)
        assert np.array_equal(c,f['an_cell' if sess=='An' else 'b1_cell'])
        raw=read_mat(folder,'traceAnB1_'+sess).T
        assert not set(frames[tr].flat)&set(frames[te].flat)
        ctx=frames[:,0,None]+np.arange(-5,14)
        ok=(ctx.min(1)>=0)&(ctx.max(1)<len(raw))
        assert not set(ctx[tr].flat)&set(ctx[te].flat)
        cache[sess]=x;cache[sess+'tr']=tr;cache[sess+'te']=te
        cache[sess+'ctx']=raw[ctx.clip(0,len(raw)-1)].astype('f'); cache[sess+'ok']=ok
        row.update({sess+'_neurons':whosmat(folder/('trace'+sess+'.mat'))[0][1][0],sess+'_trials':len(x),sess+'_frames_each_phase':2*len(x),sess+'_train':len(tr),sess+'_context_exclusions':int((~ok).sum())})
        for split,ids in [('training',tr),('evaluation',te)]:
            for j,i in enumerate(ids):
                parts.append(dict(rat=rat,session=sess,outer_split_id=0,trial_id=i+1,partition=split,order=j,source_frame_start=frames[i,0]+1,source_frame_end=frames[i,-1]+1,included_frame_indices=json.dumps((frames[i]+1).tolist()),context_valid=ok[i]))
        if sess=='B1':continue
        fp=hashlib.sha256(np.asarray(raw.T,dtype='<f8').tobytes())
        fp.update(np.asarray(frames[tr],dtype='<i8').tobytes())
        assert f.source_sha256.eq(fp.hexdigest()).all()
        a=x[tr]; np.save(root/'rankings'/f'{rat}.npy',a)
        row.update(registered=len(c),eligible=len(c),zeros=(a==0).mean(),median_unique=np.median([len(np.unique(z)) for z in a.T]))
        mask=g['ratemask']['ratemask_'+day][:].ravel()[c-1]
        pct=g['MI_noCSUS15_shuff']['MI_'+day][:][:,c-1]
        assert np.allclose(pct[2],f.mi_shuffle_percentile,equal_nan=True)
        f['running_nontask_event_rate']=pct[3];f['ratemask']=mask
        f['place_cell']=np.where((mask==1)&np.isfinite(pct[2])&np.isfinite(f.spatial_mi),1.*(pct[2]>.95),np.nan)
        row.update(place=int(f.place_cell.sum()),nonplace=f.place_cell.eq(0).sum(),unknown=f.place_cell.isna().sum())
        ts=g['Ca_ts']['CA_time_'+day][1]/1000
        cs=g['CS_times']['CS_'+day][:].ravel()
        events=g['Ca_peaks']['CA_peaks_'+day][:].T[c-1]
        nearest=abs(ts[2*frames[tr,0],None]-cs).argmin(1)
        counts=np.array([((events>=t)&(events<t+2)&(events>0)&(events<ts[-1])).sum(1) for t in cs[nearest]])
        f['active_trial_fraction']=(counts>0).mean(0);f['event_count']=counts.sum(0)
        f['event_rate_check']=f.event_count/(2*len(tr))
        for j in range(5):
            f['phase_events_'+str(j+1)]=sum(((events>=t+j*2/7.5)&(events<t+(j+1)*2/7.5)&(events>0)).sum(1) for t in cs[nearest])
        folds=[]
        for p in sorted((old/'ranking').glob('repeat0_fold*.csv')):
            tab=pd.read_csv(p);u,v=[set(json.loads(tab[k].iloc[0])) for k in ['train_starts','validation_starts']]
            assert not u&v and u|v==set(trial_starts(frames,tr))
            folds.append(tab.groupby('registered_row').importance.mean())
        scores=pd.concat(folds,axis=1)
        f['permutation_importance']=scores.mean(axis=1).values
        assert np.allclose(f.permutation_importance,pd.read_csv(old/'ranking/ranking0.csv').sort_values('registered_row').importance)
        row['old_fold_rho']=scores.corr(method='spearman').values[np.triu_indices(5,1)].mean()
    np.savez(root/'results'/f'{rat}.npz',**cache)
    print(row,flush=True);pop.append(row);features.append(f)
pd.DataFrame(pop).to_csv(root/'manifests/population.csv',index=False)
pd.DataFrame(parts).to_csv(root/'manifests/partitions.csv',index=False)
pd.concat(features).to_csv(root/'results/features.csv',index=False)

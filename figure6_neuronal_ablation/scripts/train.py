"""One Slurm task handles several independent pairs. Run from Figure 6 root."""
from common import *
import os,random,time,traceback,platform,torch,pandas as pd,cebra
from cebra import CEBRA
from cebra.integrations.sklearn.dataset import SklearnDataset

class ContinuousDataset(SklearnDataset):
    def __getitem__(self,index):
        # Task frame j uses block[j:j+10]. The target lies at offset 5 or 0.
        phase=index%10
        offsets=torch.arange(10,device=index.device)
        return self.raw_blocks[(index//10)[:,None],phase[:,None]+offsets].transpose(1,2)

class Encoder(CEBRA):
    def _prepare_data(self,X,y):
        ds,multi=super()._prepare_data(X,y)
        if self.blocks is not None:
            assert not multi and isinstance(ds,SklearnDataset)
            ds.__class__=ContinuousDataset
            ds.raw_blocks=torch.as_tensor(self.blocks,device=self.device_)
        return ds,multi
    def _prepare_loader(self,dataset,max_iterations,is_multisession):
        loader,solver=super()._prepare_loader(dataset,max_iterations,is_multisession)
        loader.distribution.generator.manual_seed(torch.initial_seed())
        loader.distribution.prior.generator.manual_seed(torch.initial_seed()+1)
        return loader,solver

def matrix(d,s,ids,part,context):
    idx=d[s+part]
    if context=='forward':
        return np.ascontiguousarray(d[s+'forward'][idx][:,:,ids])
    if context=='continuous':
        assert d[s+'ok'][idx].all()
        blocks=d[s+'ctx'][idx][:,:,ids]
        assert np.array_equal(blocks[:,5:15],d[s][idx][:,:,ids])
        return np.ascontiguousarray(blocks)
    return np.ascontiguousarray(d[s][idx][:,:,ids])

def transform(model,x):
    z=model.transform(x.reshape(-1,x.shape[-1]))
    if x.shape[1]==19:z=z.reshape(len(x),19,z.shape[-1])[:,5:15].reshape(-1,z.shape[-1])
    return z

def valid(root,key):
    try:
        meta=json.loads((root/'done.json').read_text())
        if meta['key']!=key:return False
        return all(hashlib.sha256((root/name).read_bytes()).hexdigest()==meta[name] for name in ['fit.npz','weights.pt'])
    except (ValueError,KeyError,OSError):return False

def run(row,args,d):
    rat=row.rat;s=row.session;seed=int(row.seed)+(s=='B1')
    lr,temp,steps,dist,mode=PARAMETERS[rat]
    assert json.loads(row.parameters)==list(PARAMETERS[rat])
    dimension=int(os.environ.get('CEBRA_OUTPUT_COORDINATES','2'))
    if dimension not in (2,3):raise ValueError('Expected 2 or 3 output coordinates')
    kw=dict(model_architecture='offset10-model',batch_size=512,learning_rate=lr,output_dimension=dimension,
        max_iterations=args.smoke or steps,distance=dist,conditional='time_delta',device=args.device,
        num_hidden_units=32,time_offsets=1,verbose=False,temperature_mode=mode)
    kw['min_temperature' if mode=='auto' else 'temperature']=temp
    meta=dict(row=row.to_dict(),kw=kw,seed=seed,cebra=cebra.__version__,torch=str(torch.__version__),
              python=platform.python_version(),script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    key=digest(meta)
    root=Path('smoke' if args.smoke else 'models')/row.pair/s
    with exclusive_run(root/'.lock'):
        if valid(root,key):return
        try:
            start=time.perf_counter()
            ids=np.array(json.loads(row.ids))-1
            tr,te=[matrix(d,s,ids,p,row.context) for p in ['tr','te']]
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
            if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
            model=Encoder(**kw);model.blocks=tr if row.context in ('continuous','forward') else None
            model.target_start=0 if row.context=='forward' else 5
            if getattr(args,'audit_temp',False):
                meta['temperature_start']=float(model.temperature)
                if mode=='auto' and model.temperature!=1.:raise ValueError('Expected original CEBRA start 1.0')
            x=tr[:,model.target_start:model.target_start+10] if model.blocks is not None else tr
            model.fit(x.reshape(-1,len(ids)),labels(len(x)*10))
            if getattr(args,'audit_temp',False):
                meta['temperature_final']=float(model.solver_.criterion.temperature)
                if not np.isclose(meta['temperature_final'],temp):raise ValueError('Unexpected effective temperature')
                print(rat,s,row.context,mode,meta['temperature_start'],meta['temperature_final'],flush=True)
            assert (model.offset_.left,model.offset_.right)==(5,5)
            result=dict(train=transform(model,tr),test=transform(model,te),loss=np.array(model.state_dict_['loss']),
                        train_trials=d[s+'tr']+1,test_trials=d[s+'te']+1,ids=ids+1)
            if s=='An':
                result.update(cross=transform(model,matrix(d,'B1',ids,'te',row.context)),cross_trials=d['B1te']+1)
            assert result['loss'].size and all(np.isfinite(v).all() for v in result.values())
            meta.update(elapsed=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated() if args.device=='cuda' else 0,
                        gpu=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu',job=os.getenv('SLURM_JOB_ID'),key=key)
            model.blocks=None
            model.save(str(root/'tmp.pt'))
            np.savez_compressed(root/'tmp.npz',**result)
            for a,b in [('tmp.pt','weights.pt'),('tmp.npz','fit.npz')]:
                (root/a).replace(root/b);meta[b]=hashlib.sha256((root/b).read_bytes()).hexdigest()
            (root/'tmp.json').write_text(json.dumps(meta));(root/'tmp.json').replace(root/'done.json')
            print(row.pair,s,meta['elapsed'],flush=True)
        except Exception:
            (root/('failure-%d.txt'%time.time_ns())).write_text(traceback.format_exc());raise
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scope',choices=['pilot','full'],default='pilot')
    p.add_argument('--device',default='cuda');p.add_argument('--smoke',type=int)
    p.add_argument('--index',type=int,required=True);p.add_argument('--pairs',type=int,default=7)
    args=p.parse_args()
    df=pd.read_csv('manifests/'+args.scope+'.csv')
    if args.smoke:df=df[df.retained==263].drop_duplicates(['session','context'])
    chunk=np.array_split(df,1)[0] if args.smoke else df.iloc[args.index*args.pairs*2:(args.index+1)*args.pairs*2]
    assert len(chunk)
    for rat,tbl in chunk.groupby('rat'):
        path=Path('results/'+rat+'.npz')
        assert tbl.data_hash.unique().tolist()==[hashlib.sha256(path.read_bytes()).hexdigest()]
        with np.load(path) as d:
            for _,row in tbl.iterrows():run(row,args,d)

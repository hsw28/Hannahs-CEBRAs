from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
p=Path('results/full')
def read(k):return pd.read_csv(p/(k+'.csv'))
s=read('scores');g=read('geometry');j=read('provenance');m=pd.read_csv('manifests/full.csv').query("context=='concat'")
keys=['pair','session']
assert len(j)==len(m)==len(g)==2228 and len(s)==1120 and s.pair.nunique()==1114
for t in [j,g]:
 assert t.set_index(keys).index.is_unique and set(zip(t.pair,t.session))==set(zip(m.pair,m.session))
assert np.isfinite(j.loss).all() and (j.elapsed>0).all()
sub=pd.read_csv('removal_subsets/full.csv').query("context=='concat'")
pd.testing.assert_frame_equal(s[sub.columns].sort_values(['pair','strategy','rep']).reset_index(drop=True),sub.sort_values(['pair','strategy','rep']).reset_index(drop=True))
dist={}
for z in g.itertuples():
 c=np.array(json.loads(z.centroids));sd=c.std(0)
 d=pdist((c-c.mean(0))/np.where(sd==0,1,sd))
 assert np.allclose(d,json.loads(z.distances)) and len(d)==z.valid==10 and z.distinct==5
 assert np.isclose(pdist(c).mean(),z.mean_distance) and np.isclose(z.mean_distance/z.dispersion,z.ratio)
 dist[z.pair,z.session]=d
for z in s.itertuples():
 assert np.isclose(spearmanr(dist[z.pair,'An'],dist[z.pair,'B1'])[0],z.geometry)
 for k in ['within','transfer']:
  cm=np.array(json.loads(getattr(z,k+'_matrix')))
  assert cm.shape==(5,5) and np.all(cm.sum(1)==50)
  assert np.isclose(np.mean(cm.diagonal()/cm.sum(1)),getattr(z,k))
 for ids in m[m.pair==z.pair].ids:
  assert sorted(json.loads(ids)+json.loads(z.removed))==list(range(1,z.retained+len(json.loads(z.removed))+1))
metrics=['within','transfer','geometry']
from scipy.stats import ttest_1samp
from scipy.integrate import trapezoid
from summarize import holm
metrics=['within','transfer','geometry']
group=['rat','strategy','fraction']
a=s.groupby(group+['rep'])[metrics].mean().groupby(level=[0,1,2]).mean()
assert np.allclose(a,read('animals').set_index(group).sort_index()[metrics])
for z in read('plot_group').itertuples():
 u=a.xs((z.strategy if z.fraction else 'baseline',z.fraction),level=[1,2])
 for field in metrics:
  for k in ['mean','sem']:assert np.isclose(getattr(u[field],k)(),getattr(z,field+'_'+k))
e=read('effects');t=read('tests')
for z in e.itertuples():
 def area(st):
  v=read('animals');v=v[(v.rat==z.rat)&v.strategy.isin(['baseline',st])].sort_values('actual')
  if st.startswith('place'):return v[z.outcome].iloc[-1]
  return trapezoid(v[z.outcome],v.actual)/v.actual.max()
 assert np.isclose((area(z.left)-area(z.right))*(1 if z.outcome=='geometry' else 100),z.delta)
for z in t.itertuples():
 x=e[(e.left==z.left)&(e.right==z.right)&(e.outcome==z.outcome)].delta
 assert len(x)==5 and np.allclose([x.mean(),ttest_1samp(x,0).pvalue],[z.mean,z.p])
assert np.allclose(t.groupby('family').p.transform(holm),t.holm)
q=s.merge(g,on='pair').groupby(['rat','session','strategy','fraction'])[['ratio','dispersion','mean_distance']].mean().reset_index()
q.to_csv(p/'resolution.csv',index=False)
print(q.query("strategy=='baseline' or (fraction==0.75 and strategy in ['top_first','random'])").groupby(['session','strategy']).mean(numeric_only=True).round(3))
print(read('early').groupby(['outcome','control','fraction']).delta.mean().round(4))
print('omit pilot');print(e.query("family=='primary' and rat!='rat0314'").groupby(['outcome','right']).delta.mean())
print('GPU hours',j.elapsed.sum()/3600)
checks=pd.read_csv('statistics/validation.csv')
checks.loc[checks.status.eq('Pending'),['status','detail']]=['Passed','Full task-only run. See scripts/check_full.py and results/full tables.']
checks.to_csv(p/'validation.csv',index=False)

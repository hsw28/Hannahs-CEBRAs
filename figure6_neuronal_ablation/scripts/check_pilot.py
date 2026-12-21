from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
p=Path('results/pilot')
def read(k):return pd.read_csv(p/(k+'.csv'))
s=read('scores');g=read('geometry');j=read('provenance');m=pd.read_csv('manifests/pilot.csv')
keys=['pair','session']
assert len(j)==len(m)==len(g)==196 and len(s)==s.pair.nunique()==98
for t in [j,g]:
 assert t.set_index(keys).index.is_unique and set(zip(t.pair,t.session))==set(zip(m.pair,m.session))
assert np.isfinite(j.loss).all() and (j.elapsed>0).all()
sub=pd.read_csv('removal_subsets/pilot.csv')
pd.testing.assert_frame_equal(s[sub.columns].sort_values('pair').reset_index(drop=True),sub.sort_values('pair').reset_index(drop=True))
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
  assert sorted(json.loads(ids)+json.loads(z.removed))==list(range(1,264))
metrics=['within','transfer','geometry']
group=['context','strategy','fraction']
a=s.groupby(group+['rep'])[metrics].mean().groupby(level=[0,1,2]).mean()
assert np.allclose(a,read('animals').set_index(group).sort_index()[metrics])
for z in read('plot_group').itertuples():
 assert np.allclose(a.loc[(z.context,z.strategy if z.fraction else 'baseline',z.fraction)], [getattr(z,k+'_mean') for k in metrics])
v=s.merge(g,on='pair')
q=v.pivot(index='pair',columns='session',values='ratio').rename(columns=lambda c:c+'_ratio')
b=s.join(q,on='pair')
out=b[b.fraction.isin([0,.5])&b.strategy.isin(['baseline','top_first','random','activity_matched','bottom_first','activity_first'])].groupby(group+['seed'])[metrics+['An_ratio','B1_ratio']].mean()
out.to_csv(p/'context_check.csv')
print(out.round(3).to_string())
print('hours',j.elapsed.sum()/3600,'median',j.elapsed.median(),'projected',read('cost_projection').query("scope=='full'").revised_hours.sum())
print('ratio min',g.ratio.min(),'max abs smd',pd.read_csv('statistics/pilot_matching.csv').smd.abs().max())
print('prior range',pd.read_csv('statistics/fig3_reference.csv').query("rat=='rat0314'").geometry.agg(['min','max']))
from plots import plt,export,Line2D
fig,axes=plt.subplots(2,3,figsize=(11,6.6))
fig.subplots_adjust(top=.84,bottom=.14,left=.08,right=.98,wspace=.33,hspace=.48)
fig.text(.08,.95,'Rat 4   /   Effect of temporal context at 50% removal',size=16,weight='bold')
fig.text(.08,.897,'Points show model seeds. Lines connect seed means. Random removal averages three subsets per seed.',size=10)
for ax,(k,title) in zip(axes.flat,[('within','Held-out A(n) accuracy'),('transfer','B(1) transfer accuracy'),('geometry','Geometry (Spearman ρ)'),('An_ratio','A(n) separation / dispersion'),('B1_ratio','B(1) separation / dispersion'),('diff','Within A(n) vs. random (pp)')]):
 for i,(ctx,color) in enumerate([('concat','#305685'),('continuous','#B44B29')]):
  col='within' if k=='diff' else k
  v=out.loc[ctx][col].unstack('seed').droplevel('fraction').loc[['baseline','random','top_first']].values
  if k=='diff':v=(v[2]-v[1])*100
  if k in ['within','transfer']:v=v*100
  if k=='diff':
   ax.scatter([i-.06,i+.06],v,color=color,s=24)
   ax.hlines(v.mean(),i-.23,i+.23,color=color,lw=3)
   ax.set(xticks=[0,1],xticklabels=['Concatenated','Continuous'],xlim=(-.45,1.45))
  else:
   x=np.arange(3)+(i-.5)*.09
   ax.plot(x,v.mean(1),'-',lw=2.3,color=color)
   for j in [0,1]:ax.scatter(x,v[:,j],marker=['o','^'][j],facecolors='white',edgecolors=color,s=30,zorder=4)
   ax.set(xticks=range(3),xticklabels=['Intact','Random','Top first'],xlim=(-.22,2.22))
  if k in ['within','transfer']:ax.set(ylim=(15,77),ylabel='Accuracy (%)')
 if k in ['within','transfer','diff']:ax.axhline(0 if k=='diff' else 20,c='0.6',ls='--',lw=.9)
 ax.set_title(title,loc='left')
fig.legend([Line2D([],[],color=c,lw=2) for c in ['#305685','#B44B29']]+[Line2D([],[],marker=m,color='0.3',linestyle='none') for m in ['o','^']],['Concatenated trials','Continuous context','Seed 1','Seed 2'],loc='lower center',ncol=4)
export(fig,'pilot_context_review')

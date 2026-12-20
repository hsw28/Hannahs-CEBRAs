"""Check the pilot before making a five-rat compute decision."""
import pandas as pd,numpy as np
from pathlib import Path
p=Path('results/pilot')
v=pd.read_csv(p/'scores.csv')
g=pd.read_csv(p/'geometry.csv')
j=pd.read_csv(p/'provenance.csv')
assert len(j)==196 and len(g)==196 and len(v)==98 and v.rat.unique().tolist()==['rat0314']
ref=pd.read_csv('statistics/fig3_reference.csv').query("rat=='rat0314'")
assert len(ref)==20
s=v.groupby(['context','strategy','fraction','seed'])[['within','transfer','geometry']].mean()
s.groupby(level=[0,1,2]).agg(['mean','std']).to_csv(p/'seed_variability.csv')
b=v[v.fraction==0].groupby('context')[['within','transfer','geometry']].mean()
b['historical_geometry']=ref.geometry.mean();b['historical_sd']=ref.geometry.std()
b['difference']=b.geometry-b.historical_geometry;b.to_csv(p/'baseline_check.csv')
assert np.isfinite(j.loss).all()
prices=pd.read_csv('statistics/cost.csv')
prices['revised_hours']=prices.GPU_hours*(j.elapsed.median()/prices[prices.scope=='pilot'].historical_median_seconds.item())
prices.to_csv(p/'cost_projection.csv',index=False)
quality=v.merge(g,on='pair').merge(j,on=['pair','session'])
quality.groupby(['context','strategy','fraction','session'])[['elapsed','loss','dispersion','mean_distance','ratio','distinct','valid']].agg(['min','median','max']).to_csv(p/'optimization.csv')
print(b.to_string())
print('Undefined geometry:',v.undefined.sum(),'of',len(v))
print('Fewer than five distinct centroids:',(g.distinct<5).sum())
print('GPU hours',j.elapsed.sum()/3600,'Median fit in seconds',j.elapsed.median())
print('Projected full compute hours',prices[prices.scope=='full'].revised_hours.sum())

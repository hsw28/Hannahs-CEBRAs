"""In-memory synthetic outcomes only, for testing output schemas and downstream math."""
import os,sys,tempfile,subprocess
from pathlib import Path
import pandas as pd,numpy as np
from evaluate import analyze
from plots import export
from summarize import stat
root=Path.cwd()
with tempfile.TemporaryDirectory() as folder:
    for scope in ['pilot','full']:
        out=Path(folder)/'results'/scope;out.mkdir(parents=True)
        (Path(folder)/'figures').mkdir(exist_ok=True)
        v=pd.read_csv(root/'removal_subsets'/(scope+'.csv'))
        v['within']=.60-v.actual*.25+v.rep*.001;v['transfer']=.5-v.actual*.15
        v['geometry']=.8-v.actual*.7
        v.to_csv(out/'scores.csv',index=False)
        g=v[['pair']].drop_duplicates().copy();g['mean_distance']=.4;g['dispersion']=.2;g['ratio']=2
        g.to_csv(out/'geometry.csv',index=False)
        analyze(v,out)
        a=pd.read_csv(out/'auc.csv');s=a[(a.outcome=='within')&(a.left=='top_first')]
        assert np.allclose(s.drop_left,100*.25*v.groupby('rat').actual.max().loc[s.rat].values/2)
        if scope=='full':
            t=pd.read_csv(out/'tests.csv');assert t.n.eq(5).all() and t.family.eq('primary').sum()==6
        if scope=='pilot':
            subprocess.run([sys.executable,str(root/'scripts/curves.py'),scope],cwd=folder,check=True)
            q=pd.read_csv(out/'plot_group.csv')
            assert np.allclose(q[q.fraction==0].within_mean,.6)
        print(scope,'passed',flush=True)

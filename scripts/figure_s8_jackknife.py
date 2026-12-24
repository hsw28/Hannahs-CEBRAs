"""Recompute S8 using the original full-data, sample-split decoder summaries."""
from pathlib import Path
import csv
from itertools import product
import numpy as np
from scipy.stats import t, ttest_rel, ttest_ind
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
source = root.parent / 'data_eyeblink/geometry_preservation_outputs/cross_rat_latent_decoder_outputs/logreg_c01/combined_cross_rat_decoding_summary.csv'
out = root / 'outputs/figure_s8'
out.mkdir(exist_ok=True)
with source.open() as f:
    data = [r for r in csv.DictReader(f) if r['row_type']=='pair']
rats = sorted({r['train_rat'] for r in data})
assert len(rats)==5
groups = ['Across rats','Shuffled','Within rat']
bars, tests, omissions = [], [], []
fig, axes = plt.subplots(3,3,figsize=(8.6,8.8),layout='constrained')
plt.rcParams['svg.fonttype']='none'
plt.rcParams['pdf.fonttype']=42
for row,(comp,old_mean,old_p) in enumerate(zip(['A_to_A','A_to_B','B_to_B'],[.826,.819,.798],[6.61e-19,3.67e-16,2.50e-17])):
    rows = [r for r in data if r['comparison']==comp]
    pairs = {(r['train_rat'],r['test_rat']):r for r in rows}
    assert len(rows)==25 and set(pairs)==set(product(rats,repeat=2))
    real,shuffle = [np.array([[float(pairs[a,b][key+'_accuracy_mean']) for a in rats] for b in rats]) for key in ('real','shuffle')]
    def scores(ids):
        x,y = (m[np.ix_(ids,ids)] for m in (real,shuffle))
        off = ~np.eye(len(ids),dtype=bool)
        return x[off],y[off],x.diagonal()
    full = scores(np.arange(5))
    assert round(full[0].mean(),3)==old_mean and np.isclose(ttest_rel(*full[:2]).pvalue,old_p,rtol=.003,atol=0)
    print(comp,'original within p',ttest_ind(full[0],full[2]).pvalue,ttest_ind(full[0],full[2],equal_var=False).pvalue)
    means = np.array([x.mean() for x in full])
    leave = np.array([[x.mean() for x in scores(np.delete(np.arange(5),i))] for i in range(5)])
    omissions.extend((comp,r,*v) for r,v in zip(rats,leave))
    def se(v):
        return np.sqrt(.8*np.sum((v-v.mean(axis=0))**2,axis=0))
    errors = se(leave)
    bars.extend((comp,*v) for v in zip(groups,means,errors))
    for col,m in enumerate((real,shuffle)):
        ax = axes[row,col]
        ax.imshow(m,vmin=0,vmax=1,cmap='Blues')
        for i,j in np.ndindex(m.shape):
            ax.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if m[i,j]>.58 else 'black')
        ax.set(xticks=range(5),yticks=range(5),xticklabels=range(1,6),yticklabels=range(1,6),xlabel='Train rat',ylabel='Test rat')
        if row==0: ax.set_title(['Actual accuracy','Shuffled accuracy'][col])
        if col==0: ax.set_ylabel(comp.replace('_to_',' → ')+'     Test rat')
    ax = axes[row,2]
    ax.bar(range(3),means,yerr=errors,capsize=3,color=['#28799A','#B8C1C7','#E5A253'])
    ax.set(xticks=range(3),xticklabels=['Across\nrats','Shuffled','Within\nrat'],ylim=(0,1.31),yticks=np.arange(0,1.01,.2))
    ax.tick_params(labelsize=9)
    ax.spines[['top','right']].set_visible(False)
    if row==0: ax.set_title('Mean accuracy ± SE')
    for k in (1,2):
        d = means[0]-means[k]
        s = se(leave[:,0]-leave[:,k])
        p = 2*t.sf(abs(d/s),4)
        h = t.ppf(.975,4)*s
        tests.append((comp,groups[0],groups[k],d,s,d-h,d+h,d/s,4,p))
        y = .92+.14*k
        ax.plot([0,0,k,k],[y-.025,y,y,y-.025],color='black',lw=.9)
        ax.text(k/2,y,'***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'n.s.',ha='center',va='bottom',fontsize=9)
for name,header,values in [('contrasts','comparison,first,second,difference,jackknife_se,ci_low,ci_high,t,df,p_unadjusted',tests),('bars','comparison,group,mean,jackknife_se',bars),('omissions','comparison,omitted,across,shuffle,within',omissions)]:
    with (out/(name+'.csv')).open('w') as f:
        writer = csv.writer(f)
        writer.writerow(header.split(','))
        writer.writerows(values)
for ext in ['pdf','svg','png']:
    fig.savefig(out/('Figure_S8.'+ext),dpi=160)

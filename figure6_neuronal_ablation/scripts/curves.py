"""Plot only complete production summaries. Reuse the single baseline for each strategy."""
import sys
from plots import *
from evaluate import analyze
scope=sys.argv[1]
assert scope in ['pilot','full']
root=Path('results')/scope
dat=pd.read_csv(root/'scores.csv')
animal=pd.read_csv(root/'animals.csv')
qc=pd.read_csv(root/'geometry.csv')
styles=dict(top_first=('#D55E00','-','Top first'),bottom_first=('#0072B2','--','Bottom first'),random=('#666666',':','Random'),activity_matched=('#009E73','-.','Activity matched'),activity_first=('#CC79A7','--','Activity first'))
metrics=['within','transfer','geometry']
titles=['A(n) held out','A(n) → B(1)','Geometry preservation']
lines=[]
for (rat,context),a in animal.groupby(['rat','context']):
    for st in styles:
        sub=a[a.strategy==st]
        if sub.empty:continue
        lines.append(pd.concat([a[a.strategy=='baseline'].assign(strategy=st),sub]))
t=pd.concat(lines); t.to_csv(root/'plot_by_rat.csv',index=False)
g=t.groupby(['context','strategy','fraction'])[metrics].agg(['mean','sem','count'])
g.columns=['_'.join(k) for k in g.columns];g=g.reset_index()
g.to_csv(root/'plot_group.csv',index=False)
def draw(ax,j,context='concat',rat=None):
    m=metrics[j]
    for st,(color,style,label) in styles.items():
        if st=='activity_first':continue
        q=(g if rat is None else t[t.rat==rat])
        v=q[(q.context==context)&(q.strategy==st)].sort_values('fraction')
        if v.empty:continue
        x=v.fraction.values*100
        y=v[m+'_mean' if rat is None else m].values
        if rat is None:
            if not v[m+'_count'].eq(animal.rat.nunique()).all():raise ValueError('Missing estimates, review undefined geometry')
            se=v[m+'_sem'].fillna(0).values
            ax.fill_between(x,y-se,y+se,color=color,alpha=.12)
        ax.plot(x,y,ls=style,c=color,lw=1.8,marker='o',ms=3,label=label)
    ax.axhline(.2 if j<2 else 0,color='0.5',ls='--',lw=1)
    ax.set(xlabel='Neurons removed (%)',xticks=[0,10,25,50,75] if context=='concat' else [0,50],ylabel='Balanced accuracy' if j<2 else 'Spearman ρ')
    ax.set_title(titles[j]+(' · '+rat if rat else ''),loc='left')
    if j<2:ax.set_ylim(-.05,1.08)
for ctx in ['concat','continuous']:
    fig,axs=plt.subplots(1,3,figsize=(11,3.9),layout='constrained')
    for j,ax in enumerate(axs):
        draw(ax,j,ctx)
        if ctx=='concat':
            single,b=plt.subplots(figsize=(4,3.6),layout='constrained');draw(b,j);b.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2)
            export(single,scope+'_'+'cde'[j]);plt.close(single)
    axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=4)
    fig.suptitle(('Rat 4 pilot' if scope=='pilot' else 'Five rats, mean ± SEM')+'   /   '+ctx)
    export(fig,scope+'_'+ctx);plt.close(fig)
fig,axs=plt.subplots(animal.rat.nunique(),3,squeeze=False,figsize=(11,3.3*animal.rat.nunique()),layout='constrained')
for axes,rat in zip(axs,animal.rat.unique()):
    for j,ax in enumerate(axes):draw(ax,j,rat=rat)
axs[-1,1].legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=4);export(fig,scope+'_individual');plt.close(fig)
p=dat.merge(qc,on='pair');p.to_csv(root/'geometry_joined.csv',index=False)
fig,axs=plt.subplots(2,3,figsize=(11,7),layout='constrained')
for i,m in enumerate(metrics):
    for rat,v in pd.read_csv(root/'targeted.csv').query('outcome==@m').groupby('rat'):
        axs[0,i].plot(['Place','Random','Matched'],v.change,'o-',color=pal[rat])
    axs[0,i].set_title(titles[i]);axs[0,i].set_ylabel('Change (pp)' if i<2 else 'Change in ρ')
    metric=['mean_distance','dispersion','ratio'][i]
    for st,(c,ls,label) in styles.items():
        q=p[(p.context=='concat')&p.strategy.isin([st,'baseline'])].groupby(['rat','fraction'])[metric].mean().groupby('fraction').mean()
        axs[1,i].plot(q.index*100,q.values,c=c,ls=ls,label=label)
    axs[1,i].set(xlabel='Neurons removed (%)',ylabel=metric.replace('_',' '))
axs[1,1].legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=3);export(fig,scope+'_quality')

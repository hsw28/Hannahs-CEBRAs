import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from common import RATS
plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.titlepad':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#465261','text.color':'#162737','axes.labelcolor':'#162737','legend.frameon':False,'legend.fontsize':8,'lines.markersize':5})
colors=['#3471B4','#CB5E36','#E4B446','#76358A','#82AB51']
names=['Decoder','Temporal r','Selectivity','Covariance']
order=['decoder','temporal','selectivity','covariance']
rats=list(RATS);pal=dict(zip(rats,colors))
def read(k):return pd.read_csv('statistics/'+k+'.csv')
def export(fig,name):
    for ext in ['svg','pdf','png']:fig.savefig('figures/'+name+'.'+ext,bbox_inches='tight',dpi=250,facecolor='white')
def legend(fig):
    fig.legend([Line2D([],[],marker='o',lw=1.7,c=c) for c in colors+['black']],['Rat '+str(i+1) for i in range(5)]+['Rat mean'],loc='lower center',ncol=6,bbox_to_anchor=(.5,.005))
def pair(ax,arr,ticks,title,unit,ref=None):
    x=np.arange(len(ticks));a=np.array(arr)
    for c,row in zip(colors,a):ax.plot(x,row,'o-',c=c,lw=1.25,alpha=.94)
    ax.plot(x,np.nanmean(a,0),'o-',c='black',lw=2,ms=6)
    if ref is not None:ax.axhline(ref,ls='--',lw=1,color='#78848d',zorder=0)
    ax.set(xticks=x,xticklabels=ticks,xlim=(-.23,len(x)-.77),ylabel=unit);ax.set_title(title,loc='left')
    if len(ticks)>3:ax.tick_params(axis='x',labelsize=8,rotation=20)
def panels(funcs,file):
    fig,axs=plt.subplots(2,3,figsize=(12,7.1))
    fig.subplots_adjust(left=.065,right=.975,top=.935,bottom=.165,wspace=.37,hspace=.59)
    for ax,(fn,func) in zip(axs.flat,funcs):
        func(ax)
        single,b=plt.subplots(figsize=(4,3.2),layout='constrained');func(b);export(single,fn);plt.close(single)
    legend(fig);export(fig,file);plt.close(fig)
neurons=pd.read_csv('rankings/neurons.csv') if Path('rankings/neurons.csv').exists() else None
r=read('reliability') if Path('statistics/reliability.csv').exists() else None
def metric(k):return r.pivot(index='rat',columns='method',values=k).loc[rats,order]
def dist(ax):
    for i,rat in enumerate(rats):
        u=neurons[neurons.rat==rat].decoder.sort_values()
        ax.step(u,np.arange(1,len(u)+1)/len(u),color=colors[i])
    ax.axvline(.2,color='gray',ls='--',lw=1)
    ax.set(xlabel='Single-cell balanced accuracy',ylabel='Cumulative fraction')
    ax.set_title('a   Individual neurons',loc='left')
def pairedmean(ax):
    d=read('distribution')
    pair(ax,d[['shuffled','mean']],['Shifted','Observed'],'b   Out-of-fold decoding','Balanced accuracy',.20)
def gen(ax):
    pair(ax,r[r.method=='selectivity'][['low','middle','high']],['Bottom','Middle','Top'],'f   Independent test of selectivity','Decoding accuracy by decile',.2)
def enrich(ax):
    q=read('sensitivity');q=q[(q.method=='selectivity')&(q.pct==10)]
    pair(ax,np.c_[q[q['mode']=='mask'].expected,q[q['mode']=='task_rate_strata'].expected,q[q['mode']=='mask'].observed],['All cells','Rate-matched','Top 10%'],'c   Place-cell enrichment','Place-cell fraction')
def activity(ax):
    q=read('activity');q=q[q.method=='decoder']
    pair(ax,q[['task_hz','non_task_hz','running_nontask_event_rate']],['Task','Non-task','Running¹'],'b   Event rate and decoding','Spearman ρ',0)
    ax.set_xlabel('¹ Running outside the task')
def place(ax):
    p=read('place');p=p[p.metric=='percentile'].pivot(index='rat',columns='place',values='mean')
    pair(ax,p,['Non-place','Place'],'a   Decoding by cell class','Mean decoding percentile')
def adjust(ax):
    p=read('activity');p=p[p.method=='decoder']
    pair(ax,p[['spatial_mi','partial_MI']],['Spatial MI','Rate-adjusted'],'d   Spatial MI and decoding','Rank correlation',0)
def curve(ax,kind):
    for rat,t in read('binned').groupby('rat'):
        v=t[t.kind==kind];ax.plot(v.x,v.decoder,'o-',color=pal[rat],lw=1.25)
    ax.set(xlabel='Task events / s' if kind=='task_hz' else 'Spatial mutual information',ylabel='Mean decoding accuracy')
    ax.set_title('e   Task activity bins' if kind=='task_hz' else 'f   Spatial information bins',loc='left')
    ax.axhline(.20,ls='--',lw=1,color='gray')
def supplement():
    labs=order+['permutation_importance','task_hz','non_task_hz','spatial_mi']
    text=names+['CEBRA','Task rate','Non-task rate','Spatial MI']
    mat=np.eye(len(labs))
    for row in read('agreement').itertuples():
        if row.left in labs and row.right in labs:
            i,j=labs.index(row.left),labs.index(row.right)
            if row.rat==rats[0]:mat[i,j]=0
            mat[i,j]+=row.rho/5;mat[j,i]=mat[i,j]
    pd.DataFrame(mat,index=text,columns=text).to_csv('statistics/heatmap.csv')
    fig,ax=plt.subplots(figsize=(5,5),layout='constrained')
    ax.imshow(mat,cmap='RdBu_r',vmin=-1,vmax=1)
    for (i,j),x in np.ndenumerate(mat):ax.text(j,i,f'{x:.2f}',ha='center',va='center',color='white' if abs(x)>.55 else 'black',fontsize=8)
    ax.set(xticks=range(8),yticks=range(8),yticklabels=text,title='Mean within-rat Spearman correlation')
    ax.set_xticklabels(text,rotation=40,ha='right');export(fig,'A_agreement');plt.close(fig)
    fig,axs=plt.subplots(1,4,figsize=(12,3.2),sharey=True,layout='constrained')
    for ax,m,title in zip(axs,order,names):
        for rat,g in read('selection').query('method==@m').groupby('rat'):
            ax.scatter(g.task_hz,g.selection_frequency,c=pal[rat],s=8,alpha=.56,edgecolors='none')
        ax.set(xlabel='Task events / s',title=title)
    axs[0].set_ylabel('Top-decile selection frequency');export(fig,'A_selection_activity');plt.close(fig)
def examples():
    ex=read('examples')
    for rat,s in ex.groupby('rat'):
        fig,ax=plt.subplots(4,4,figsize=(11,8.8),gridspec_kw={'width_ratios':[1.5,1,1.5,1]},layout='constrained')
        for i,p in enumerate([95,75,50,10]):
            f=s[s.percentile==p];cell=neurons[(neurons.rat==rat)&(neurons.registered_row==f.id.iloc[0])].iloc[0]
            pc='unclassified' if pd.isna(cell.place_cell) else ('place' if cell.place_cell else 'non-place')
            for j,session in enumerate(['An','B1']):
                a,b=ax[i,2*j:2*j+2]
                z=f[f.session==session][['f'+str(k) for k in range(10)]].values
                time=np.arange(10)/7.5
                a.imshow(z,aspect='auto',extent=(-1/15,19/15,len(z)+.5,.5),interpolation='none',cmap='viridis')
                b.plot(time,z.mean(0),c=pal[rat],lw=2);b.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
                for u in [a,b]:
                    for l,h,c in [(0,.25,'#3471B4'),(.75,.85,'#CB5E36')]:
                        u.axvspan(l,h,color=c,alpha=.13)
                        for v in [l,h]:u.axvline(v,ls=':',lw=.8,color='white' if u==a else c)
                    u.set(xlim=(-1/15,19/15),xticks=[0,.5,1])
                    if i==3:u.set_xlabel('Time from CS (s)')
                if j==0:a.set_ylabel(f'Cell {int(cell.registered_row)} · {pc}\nHeld-out trial')
                a.set_title(('A(n)' if j==0 else 'B(1)')+f'   ·   p{p}',loc='left')
                b.set_title(f'{cell.decoder:.1%} decoded' if j==0 else f'{cell.task_hz:.2f} Hz in A(n)',loc='left')
        fig.suptitle('Rat '+str(rats.index(rat)+1)+'   |   Held-out traces and means     ·     CS 0–0.25 s     ·     US 0.75–0.85 s\nTraining decoder percentile targets   •   Color range scaled within each raster   •   Mean trace in source units',fontsize=11)
        export(fig,'b_examples_'+rat);plt.close(fig)
def schematic():
    fig,ax=plt.subplots(figsize=(12,2.1));ax.axis('off')
    for i,(title,msg) in enumerate([('Register','Match CA1 cells\nacross A(n) and B(1)'),('Rank','A(n) training trials\nPhase selectivity'),('Remove','Same cells in both\nsessions, 0–75%'),('Retrain','Separate 2D CEBRA fits\non training trials'),('Test','Held-out decoding and\ncentroid geometry')]):
        x=.01+.204*i
        ax.text(x,.75,str(i+1)+'   '+title,weight='bold',color='#185469',fontsize=12,transform=ax.transAxes)
        ax.text(x,.43,msg,linespacing=1.45,transform=ax.transAxes)
        if i<4:ax.text(x+.17,.73,'→',fontsize=14,transform=ax.transAxes)
    ax.text(.01,.08,'Whole trials split within session    /    50% training    •    50% held out    /    Only A(n) training activity determines rank',transform=ax.transAxes,color='#51626b')
    export(fig,'a_design');plt.close(fig)
if __name__=='__main__':
    panels([('A_distribution',dist),('A_shuffle',pairedmean),('A_stability',lambda a:pair(a,metric('rho'),names,'c   Independent rankings','Spearman ρ',0)),('A_top10',lambda a:pair(a,metric('top10'),names,'d   Top 10% overlap','Fraction recovered',metric('top10_expected').values.mean())),('A_top25',lambda a:pair(a,metric('top25'),names,'e   Top 25% overlap','Fraction recovered',metric('top25_expected').values.mean())),('A_generalization',gen)],'Ranking_validation')
    panels([('f_place',place),('g_correlations',activity),('C_enrichment',enrich),('C_adjustment',adjust),('g_rate',lambda a:curve(a,'task_hz')),('C_spatial',lambda a:curve(a,'spatial_mi'))],'Cell_characterization')
    supplement();examples();schematic()

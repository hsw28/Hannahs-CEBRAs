from plots import *
import os
from scipy.stats import rankdata
from matplotlib.transforms import Bbox
out=Path('results/full')
curves=pd.read_csv(out/'plot_group.csv')
fig=plt.figure(figsize=(11.8,11.2))
fig.text(.057,.962,'Neuronal contributions to conserved task-related population geometry',fontsize=16,weight='bold')
def title(x,y,l,t):
    fig.text(x,y,l,fontsize=15,weight='bold',va='center')
    fig.text(x+.027,y,t,fontsize=11,weight='bold',va='center')
title(.035,.92,'a','Rank and retrain on complete trials')
for j,(t,u) in enumerate([('Register','660 CA1 cells\n5 rats, A(n) and B(1)'),('Rank','Phase selectivity\nA(n) training trials'),('Remove','0–75% of cells\nSame IDs in A and B'),('Retrain',os.environ.get('CEBRA_OUTPUT_COORDINATES','2')+' CEBRA coordinates\nRetained cells only'),('Evaluate','Held-out decoding\nand centroid geometry')]):
    x=.062+j*.188
    fig.text(x,.883,t,color='#17665f',weight='bold',size=11)
    fig.text(x,.843,u,size=9,linespacing=1.4)
    if j<4:fig.text(x+.148,.863,'→',fontsize=16,color='#718895')
title(.035,.802,'b','Held-out calcium traces   ·   Rat 4')
fig.text(.49,.797,'CS  0–0.25 s',color='#2868A2');fig.text(.6,.797,'US  0.75–0.85 s',color='#BE4E27')
fig.text(.75,.797,'Shading shows trial SEM',color='#51626b')
z=np.load('results/rat0314.npz');rows=[];place=[];rates=[]
for rat,d in neurons.groupby('rat'):
    d=d.reset_index(drop=True);d['pct']=(rankdata(d.selectivity)-1)*100/(len(d)-1)
    for pc in (0,1):
        sub=d[d.place_cell==pc]
        place.append(dict(rat=rat,place=pc,n=len(sub),pct=sub.pct.mean()))
    for _,h in d.groupby(pd.qcut(d.task_hz,5,duplicates='drop'),observed=True):
        rates.append(dict(rat=rat,hz=h.task_hz.mean(),pct=h.pct.mean(),n=len(h)))
    if rat!='rat0314':continue
    for i,target in enumerate([95,10]):
        id=(d.pct-target).abs().idxmin()
        for j,ss in enumerate(['An','B1']):
            v=z[ss][z[ss+'te'],:,id].astype(float)
            a=fig.add_axes([.079+.236*(2*i+j),.638,.172,.105])
            time=np.arange(10)/7.5
            avg=v.mean(0);sem=v.std(0,ddof=1)/np.sqrt(len(v))
            for k,y in enumerate(avg):rows.append(dict(cell=id+1,session=ss,target=target,percentile=d.pct[id],time=time[k],mean=y,sem=sem[k]))
            for lo,hi,c in [(0,.25,'#2868A2'),(.75,.85,'#BE4E27')]:a.axvspan(lo,hi,color=c,alpha=.14)
            a.plot(time,avg,c=colors[3]);a.fill_between(time,avg-sem,avg+sem,color=colors[3],alpha=.16)
            a.set(xticks=[0,.5,1],xlabel='Time from CS (s)',xlim=(-.04,1.24))
            a.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useOffset=False)
            if i+j==0:a.set_ylabel('Calcium (a.u.)')
            a.set_title(f'Cell {id+1} · P{target} · '+['A(n)','B(1)'][j],size=9,pad=12,loc='right')
for table,name in [(rows,'example_profiles'),(place,'place_percentiles'),(rates,'activity_bins')]:pd.DataFrame(table).to_csv(out/(name+'.csv'),index=False)
styles=[('top_first','#D55E00','-','Most selective first'),('bottom_first','#0072B2','--','Least selective first'),('random','#666666',':','Random'),('activity_matched','#009E73','-.','Activity matched')]
for j,(key,ttl) in enumerate(zip(['within','transfer','geometry'],['Held-out A(n)','Transfer to B(1)','Geometry preservation'])):
    title(.035+j*.32,.555,'cde'[j],ttl)
    a=fig.add_axes([.088+j*.32,.356,.244,.172])
    for st,col,ls,label in styles:
        v=curves[curves.strategy==st];x=v.fraction.to_numpy()*100
        y=v[key+'_mean'].to_numpy();e=v[key+'_sem'].to_numpy()
        a.plot(x,y,color=col,ls=ls,marker='o',ms=3,lw=1.8,label=label)
        a.fill_between(x,y-e,y+e,color=col,alpha=.10)
    a.axhline(.2 if j<2 else 0,c='#87969e',ls='--',lw=.85)
    a.set(xticks=[0,10,25,50,75],ylim=(.155,.705) if j<2 else (-.05,1),xlabel='Neurons removed (%)',ylabel='Balanced accuracy' if j<2 else 'Spearman ρ')
    if j<2:a.yaxis.set_major_formatter(PercentFormatter(1))
fig.legend(*a.get_legend_handles_labels(),ncol=4,loc='center',bbox_to_anchor=(.5,.293),fontsize=9)
title(.035,.253,'f','Spatial classification')
title(.39,.253,'g','Task activity and phase selectivity')
a,b,c=[fig.add_axes([x,.08,w,.145]) for x,w in [(.092,.226),(.454,.263),(.797,.158)]]
pp=pd.DataFrame(place).pivot(index='rat',columns='place',values='pct')
pair(a,pp,['Non-place','Place'],'','Selectivity percentile')
for rat,d in pd.DataFrame(rates).groupby('rat'):
    b.plot(d.hz,d.pct,'o-',color=pal[rat],lw=1.5)
b.set(xlabel='Training task events / s',ylabel='Selectivity percentile')
v=read('activity').query("method=='selectivity'").task_hz.values
c.axhline(0,c='0.6',lw=.8);c.scatter(range(1,6),v,c=colors,s=36)
c.axhline(v.mean(),c='black',lw=1.8);c.set(xticks=range(1,6),xlabel='Rat',ylabel='Spearman ρ',xlim=(.5,5.5))
legend(fig)
export(fig,'Figure6')
for k,rect in dict(a=(0,.825,1,.95),b=(0,.58,1,.82),f=(0,.035,.35,.274),g=(.365,.035,1,.274)).items():
    x,y,u,w=rect
    for ext in ['pdf','svg','png']:fig.savefig('figures/Figure6_'+k+'.'+ext,dpi=250,bbox_inches=Bbox.from_extents(x*11.8,y*11.2,u*11.8,w*11.2))

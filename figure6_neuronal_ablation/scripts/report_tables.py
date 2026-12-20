from summarize import *
r=pd.read_csv('statistics/reliability.csv')
d=pd.read_csv('statistics/distribution.csv')
n=pd.read_csv('rankings/neurons.csv')
out=[]
for name,x in r.groupby('method'):
    for field,diff in [('top10 excess',x.top10-x.top10_expected),('top25 excess',x.top25-x.top25_expected),('top vs bottom decoding',x.high-x.low),('top vs middle decoding',x.high-x.middle)]:
        out.append(dict(method=name,contrast=field,**stat(diff)))
t0=pd.DataFrame(out);t0['holm']=t0.groupby('contrast').p.transform(holm);save('validation_contrasts',t0)
save('ranking_summary',r.groupby('method',as_index=False).mean(numeric_only=True))
save('decoding_test',[dict(contrast='real minus shifted',**stat(d['mean']-d.shuffled))])
print(t0[t0.method=='selectivity'].to_string(index=False))
print(d[['mean','shuffled','below','exact_chance']].mean(),n.event_count.eq(0).sum())
print(pd.read_csv('statistics/fig3_reference.csv').groupby('rat').geometry.agg(['mean','std']))

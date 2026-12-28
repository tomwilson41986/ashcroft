"""data-i4: share of the model's 2026 three-class log loss from void rows and from single races; snapshots a day; LTP daily change."""
import numpy as np, pandas as pd
D='review/data/'
t=pd.read_parquet(D+'antepost_turnup/turnup_test_predictions.parquet'); mk=pd.read_parquet(D+'antepost_phase0/historic_markets.parquet').set_index('market_id')
c={'lost':0,'ran':1,'void':2}; P=t[['model_lost','model_ran','model_void']].values; l=-np.log(P[np.arange(len(t)),t.y.map(c)]); t['l']=l
print('log loss',l.mean().round(4),'void share of rows',(t.y=='void').mean().round(3),'of loss',(l[t.y=='void'].sum()/l.sum()).round(3)); g=t.groupby('market_id').l.sum().sort_values(ascending=False); print([(mk.market_name[m],round(v/l.sum(),3)) for m,v in g.head(4).items()])
b=pd.read_parquet(D+'antepost_phase0/recorded_books.parquet'); b=b[(b.status=='OPEN')&(b.runner_status=='ACTIVE')&(pd.to_numeric(b.last_traded)>=1.01)&b.back1.notna()&(b.lay1<1000)]; print('polls per market-day',b.groupby(['market_id','day']).polled_utc.nunique().value_counts().to_dict(),'days',b.day.nunique())
x=b.drop_duplicates(['market_id','selection_id','day']).sort_values('day'); q=x.groupby(['market_id','selection_id']); nd=(pd.to_datetime(q.day.shift(-1))-pd.to_datetime(x.day)).dt.days==1; print('LTP changed next day, two-sided',(q.last_traded.shift(-1)[nd]!=x.last_traded[nd]).mean().round(3),int(nd.sum()))
print('runner_total_matched > 0 rows',(pd.to_numeric(b.runner_total_matched)>0).sum())
r=pd.read_parquet(D+'antepost_phase0/historic_runners.parquet'); r['nm']=r.market_id.map(mk.market_name); r['yr']=r.race_date.str[:4]
for n in('Ayr Gold Cup','Royal Hunt Cup','Stewards Cup','Chester Cup','Wokingham'): z=r[r.nm.str.contains(n)]; print(n,{(y): f"{(k.final_status=='REMOVED').sum()}/{len(k)}" for y,k in z.groupby('yr')})

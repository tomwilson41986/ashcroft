"""Read 1 of us-tom-model-v2-1224, recomputed from the stored prices: version 2 against version 1 and the BSP.

python tom_v2_read1_check.py <tom_v2_oos.parquet, us-tom-v2 run 51596032449> <tom_oos.parquet, us-tom-model run 48313733267>
"""
import sys

import numpy as np
import pandas as pd

v = pd.read_parquet(sys.argv[1])
u = pd.read_parquet(sys.argv[2])
k=['market_id','selection_id']
print('dups',v.duplicated(k).sum(),u.duplicated(k).sum())
d=v[v.scored].merge(u[k+['p_tom_blind','won','bsp']],on=k,suffixes=('','_u'))
print('won mismatch',(d.won!=d.won_u).sum(),'bsp mismatch',(abs(d.bsp-d.bsp_u)>1e-4).sum())
n=v[v.scored].groupby('market_id').size();m=d.groupby('market_id').size();w=d.groupby('market_id').won.sum()
ok=m.index[(m==n.reindex(m.index))&(w==1)];d=d[d.market_id.isin(ok)].copy()
for c in ['p_v2','p_tom_blind']: d[c]/=d.groupby('market_id')[c].transform('sum')
d['p_bsp']=1/d.bsp; d['p_bsp']/=d.groupby('market_id').p_bsp.transform('sum')
W=d[d.won==1].set_index('market_id')
L=pd.DataFrame({c:-np.log(W[c]) for c in ['p_v2','p_tom_blind','p_bsp']});L['q']=pd.PeriodIndex(pd.to_datetime(W.meeting_date),freq='Q').astype(str)
print(len(L),L[['p_v2','p_tom_blind','p_bsp']].mean())
g=L.groupby('q').agg(n=('p_v2','size'),v2=('p_v2','mean'),v1=('p_tom_blind','mean'),bsp=('p_bsp','mean'));g['v2_v1']=g.v2-g.v1;g['v2_bsp']=g.v2-g.bsp;print(g.round(4))
gap=(L.p_tom_blind.mean()-L.p_v2.mean())/(L.p_tom_blind.mean()-L.p_bsp.mean());print('share of v1-BSP gap closed',gap)
for c in ['p_v2','p_tom_blind']:print(c,'sd log',np.log(d[c]).std(),'max p',d[c].max(),'top pick won',d.loc[d.groupby('market_id')[c].idxmax()].won.mean())
print('bsp top won',d.loc[d.groupby('market_id').p_bsp.idxmax()].won.mean())
print('----')
rng=np.random.default_rng(7)
def ci(x): 
    x=np.asarray(x);b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(1000)];return round(x.mean()*1000,1),np.round(np.percentile(b,[5,95])*1000,1),len(x)
L['date']=pd.to_datetime(W.meeting_date);L['track']=W.track;L['f']=d.groupby('market_id').size();L['g']=L.p_v2-L.p_tom_blind
print('live-collected',ci(L[L.date>='2026-11-18'].g)); print('before',ci(L[L.date<'2026-11-18'].g))
t=L.groupby('track').agg(n=('g','size'),g=('g','mean'));t=t[t.n>=300];print('tracks',len(t),'better',(t.g<0).sum());print((t.assign(g=t.g*1000)).sort_values('g').round(1).iloc[[0,1,2,-3,-2,-1]])
print('field',L.groupby(pd.cut(L.f,[0,6,8,10,20])).g.agg(['size','mean']))
print('races won-winner BSP band');print(L.assign(b=pd.cut(W.bsp,[1,3,6,12,30,1001])).groupby('b')[['p_v2','p_tom_blind','p_bsp']].mean().round(3))

import sys; sys.path.insert(0,'scratch/rt'); from lib import *; import time
from us.blocks import rating as R; from betfair_prices import normalise_horse as nh
d=pd.read_parquet(P); d['horse_norm']=d.horse.map(nh); d=d[['market_id','selection_id','meeting_date','track','horse_norm','bsp','won','p_norm','p_tom_blind']]; t0=time.time(); o=R.build(d,{'history':d}); print('rows in',len(d),'out',len(o),'dupes',o.duplicated(R.KEYS).sum(),'nulls',o.isna().sum()[o.isna().sum()>0].to_dict(),'secs',round(time.time()-t0,1))
K=pd.read_pickle('rat_keys.pkl'); K['old']=np.load('rat_best.npy')[:,0]; m=o.merge(K,on=R.KEYS); df=(m.rt_rating-m.old).abs(); print('v research rating: corr',np.corrcoef(m.rt_rating,m.old)[0,1],'share within 1e-6',(df<1e-6).mean())
x=pd.concat([d.reset_index(drop=True),o.drop(columns=R.KEYS)],axis=1); x['date']=pd.to_datetime(x.meeting_date); x=x[x.groupby('market_id').won.transform('sum')==1]; x['g']=pd.factorize(x.market_id)[0]; x['T']=np.log(x.p_tom_blind); x['deb']=(x.rt_weight<.01)*1.
f=((x.date>='2024-07-01')&(x.date<'2025-10-01')).to_numpy(); t=(x.date>='2025-10-01').to_numpy(); g=x.g.to_numpy(); w=x.won.to_numpy()
def go(c): Z=x[c].to_numpy(); b,_=clogit(Z[f],pd.factorize(g[f])[0],w[f],ridge=1); return wll(logp(Z[t]@b,pd.factorize(g[t])[0]),w[t])
a=go(['T']); 
for c in (['T','rt_rating','deb'],['T','rt_rating','deb','rt_fast','rt_slow','rt_result','rt_track_ae']): print(c[1:],'Tom + block v Tom, mnats',np.round(np.array(boot(go(c)-a))*1000,2),'races',len(a))

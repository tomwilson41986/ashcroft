"""(a) stage-day base rate for external-I2; (b) hold v cross with my own improved P(ran) picks; (c) SP lay fallback: paired difference; no selection."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
B='review/'; D=B+'data/'
r=pd.read_parquet(D+'antepost_phase0/historic_runners.parquet'); m=pd.read_parquet(D+'antepost_phase0/historic_markets.parquet')[['market_id','market_name']]; r=r.merge(m,on='market_id'); r['mo']=pd.to_datetime(r.marked_out_at,utc=True,format='mixed')
st={'King George':('2025-12-26',['2025-11-25','2025-12-09','2025-12-20']),'Welsh':('2025-12-27',['2025-11-25','2025-12-09','2025-12-22']),'Coral Gold':('2025-11-29',['2025-10-28','2025-11-11','2025-11-24']),'Betfair Chase':('2025-11-22',['2025-11-04','2025-11-17']),'Paddy Power Gold':('2025-11-15',['2025-10-28','2025-11-10']),'Tingle':('2025-12-06',['2025-11-18','2025-12-01'])}
exp=n=0
for k,(d,s) in st.items():
    g=r[r.market_name.str.contains(k)&r.race_date.eq(d)]; ok={(pd.Timestamp(x)+pd.Timedelta(days=i)).date() for x in s for i in(0,1)}
    for a in g[g.mo.notna()].first_seen:
        days=pd.date_range(pd.Timestamp(a).date(),pd.Timestamp(d)); exp+=np.mean([x.date() in ok for x in days]); n+=1
print('mark-outs',n,'expected on stage days by chance',round(exp,1))
o=pd.read_parquet(B+'verify_edge/v1.parquet'); p=pd.read_parquet(D+'antepost_turnup/turnup_panel.parquet'); p=p[p.race_date<='2025-12-31']; p['A']=np.exp(p.log_ltp)
last=p.sort_values('days_out').drop_duplicates(['market_id','selection_id'])[['market_id','selection_id','A','marked_out','days_out']].rename(columns=dict(A='X',marked_out='mo2',days_out='dx'))
net=lambda x:np.where(x>0,x*.98,x); E=np.array([.97,.985,.965,.92,.93,.70]); La=np.array([1/.80,1/.79,1/.78,1/.76,1/.70,1/.61]); ix=lambda a:np.searchsorted([3,5,10,20,50],a)
def bt(x,g,n=3000):
    u,i=np.unique(g,return_inverse=True); s=np.bincount(i,x); c=np.bincount(i); k=np.random.default_rng(3).integers(0,len(u),(n,len(u))); q=s[k].sum(1)/c[k].sum(1); return '%+.4f [%+.4f,%+.4f]'%(x.mean(),*np.quantile(q,[.05,.95]))
for c in('c_ran','n_ens'):
  for th in(.6,.7,.8):
    d=o[o.days_out.between(14,60)&(o[c]>=th)].sort_values('days_out',ascending=False).drop_duplicates(['market_id','selection_id']).merge(last,on=['market_id','selection_id']); a=d.A.values*E[ix(d.A.values)]
    h=np.where(d.y=='ran',net(a/d.bsp-1),np.where(d.y=='void',0,-1.)); hx=((d.mo2==0)&d.X.notna()&(d.dx<d.days_out)).values; X=np.where(hx,d.X,2.); cr=np.where(d.y=='void',0,np.where(hx,net(a/(X*La[ix(X)])-1),h)); hl=np.where(d.y=='ran',net(d.A/d.bsp-1),np.where(d.y=='void',0,-1.))
    print(c,th,len(d),d.market_id.nunique(),'ran',round(d.ran.mean(),3),'hold',bt(h,d.market_id.values),'cross',bt(cr,d.market_id.values),'hold-cross',bt(h-cr,d.market_id.values),'hold at LTP',bt(hl,d.market_id.values))
print('variants 12')

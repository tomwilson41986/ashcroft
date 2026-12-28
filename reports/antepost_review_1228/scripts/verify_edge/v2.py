import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score; from sklearn.linear_model import LogisticRegression
O='review/verify_edge/'; o=pd.read_parquet(O+'v1.parquet').reset_index(drop=True)
def bt(x,g,w=None,n=3000,seed=3):
    x=np.asarray(x,float); w=np.ones(len(x)) if w is None else np.asarray(w,float); u,i=np.unique(g,return_inverse=True); s=np.bincount(i,x*w); c=np.bincount(i,w); k=np.random.default_rng(seed).integers(0,len(u),(n,len(u))); q=s[k].sum(1)/c[k].sum(1); return f'{s.sum()/c.sum():+.4f} [{np.quantile(q,.05):+.4f},{np.quantile(q,.95):+.4f}] n={len(x)} races={len(u)}'
ll=lambda q,y:-(y*np.log(np.clip(q,1e-6,1))+(1-y)*np.log(np.clip(1-q,1e-6,1)))
def ece(q,y): b=pd.qcut(q,10,labels=False,duplicates='drop'); return sum(abs(q[b==k].mean()-y[b==k].mean())*(b==k).mean() for k in np.unique(b))
sl=lambda q,y:LogisticRegression(C=1e6).fit(np.log(q/(1-q))[:,None],y).coef_[0,0]
post=o.t.dt.tz_convert(None)>pd.to_datetime(o.cut)+pd.Timedelta(days=1)
S={'all':np.ones(len(o),bool),'2024H2 (not scored by model reviewer)':(o.race_date<'2025').values,'2025':(o.race_date>='2025').values,'marks after last training race':post.values,'d60-d3':(o.days_out<=60).values,'A<=20,d60-d3':((o.A<=20)&(o.days_out<=60)).values}
for n,k in S.items():
    d=o[k]; y=d.ran.values; print('\n##',n,len(d),d.market_id.nunique())
    for c in('b2','c_ran','n_base','n_x','n_ens'): q=d[c].values; print(f'  {c:7s} ll {ll(q,y).mean():.4f} auc {roc_auc_score(y,q):.4f} ece {ece(q,y):.4f} slope {sl(q,y):.2f}  v current {bt(ll(q,y)-ll(d.c_ran.values,y),d.market_id.values)}')
    print('  cross v base',bt(ll(d.n_x.values,y)-ll(d.n_base.values,y),d.market_id.values))
    r=d[(d.ran==1)&(d.bsp>1)]; z=np.log(r.bsp); print('  price MAE: price %.4f p2 %.4f current %.4f new %.4f'%tuple(np.abs(z-r[c]).mean() for c in('log_ltp','p2','c_mu','n_mu')),' new-current',bt(np.abs(z-r.n_mu)-np.abs(z-r.c_mu),r.market_id.values),' new-p2',bt(np.abs(z-r.n_mu)-np.abs(z-r.p2),r.market_id.values),' current-p2',bt(np.abs(z-r.c_mu)-np.abs(z-r.p2),r.market_id.values))
# ---- returns. variants counted. EV with P(ran), smeared price; measured best back; first mark far to near; laid at SP or lost
K=np.array([1.,1.,.973,.95,.955,.80]); bd=np.array([3,5,10,20,50]); kb=K[np.searchsorted(bd,o.A.values)]
net=lambda x:np.where(x>0,x*.98,x)
def val(d,f): return np.where(d.y=='ran',net(d.A*f/d.bsp-1),np.where(d.y=='void',0,-1.))
nv=0; w=o[o.days_out<=60].copy(); w['kb']=kb[w.index]
def rule(pr,mu,sm,cap,th=0,mind=3):
    pv=w.c_void*(1-w[pr])/(1-w.c_ran); e=w[pr]*net(w.A*w.kb*np.exp(-w[mu])*w[sm]-1)-(1-w[pr]-pv); d=w[(e>th)&(w.A<=cap)&(w.days_out>=mind)].assign(e=e); return d.sort_values('days_out',ascending=False).drop_duplicates(['market_id','selection_id'])
print('\n== RETURNS (back first, laid at SP)')
b=w.sort_values('days_out',ascending=False).drop_duplicates(['market_id','selection_id']); b=b[b.A<=20]; print('every horse A<=20 first mark: measured back',bt(val(b,b.kb),b.market_id.values),' at LTP',bt(val(b,1.),b.market_id.values))
for nm,a in (('current/current',('c_ran','c_mu','c_sm')),('improved P(ran)/current price',('n_ens','c_mu','c_sm')),('improved/improved',('n_ens','n_mu','n_sm'))):
    for cap in(20,50):
        for th in(0,.05,.1):
            d=rule(*a,cap,th); nv+=1; g=d.market_id.values
            print(f'{nm:32s} cap {cap} th {th}: back1',bt(val(d,d.kb),g),'| LTP',bt(val(d,1.),g),'| +5%% %.3f'%val(d,1.05).mean(),'| predEV %.3f'%d.e.mean(),'ran %.2f'%d.ran.mean(),'| fresh LTP(<1d) %.3f n=%d'%(val(d,d.kb)[(d.age<1).values].mean(),(d.age<1).sum()))
d=rule('n_ens','n_mu','n_sm',20); g=d.market_id.values; v=val(d,d.kb); print('by half',{h:(round(v[(d.race_date>=a)&(d.race_date<=b_)].mean(),3),int(((d.race_date>=a)&(d.race_date<=b_)).sum())) for h,a,b_ in(('24H2','2024-07-01','2024-12-31'),('25H1','2025-01-01','2025-06-30'),('25H2','2025-07-01','2025-12-31'))}); pl=pd.Series(v).groupby(g).sum().sort_values(); print('best 3 races',pl.tail(3).round(2).to_dict(),'ex best race',round((v.sum()-pl.iloc[-1])/(len(v)-(g==pl.index[-1]).sum()),4)); print('marks',d.mark.value_counts().to_dict())
po=post[d.index].values; print('only entries after last training race',bt(v[po],g[po]))
print('variants (each read at back1, LTP, LTP+5%):',nv+1)
d.assign(v=v)[['market_id','selection_id','race_date','mark','A','kb','y','bsp','n_ens','n_mu','e','v','age']].to_parquet(O+'v2_bets.parquet')

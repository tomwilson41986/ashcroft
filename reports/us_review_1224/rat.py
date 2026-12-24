"""Tune the market rating on Jan-Sep 2025 (inside that window only), read once on Oct 2025-Dec 2026."""
import sys; from lib import *
sys.path.insert(0,'.')
from betfair_prices import normalise_horse as nh
from concurrent.futures import ProcessPoolExecutor
d=pd.read_parquet(P); d['date']=pd.to_datetime(d.meeting_date); d['k']=d.horse.map(nh); d['n']=d.groupby('market_id').k.transform('size'); d['lpn']=np.log(d.p_norm)
d=d.sort_values(['k','date','market_id']); gap=d.groupby('k').date.diff().dt.days; d['h']=(gap.isna()|(gap>1500)).cumsum(); o=d.sort_values(['date','market_id']).reset_index(drop=True)
hid=pd.factorize(o.h)[0]; mid=pd.factorize(o.market_id)[0]; lp=o.lpn.to_numpy().copy(); won=o.won.to_numpy(float); pn=o.p_norm.to_numpy(); dt=(o.date-o.date.min()).dt.days.to_numpy(); n=o.n.to_numpy()
def rating(tau=.75,k0=.5,half=365.,cap=99.,debut=0.,c=0.0,res=0.0,passes=1):
    nH=hid.max()+1; S=np.zeros(nH); W=np.zeros(nH); last=np.zeros(nH); out=np.empty(len(o)); wt=np.empty(len(o))
    st=np.flatnonzero(np.r_[True,dt[1:]!=dt[:-1]]); en=np.r_[st[1:],len(dt)]
    for a,b in zip(st,en):
        H=hid[a:b]; M=mid[a:b]-mid[a]; t=dt[a]; dec=np.exp(-np.log(2)*(t-last[H])/half); s=S[H]*dec; w=W[H]*dec; r=(s+debut*k0)/(w+k0); out[a:b]=r; wt[a:b]=w
        nm=M.max()+1; cw=w/(w+k0)+c+1e-3; x=np.clip(lp[a:b],-cap,None); sc=np.bincount(M,cw,nm); mr=np.bincount(M,cw*r,nm)/sc; ml=np.bincount(M,cw*x,nm)/sc
        perf=x-ml[M]+mr[M]+res*(won[a:b]-pn[a:b]); S[H]=s*tau+perf; W[H]=w*tau+1; last[H]=t
    return out,wt
ok=(o.groupby('market_id').won.transform('sum')==1).to_numpy(); da=o.date
def sl(a,b): return ok&(da>=a).to_numpy()&(da<b).to_numpy()
tr,va,te=sl('2024-07-01','2025-01-01'),sl('2025-01-01','2025-10-01'),sl('2025-10-01','2027-01-01'); T=np.log(o.p_tom_blind.to_numpy()); w=o.won.to_numpy()
def sc(cols,fit,ev):
    b,se=clogit(cols[fit],pd.factorize(mid[fit])[0],w[fit],ridge=1); return wll(logp(cols[ev]@b,pd.factorize(mid[ev])[0]),w[ev]),b
def one(kw):
    r,q=rating(**kw); X=np.column_stack([r,(q<.01).astype(float)]); Y=np.column_stack([T,X]); return kw,sc(X,tr,va)[0].mean(),sc(Y,tr,va)[0].mean()
if __name__=='__main__':
    base=dict(tau=.75,k0=.5,half=365.,cap=99.,debut=0.,c=0.,res=0.); L=[base]
    for k,vs in dict(tau=[.5,.6,.68,.82,.9],k0=[.1,.25,1.],half=[60.,120.,200.,730.],cap=[3.,4.,5.],debut=[-.3,-.15,.15,.3],c=[.05,.2],res=[.3,.6,1.]).items(): L+=[{**base,k:v} for v in vs]
    L+=[dict(tau=t,k0=k,half=h,cap=4.,debut=db,c=0.,res=0.) for t in (.6,.68,.75) for k in (.1,.25) for h in (120.,200.) for db in (0.,.2)]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(one,L))
    b0=R[0]; t=pd.DataFrame([{**k,'alone':a,'tom+':b} for k,a,b in R]); print(t.head(28).round(4).to_string()); t=t.sort_values('tom+'); print(t.head(8).round(4).to_string())
    kw=min(R,key=lambda z:z[2])[0]; print('chosen',kw); r,q=rating(**kw); np.save('rat_best.npy',np.column_stack([r,q])); o[['market_id','selection_id']].to_pickle('rat_keys.pkl')
    deb=(q<.01).astype(float); fit=tr|va; X=np.column_stack([r,deb]); lt=T[:,None]; A,_=sc(lt,fit,te); C,bc=sc(np.column_stack([lt,X]),fit,te); u=wll(np.log(1/n[te]),w[te]); al,_=sc(X,fit,te)
    print('TEST Oct 2025 on: races',len(A),'uniform',u.mean().round(4),'rating alone',al.mean().round(4),'Tom',A.mean().round(4)); m,lo,hi=boot(C-A); print('Tom + rating vs Tom',np.round(np.array([m,lo,hi])*1000,2),'coef',bc.round(3))
    B=np.log(pn)[:,None]; A,_=sc(B,fit,te); C,bc=sc(np.column_stack([B,X]),fit,te); print('BSP + rating vs BSP',np.round(np.array(boot(C-A))*1000,2),bc.round(3))

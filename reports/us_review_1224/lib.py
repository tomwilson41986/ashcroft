import numpy as np,pandas as pd
from scipy.optimize import minimize
import os; P=os.environ.get("TOM_OOS","tom_oos.parquet")   # artifact us-tom-model of run 48313733267
def load():
    d=pd.read_parquet(P); d['date']=pd.to_datetime(d.meeting_date)
    g=d.groupby('market_id'); ok=(g.won.transform('sum')==1)&(g.p_norm.transform(lambda s:s.notna().all()) if False else ~d.p_norm.isna().groupby(d.market_id).transform('any'))
    d=d[ok].reset_index(drop=True); d['g']=pd.factorize(d.market_id)[0]; d['n']=d.groupby('g').g.transform('size')
    return d
def lse(z,g,G=None):
    G=G or g.max()+1; m=np.full(G,-np.inf); np.maximum.at(m,g,z); return np.log(np.bincount(g,np.exp(z-m[g]),G))+m
def logp(z,g): return z-lse(z,g)[g]
def clogit(X,g,won,ridge=1e-3,x0=None,offset=None):
    """Newton conditional logit; returns coef,se"""
    X=np.asarray(X,float); G=g.max()+1; w=won.astype(bool); b=np.zeros(X.shape[1]) if x0 is None else np.array(x0,float); off=0 if offset is None else offset
    for it in range(40):
        z=X@b+off; p=np.exp(logp(z,g)); xb=np.column_stack([np.bincount(g,p*X[:,j],G) for j in range(X.shape[1])])
        gr=(X[w]-xb[g[w]]).sum(0)-ridge*b; Xc=X-xb[g]; H=(Xc*p[:,None]).T@Xc+ridge*np.eye(X.shape[1])
        s=np.linalg.solve(H,gr); 
        b=b+np.clip(s,-2,2)
        if np.abs(s).max()<1e-7: break
    return b,np.sqrt(np.diag(np.linalg.inv(H)))
def wll(lp,won): return -lp[won.astype(bool)]
def boot(x,n=1000,seed=7):
    r=np.random.default_rng(seed); x=np.asarray(x); k=len(x); m=np.array([x[r.integers(0,k,k)].mean() for _ in range(n)]); return x.mean(),np.percentile(m,5),np.percentile(m,95)

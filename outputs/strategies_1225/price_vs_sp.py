import os,sys; os.chdir('/tmp/claude-0/s/497895850109/scratchpad/lab/chain_pool_run'); sys.path.insert(0,'.')
from pairp import *
from research import overfit; from desk import trials
from scipy.optimize import minimize
px=pd.read_csv('it139px.csv',dtype={'race_time':str}); bsp=m.bfsp.to_numpy(float); won=m.won.to_numpy()>0; q=fold>=1
N=trials.count_rules([json.loads(x) for x in open('/home/user/ashcroft/reports/research_ledger.jsonl')],'horse_racing') if 'json' in globals() else None
import json; N=trials.count_rules([json.loads(x) for x in open('/home/user/ashcroft/reports/research_ledger.jsonl')],'horse_racing')
rc=race[q]; _,g=np.unique(rc,return_inverse=True); nr=g.max()+1
def norm(p): return p/np.bincount(g,p,nr)[g]
ps=norm(1/bsp[q]); w=won[q]; ok1=np.bincount(g,w,nr)==1; keep=ok1[g]
def fit(X):
    X=X[keep]; gg=np.unique(g[keep],return_inverse=True)[1]; n=gg.max()+1; ww=w[keep]
    def f(b):
        u=X@b; mx=np.full(n,-1e9); np.maximum.at(mx,gg,u); e=np.exp(u-mx[gg]); Z=np.bincount(gg,e,n); p=e/Z[gg]
        ll=np.log(p[ww]).sum(); gr=(X[ww]-0).sum(0)-(X*p[:,None]).sum(0); return -ll,-gr,p
    r=minimize(lambda b:f(b)[:2],np.r_[1.0,np.zeros(X.shape[1]-1)],jac=True); p=f(r.x)[2]
    xb=np.stack([np.bincount(gg,X[:,j]*p,n) for j in range(X.shape[1])],1); H=(X*p[:,None]).T@X-xb.T@xb
    return r.x,np.sqrt(np.diag(np.linalg.inv(H))),-r.fun,n
b0,s0,l0,n=fit(np.log(ps)[:,None]); print(f"{n:,} races with one winner; the SP alone: weight {b0[0]:.3f} (se {s0[0]:.3f})")
for a in('gate_fxhm_mem','v2','v2_mem'):
    pm=norm(1/px[a].to_numpy(float)[q]); b,s,l,_=fit(np.c_[np.log(ps),np.log(pm)]); print(f"  beside it {a:14s}: SP {b[0]:.3f} ({s[0]:.3f}), ours {b[1]:+.3f} ({s[1]:.3f}), gain {1e3*(l-l0)/n:+.2f} thousandths a race")
d=pd.DataFrame({'day':m.race_date.to_numpy()[q],'g':g,'f':fold[q],'bsp':bsp[q],'w':w,'x':norm(1/px.v2_mem.to_numpy(float)[q])/ps}); r_=(d.bsp>=1.5)&(d.bsp<=50)
rng=np.random.default_rng(7); days=np.sort(d.day.unique())
def read(nm,b,side):
    b=b.copy(); b['pnl']=np.where(b.w,b.bsp-1,-1.) if side=='back' else np.where(b.w,-1.,1/(b.bsp-1)); k=b.groupby('g').agg(day=('day','first'),f=('f','first'),pnl=('pnl','sum'),n=('pnl','size')); k['pnl']-=.02*k.pnl.clip(lower=0)
    P,n_=k.pnl.to_numpy(),k.n.to_numpy(); i=rng.integers(0,len(k),(2000,len(k))); z=P[i].sum(1)/n_[i].sum(1); dd=k.groupby('day').pnl.sum().reindex(days,fill_value=0); fs=[k.pnl[k.f==f].sum()/k.n[k.f==f].sum() for f in range(1,5)]
    D=overfit.dsr_check(dd,N); print(f"  {nm:26s} {len(b):6,} bets, won {b.w.mean():.3f} against the SP's {(1/b.bsp).mean():.3f}: {100*P.sum()/n_.sum():+6.2f}% ({100*np.quantile(z,.05):+.2f} to {100*np.quantile(z,.95):+.2f}); folds {' '.join(f'{100*x:+.1f}' for x in fs)}; DSR {D['dsr'] if D['dsr'] is None else round(D['dsr'],3)}")
print(f"rules at the SP, per GBP1 at risk, {N} rules counted"); read('back every runner',d[r_],'back'); read('lay every runner',d[r_],'lay')
for z in(1.1,1.25,1.5,2.): read(f'back, ours over by {100*(z-1):.0f}%',d[r_&(d.x>=z)],'back')
for z in(.9,.75,.6,.4): read(f'lay, ours under by {100*(1-z):.0f}%',d[r_&(d.x<=z)],'lay')

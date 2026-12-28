from lib import *
X=pd.read_pickle('gbm_keys.pkl'); X['raw']=np.load('gbm_raw.npy'); X['rob']=np.load('gbm_robust.npy'); K=pd.read_pickle('rat_keys.pkl'); R=np.load('rat_best.npy'); K['rat']=R[:,0]; K['deb']=(R[:,1]<.01)*1.
d=load().merge(X,on=['market_id','selection_id']).merge(K,on=['market_id','selection_id']); d=d[d.raw.notna()].copy(); d['g']=pd.factorize(d.market_id)[0]; g=d.g.to_numpy(); w=d.won.to_numpy(); d['T']=np.log(d.p_tom_blind); d['B']=np.log(d.p_norm); d['M']=np.log(d.p_m0)
print('races',g.max()+1,d.date.min().date(),d.date.max().date())
def err(l): p=logp(l,g); return (d.p_norm.to_numpy()*np.abs(p-d.B.to_numpy())).sum()/(g.max()+1), np.abs(p-d.B.to_numpy()).mean()
for n in ['raw','rob','M','T','B']: x=wll(logp(d[n].to_numpy(),g),w); print(n,'ll %.5f werr %.4f mae %.4f'%(x.mean(),*err(d[n].to_numpy())))
a=wll(logp(d.raw.to_numpy(),g),w); b=wll(logp(d.rob.to_numpy(),g),w); print('robust - raw mnats',np.round(np.array(boot(b-a))*1000,2))
fit=(d.date<'2026-07-01').to_numpy(); te=~fit; gf=pd.factorize(g[fit])[0]; ge=pd.factorize(g[te])[0]
def st(c):
    Z=d[c].to_numpy(); b,se=clogit(Z[fit],gf,w[fit],ridge=1); return wll(logp(Z[te]@b,ge),w[te]),b,Z@b
T,_,_=st(['T']); print('stack fitted Jul25-Jun26, test Jul-Dec 2026 races',len(T))
for n,c in {'Tom+raw gbm':['T','raw'],'Tom+robust gbm':['T','rob'],'Tom+rating':['T','rat','deb'],'Tom+robust+rating':['T','rob','rat','deb'],'robust only':['rob'],'BSP+robust':['B','rob']}.items():
    x,b,l=st(c); ref=T if 'BSP' not in n else st(['B'])[0]; print(f'{n:18s} ll {x.mean():.5f} d {np.round(np.array(boot(x-ref))*1000,2)} coef {b.round(3)}')

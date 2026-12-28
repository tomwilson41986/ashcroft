import sim; from sim import *; import pickle
# 1. simulated v actual points by price band, all 2,485 races
rng=np.random.default_rng(5); G=x.sort_values('g'); g=G.g.to_numpy(); l=G.l.to_numpy(); lp=np.log(G.p.to_numpy()); acc=np.zeros(len(G)); S=300; K=g.max()+1; st=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]])
Z=Zf(l); mw,mp=Z@cw,Z@cp
def top(v): m=np.full(K,-np.inf); np.maximum.at(m,g,v); return v==m[g]
for s in range(S):
    a=top(rng.gumbel(size=len(g))+lp); v=rng.gumbel(size=len(g))+.85*lp; v[a]=-1e9; b=top(v); e=rng.normal(size=(K,2)); e0=e[g,0]; e1=e[g,1]
    acc+=np.where(a,np.minimum(np.exp(mw+sw*e0),42)+np.minimum(np.maximum(np.exp(mp+sp*(.6*e0+.8*e1)),2.1),22),0)+np.where(b,np.minimum(np.maximum(np.exp(mp+sp*e1),2.1),22),0)
G['sim']=acc/S; G['rk']=G.groupby('g').ml.rank(method='first'); b=pd.cut(G.ml,[0,1.6,2.6,4.1,6.1,10.1,15.1,20.1,100]); t=G.groupby(b,observed=True).agg(n=('pts','size'),actual=('pts','mean'),sim=('sim','mean'),sd=('pts','std')); t['se']=t.sd/np.sqrt(t.n); t['ratio']=t.actual/t.sim; print(t.round(3).to_string()); print(G[G.rk<=6].groupby('rk')[['pts','sim']].mean().round(2).T.to_string())
# 2. realised results of fixed styles on the same boards, real payoffs
O=pickle.load(open('sim2.pkl','rb')); fs=sorted(glob.glob(R+'ht_lb_12*/lb_*.html')); real=[]; wins=[]
for f in fs:
    day='2026-'+f.split('ht_lb_')[1][:2]+'-'+f.split('ht_lb_')[1][2:4]; c,pz,n,rk,P=parse(f); fee=SELR.get((day,c))
    if not fee: continue
    low='LOW CAP' in c.upper(); wc,pc=(26,14) if low else (42,22); D=[races.get((SC.get(t,t),day,r)) for t,r in rk]
    if sum(z is None for z in D)>.3*len(D): continue
    pt=[None if z is None else (np.minimum(z.hw,wc)+np.minimum(z.hp,pc)).to_numpy() for z in D]; ix=[None if z is None else {q:i for i,q in enumerate(z.program)} for z in D]
    tot=np.array([sum(pt[j][ix[j].get(pk[j],0)] for j in range(len(rk)) if pt[j] is not None and j<len(pk)) for pk in P]); wins.append((tot.max(),np.median(tot),len(rk),n))
    for nm in ('ML rank 1','ML rank 2','near 3-1','near 4-1','near 10-1','near 15-1'):
        v=0
        for z,q in zip(D,pt):
            if z is None: continue
            o=z.ml.to_numpy(); i=int(nm[-1])-1 if 'rank' in nm else int(np.abs(np.log(o)-np.log(float(nm.split()[1][:-2]))).argmin()); v+=q[min(i,len(q)-1)]
        ab=(tot>v+1e-9).sum(); pr=pz[ab] if ab<len(pz) else 0; real.append((nm,fee,pr,day))
r=pd.DataFrame(real,columns=['line','fee','prize','day']); q=r.groupby('line').agg(contests=('fee','size'),fees=('fee','sum'),prize=('prize','sum'),cash=('prize',lambda s:(s>0).mean())); q['ROI']=q.prize/q.fees-1; q['ROI_equal_weight']=r.assign(z=r.prize/r.fee).groupby('line').z.mean()-1; print('REALISED on',len(wins),'boards'); print(q.round(3).to_string())
print('realised winner mean',np.mean([a[0] for a in wins]),'median entry',np.mean([a[1] for a in wins]),'races',np.mean([a[2] for a in wins]))

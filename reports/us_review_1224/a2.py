from lib import *
d=load(); d['race']=d.g
folds=sorted(d.fold.unique()); lp=lambda c:np.log(d[c].clip(1e-6).to_numpy())
d['lt']=lp('p_tom_blind'); d['lb']=lp('p_norm'); d['le']=lp('p_ens'); d['lx']=lp('p_lgb_xent'); d['ll']=lp('p_lgb_logit'); d['lw']=lp('p_lgb_win'); d['lm']=lp('p_m0')
d['fc']=(d.n-7.5)/2.5
# market race type features
rel=d['lt']-d.groupby('g')['lt'].transform('mean'); d['dis']=d['lt']-d['lb']
def sets(d):
    S={}
    S['tom']=['lt']; S['ens']=['le']; S['xent']=['lx']; S['3members']=['lx','ll','lw']; S['4 members+m0']=['lx','ll','lw','lm']
    d['lt2']=d['lt']**2; d['lx2']=d['lx']**2; d['lx_f']=d['lx']*d.fc; d['lxlo']=np.minimum(d['lx'],np.log(.03)); d['lxhi']=np.maximum(d['lx'],np.log(.3))
    S['members+quad']=['lx','ll','lw','lx2']; S['members+field']=['lx','ll','lw','lx_f']; S['members+tails']=['lx','ll','lw','lxlo','lxhi','lx_f']
    return S
S=sets(d); res={k:[] for k in S}; w=d.won.to_numpy()
def run(cols,off=None,base=None):
    out=[]
    for i,f in enumerate(folds[1:],1):
        tr=d.fold.isin(folds[:i]).to_numpy(); te=(d.fold==f).to_numpy()
        gt=pd.factorize(d.g[tr])[0]; X=d[cols].to_numpy(); b,se=clogit(X[tr],gt,w[tr]); ge=pd.factorize(d.g[te])[0]
        out.append(wll(logp(X[te]@b,ge),w[te]))
    return out,b,se
te=(d.fold!=folds[0]).to_numpy(); 
raw=[]; 
for f in folds[1:]:
    t=(d.fold==f).to_numpy(); raw.append(wll(d['lt'][t].to_numpy(),w[t]))
base=np.concatenate(raw); print('tom as served',base.mean())
for k,c in S.items():
    o,b,se=run(c); x=np.concatenate(o)-base; m,lo,hi=boot(x); print(f'{k:16s} ll {np.concatenate(o).mean():.5f} vs tom {m*1000:+.2f} mnats [{lo*1000:+.2f},{hi*1000:+.2f}]  coef {np.round(b,3)}')
print('--- beside the BSP (stage A = lb power)')
A,ba,_=run(['lb']); A=np.concatenate(A)
B0=np.concatenate([wll(d['lb'][(d.fold==f).to_numpy()].to_numpy(),w[(d.fold==f).to_numpy()]) for f in folds[1:]]); m,lo,hi=boot(A-B0); print('BSP power vs raw BSP',round(m*1000,3),round(lo*1000,3),round(hi*1000,3),'coef',ba)
d['lb2']=d['lb']**2; d['lblo']=np.minimum(d['lb'],np.log(.03)); d['lbhi']=np.maximum(d['lb'],np.log(.3)); d['lb_f']=d['lb']*d.fc
d['lt_f']=d['lt']*d.fc; d['ltXlb']=d['lt']*d['lb']; d['dispos']=np.maximum(d['lt']-d['lb'],0); d['disneg']=np.minimum(d['lt']-d['lb'],0)
for nm,c in {'bsp curve':['lb','lblo','lbhi'],'bsp+field':['lb','lb_f'],'bsp+tom':['lb','lt'],'bsp+xent':['lb','lx'],'bsp+m0':['lb','lm'],'bsp+win member':['lb','lw'],'bsp+all members':['lb','lx','ll','lw','lm'],'bsp+tom*field':['lb','lt','lt_f','lb_f'],'bsp+tom interaction':['lb','lt','ltXlb'],'bsp+dis asym':['lb','dispos','disneg'],'bsp curve+all':['lb','lblo','lbhi','lx','ll','lw','lm']}.items():
    o,b,se=run(c); x=np.concatenate(o)-A; m,lo,hi=boot(x); print(f'{nm:20s} vs BSP power {m*1000:+.3f} mnats [{lo*1000:+.3f},{hi*1000:+.3f}] coef {np.round(b,3)} z {np.round(b/se,1)}')

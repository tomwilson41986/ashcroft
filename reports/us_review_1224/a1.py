from lib import *
d=load(); s=d[d.scored].copy(); s['g']=pd.factorize(s.market_id)[0]; print('scored runners',len(s),'races',s.g.nunique(),s.date.min().date(),s.date.max().date())
g=s.g.to_numpy(); w=s.won.to_numpy()
u=np.log(1/s.n.to_numpy()); print('uniform ll',wll(u,w).mean(),'bsp',wll(np.log(s.p_norm.to_numpy()),w).mean(),'tom',wll(np.log(s.p_tom_blind.to_numpy()),w).mean())
for c in ['p_norm','p_tom_blind','p_ens','p_lgb_xent','p_lgb_logit','p_lgb_win','p_m0']:
    b,se=clogit(np.log(s[[c]].to_numpy()),g,w); print(f'{c:12s} power beta {b[0]:.4f} se {se[0]:.4f} (1 = right spread, >1 = too flat)')
# price-band calibration
bands=[0,.01,.02,.03,.05,.08,.12,.18,.25,.35,.5,1]
def tab(col):
    b=pd.cut(s[col],bands); t=s.groupby(b,observed=True).agg(n=('won','size'),wins=('won','sum'),model=('p_tom_blind','mean'),bsp=('p_norm','mean'),win=('won','mean'))
    t['A/E model']=t.win/t.model; t['A/E bsp']=t.win/t.bsp; t['z model']=(t.wins-t.n*t.model)/np.sqrt(t.n*t.model*(1-t.model)); return t.round(4)
print('by the MODEL chance'); print(tab('p_tom_blind').to_string()); print('by the BSP chance'); print(tab('p_norm').to_string())
# dispersion vs BSP
x=np.log(s.p_tom_blind)+np.log(s.n); y=np.log(s.p_norm)+np.log(s.n)
print('sd log rel chance: tom',x.std(),'bsp',y.std(),'corr',np.corrcoef(x,y)[0,1],'slope y on x',np.polyfit(x,y,1))
print('top-pick win rate tom',s.loc[s.groupby('g').p_tom_blind.idxmax()].won.mean(),'bsp',s.loc[s.groupby('g').p_norm.idxmax()].won.mean(),'m0',s.loc[s.groupby('g').p_m0.idxmax()].won.mean())
print('quantiles of chance'); print(s[['p_norm','p_tom_blind','p_lgb_xent','p_m0']].quantile([.01,.05,.25,.5,.75,.95,.99,.999]).round(4).to_string())
# spread by field size
print('by field size: power beta, A/E of top pick, ll gap')
for lo,hi in [(3,5),(6,6),(7,7),(8,8),(9,9),(10,10),(11,12),(13,20)]:
    q=s[(s.n>=lo)&(s.n<=hi)]; gg=pd.factorize(q.g)[0]; b,se=clogit(np.log(q[['p_tom_blind']].to_numpy()),gg,q.won.to_numpy()); top=q.loc[q.groupby('g').p_tom_blind.idxmax()]
    print(lo,hi,'races',gg.max()+1,'beta %.3f (%.3f)'%(b[0],se[0]),'top A/E %.3f'%(top.won.sum()/top.p_tom_blind.sum()),'ll tom-bsp %.4f'%(wll(np.log(q.p_tom_blind.to_numpy()),q.won.to_numpy()).mean()-wll(np.log(q.p_norm.to_numpy()),q.won.to_numpy()).mean()))

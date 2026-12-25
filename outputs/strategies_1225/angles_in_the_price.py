import os,sys; os.chdir('/tmp/claude-0/s/497895850109/scratchpad/lab/chain_pool_run'); sys.path.insert(0,'.')
from pairp import *
px=pd.read_csv('it139px.csv'); d=m[['race_date','track','horse_name','race','bfsp','won','placing','wap','wap_bsp','fold']].copy(); d['d']=pd.to_datetime(d.race_date)
for a in('gate_fxhm_mem','v2_mem'): d[a]=np.log(px[a].to_numpy(float)/d.bfsp)   # above zero: our price is longer than the SP, the market shortened it past us
d['steam']=(d.wap/d.wap_bsp>=1.25)&(d.won==0); d['wapok']=d.wap.notna(); d=d.sort_values(['horse_name','d'],kind='stable'); g=d.groupby('horse_name')
d['ls'],d['lok'],d['ld'],d['lt'],d['l2']=g.steam.shift(1),g.wapok.shift(1),g.d.shift(1),g.track.shift(1),g.steam.shift(2)
gap=(d.d-d.ld).dt.days; A={'every runner':d.d.notna(),'steamed 25%+ last time and lost':d.ls==True,'steamed in the last two runs, lost both':(d.ls==True)&(d.l2==True),'back within 7 days':gap<=7,'back within 7 days, same course':(gap<=7)&(d['track']==d['lt'])}
rng=np.random.default_rng(7); print('mean of log(our price / SP): above zero = the market makes them shorter than we do; 90% by day; folds 1 to 4')
for n,q in A.items():
    x=d[q&(d.fold>=1)]; s=f"{n:42s} {len(x):7,}"
    for a in('gate_fxhm_mem','v2_mem'):
        t=x.groupby('race_date')[a].agg(['sum','size']).to_numpy(float); i=rng.integers(0,len(t),(3000,len(t))); b=t[i,0].sum(1)/t[i,1].sum(1); s+=f" | {a} {x[a].mean():+.4f} ({np.quantile(b,.05):+.4f} to {np.quantile(b,.95):+.4f})"
    print(s)

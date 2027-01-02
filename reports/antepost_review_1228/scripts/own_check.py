import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from antepost import tradeout as to, turnup as tu, price as pr, ev
D=sys.argv[1]
df=pd.read_parquet(D+'/antepost_turnup/turnup_panel.parquet')
tr,va,te=pr.splits(df); n=tu.fit_gbm(tr,va)[1]; m,_=tu.fit_gbm(pd.concat([tr,va]),None,n)
zero={f'b{i}':0.0 for i in range(6)}; books=pd.read_parquet(D+'/antepost_phase0/recorded_books.parquet')
e=to.entries(to.scored(te,m),0.6)
for nm,s in (('repo spread',ev.spread_by_band(books)),('no cost at all',zero)):
    t=to.trades(e,to.paths(te),0.30,s); print(nm,len(t),t.market_id.nunique(),round(t.ret.mean(),4),tu.race_bootstrap(t.ret.to_numpy(),t.market_id.to_numpy()))
# the EV rule's bets: how many sit at prices of 990+
turn,pm,err=ev.models(tr,va,refit=True); b=ev.bets(ev.score(te,turn,pm,err,ev.spread_by_band(books)),0.0); p=np.exp(b.log_ltp)
print('EV bets',len(b),round(b.ret.mean(),4),'at 990+:',int((p>=990).sum()),'under 50:',int((p<50).sum()))

"""$2 win + $2 place points (caps 42/22) for EVERY declared runner (evening card, scratches out), HRN payoffs."""
import sqlite3; import numpy as np,pandas as pd
c=sqlite3.connect('scratch/feed.sqlite'); k=['slug','race_date','race','program']
r=pd.read_sql("select slug,race_date,race,finish,program,win,place from results",c); e=pd.read_sql("select * from entries",c)
for t in (r,e): t['program']=t.program.fillna('').str.strip().str.upper()
ev=e[e.kind=='evening']; mo=e[e.kind=='morning'][k+['ml_decimal','last_speed']].rename(columns={'ml_decimal':'ml_m','last_speed':'sp_m'}).drop_duplicates(k)
print('evening rows',len(ev),'scratched',ev.scratched.value_counts(dropna=False).to_dict(),'AE',ev.also_eligible.value_counts(dropna=False).to_dict(),'notes',ev.status_note.value_counts().head(5).to_dict())
r=r[r.program!=''].drop_duplicates(k); x=ev[(ev.scratched.fillna(0)==0)].drop_duplicates(k).merge(r,on=k,how='left').merge(mo,on=k,how='left')
x=x[~x.slug.str.contains('hong|japan')]; x['ae']=x.also_eligible.fillna(0).astype(int); x=x[(x.ae==0)|x.finish.notna()]
x['hw']=np.where(x.finish=='1',x.win.fillna(0),0.); x['hp']=np.where(x.finish.isin(['1','2']),x.place.fillna(0),0.); x['rid']=x.slug+x.race_date+'_'+x.race.astype(str); G=x.groupby('rid')
x['fs']=G.program.transform('size'); x=x[(G.hw.transform('max')>2)&(G.hp.transform('max')>=2)&x.fs.between(4,14)&(G.ml_decimal.transform(lambda s:s.notna().all()))].copy(); G=x.groupby('rid'); x['g']=pd.factorize(x.rid)[0]
x['ml']=x.ml_decimal-1; x['pts']=np.minimum(x.hw,42)+np.minimum(x.hp,22); x['raw']=x.hw+x.hp; x['imp']=1/x.ml_decimal; x['pm']=(x.imp**1.26)/(x.imp**1.26).groupby(x.g).transform('sum')
print('races',x.g.nunique(),'runners',len(x),'mean field',G.size().mean(),'dates',x.race_date.min(),x.race_date.max(),'random pick pts',x.groupby('g').pts.mean().mean())
b=pd.cut(x.ml,[0,1.01,1.6,2.1,2.6,3.1,4.1,5.1,6.1,8.1,10.1,12.1,15.1,20.1,100]); t=x.groupby(b,observed=True).agg(n=('pts','size'),win=('hw',lambda s:(s>0).mean()),pts=('pts','mean'),sd=('pts','std'),uncapped=('raw','mean'),p90hit=('pts',lambda s:(s>=20).mean())); t['se']=t.sd/np.sqrt(t.n); print(t.round(3).to_string())
x['rk']=x.groupby('g').ml.rank(method='first'); print('by morning-line rank'); q=x[x.rk<=9].groupby('rk').pts.agg(['size','mean','std']); q['se']=q['std']/np.sqrt(q['size']); print(q.round(2).to_string())
sp=pd.to_numeric(x.sp_m,errors='coerce'); x['sp']=sp; x['srk']=sp.groupby(x.g).rank(ascending=False,method='first'); q=x[x.srk<=9].groupby('srk').pts.agg(['size','mean','std']); q['se']=q['std']/np.sqrt(q['size']); print('by last-speed rank'); print(q.round(2).to_string())
q=x.groupby(['g','fs']).pts.mean().reset_index().groupby('fs').pts.agg(['size','mean']); print('random-pick points by field size'); print(q.round(2).T.to_string())
x.to_pickle('pts.pkl')

# what the seven blocks leave once the miss memory is beneath: the served recipe's main member alone, five folds, 28 Dec 2024 - 27 Mar 2026
import os,sys; os.environ['OMP_NUM_THREADS']='2'; sys.path.insert(0,'/home/user/ashcroft')
import numpy as np,pandas as pd,pyarrow.parquet as pq
from model import miss_memory as mm
R='/tmp/claude-0/s/497895850109/scratchpad/rev/'; D=R+'ci/51552786201/'; K=['race_date','race_time','track','horse_name']
print(pq.ParquetFile(R+'dev.parquet').schema_arrow.names)
P={a:pd.read_csv(D+f'oos_fxhm_{a}.csv',usecols=K+['predicted_bfsp','bfsp','race_type','race_code','dist_furlongs','fold_idx']).drop_duplicates(K) for a in ('stn','rob','cond','ir','placebo')}
w=P['stn'].rename(columns={'predicted_bfsp':'stn'})
for a in ('rob','cond','ir','placebo'): w=w.merge(P[a][K+['predicted_bfsp']].rename(columns={'predicted_bfsp':a}),on=K,validate='one_to_one')
assert w.race_date.max()<'2026-03-28'; w=w[(w.bfsp>1)].copy(); w['race']=w.track+'|'+w.race_time.astype(str); w['rk']=w.race_date+'|'+w.race
w=w[w.groupby('rk').bfsp.transform('size')>1].reset_index(drop=True); g=pd.factorize(w.rk)[0]; G=g.max()+1
j=None
try:
    a=pd.read_csv(R+'ci/51566261205/residual_member_1224/A_mem.csv',nrows=3); print('A_mem',list(a.columns))
except Exception as e: print(e)
coef={'own':.8099451107914821,'riv':.7722498338740942}
lsm=lambda u:u-np.log(np.bincount(g,np.exp(u),G))[g]
lb=np.log(w.bfsp.to_numpy()); q=np.exp(lsm(-lb)); L={}
for a in ('stn','rob','cond','ir','placebo'):
    base=-np.log(w[a].to_numpy()); s=mm.backtest(pd.DataFrame({'date':w.race_date,'race':w.race,'horse':w.horse_name,'track':w.track,'race_type':w.race_type,'code':w.race_code,'dist':w.dist_furlongs,'price':w[a],'bsp':w.bfsp,'jockey':'','trainer':''}),coef).reindex(w.index).fillna(0).to_numpy()
    L[a]=lsm(base); L[a+'+mem']=lsm(base-s)
E={k:np.abs(-v-lb) for k,v in L.items()}; warm=(w.race_date>='2025-04-01').to_numpy(); n=1/np.bincount(g)[g]
def boot(x,m):
    a=np.bincount(g[m],x[m],G); b=np.bincount(g[m],minlength=G); u=b>0; a,b=a[u],b[u]; i=np.random.default_rng(7).integers(0,len(a),(1000,len(a))); r=a[i].sum(1)/b[i].sum(1); return a.sum()/b.sum(),*np.quantile(r,[.05,.95])
sh=lambda t:f'{t[0]:+.4f} ({t[1]:+.4f} to {t[2]:+.4f})'
for lab,m in (('all folds',np.ones(len(w),bool)),('from Apr 2025 (memory filled)',warm)):
    print(lab,m.sum(),{k:round(float(v[m].mean()),4) for k,v in E.items()})
    for a,b in (('rob','stn'),('rob','placebo'),('rob+mem','stn+mem'),('stn+mem','stn'),('rob+mem','stn'),('cond','stn'),('ir','stn'),('placebo','stn')):
        ce=q*(L[b]-L[a])*1e3
        c=np.bincount(g[m],ce[m],G); u=np.bincount(g[m],minlength=G)>0; c=c[u]; i=np.random.default_rng(7).integers(0,len(c),(1000,len(c))); cc=c[i].mean(1)
        print(f'   {a} less {b}: error {sh(boot(E[a]-E[b],m))}; CE x1000 {c.mean():+.2f} ({np.quantile(cc,.05):+.2f} to {np.quantile(cc,.95):+.2f})')
np.save(R+'rob/corr.npy',np.corrcoef([L['rob']-L['stn'],L['stn+mem']-L['stn'],-lb-L['stn']])); print('correlation of the shifts rob-stn, memory, truth\n',np.load(R+'rob/corr.npy').round(3))
w['d']=E['rob']-E['stn']; w['dm']=E['rob+mem']-E['stn+mem']
for c in ('fold_idx','race_code'): print(w.groupby(c)[['d','dm']].mean().round(4).T.to_string())
w['band']=pd.cut(w.stn,[1,4,8,16,32,64,1e9]); print(w.groupby('band',observed=True)[['d','dm']].mean().round(4).T.to_string()); w['mth']=w.race_date.str[:7]; print(w.groupby('mth')[['d','dm']].mean().round(4).T.to_string())

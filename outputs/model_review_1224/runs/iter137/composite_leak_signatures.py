# signatures of a leak in the composite block's gain; the seven blocks' arm (no leak: rob-blocks-cut-1224) and the miss memory as clean controls
import os,sys; os.environ['OMP_NUM_THREADS']='1'; sys.path.insert(0,'/home/user/ashcroft')
import numpy as np,pandas as pd
from model import miss_memory as mm
B='/tmp/claude-0/s/497895850109/scratchpad/rev/ci/'; D=B+'51574094428/'; K=['race_date','race_time','track','horse_name']
r=lambda p,c: pd.read_csv(p,usecols=K+['predicted_bfsp']+c,engine='pyarrow').drop_duplicates(K)
w=r(D+'oos_stn2.csv',['bfsp','won','race_type','race_code','dist_furlongs','fold_idx','placing_numerical']).rename(columns={'predicted_bfsp':'stn'})
for n,p in (('cx',D+'oos_cx2.csv'),('rob',B+'51552786201/oos_fxhm_rob.csv'),('stn1',B+'51552786201/oos_fxhm_stn.csv')): w=w.merge(r(p,[]).rename(columns={'predicted_bfsp':n}),on=K,validate='one_to_one')
w['race_date']=w.race_date.astype(str).str[:10]; w=w[w.bfsp>1]; w['race']=w.track+'|'+w.race_time.astype(str); w['rk']=w.race_date+'|'+w.race; w=w[w.groupby('rk').bfsp.transform('size')>1].sort_values(['race_date','rk','horse_name']).reset_index(drop=True)
g=pd.factorize(w.rk)[0]; G=g.max()+1; n=np.bincount(g); cen=lambda x:x-(np.bincount(g,x)/n)[g]; lsm=lambda u:u-np.log(np.bincount(g,np.exp(u),G))[g]
lb=np.log(w.bfsp.to_numpy()); won=w.won.astype(float).to_numpy(); bl=lsm(-lb)
def mem(c):
    s=mm.backtest(pd.DataFrame({'date':w.race_date,'race':w.race,'horse':w.horse_name,'track':w.track,'race_type':w.race_type,'code':w.race_code,'dist':w.dist_furlongs,'price':w[c],'bsp':w.bfsp,'jockey':'','trainer':''}),{'own':.8099451107914821,'riv':.7722498338740942}).reindex(w.index).fillna(0).to_numpy(); return lsm(-np.log(w[c].to_numpy())-s)
L={c:lsm(-np.log(w[c].to_numpy())) for c in('stn','cx','rob','stn1')}; L['stn+mem'],L['cx+mem']=mem('stn'),mem('cx')
E={k:np.abs(-v-lb) for k,v in L.items()}; fill=(w.race_date>='2025-04-01').to_numpy()
print('error, all',{k:round(float(v.mean()),4) for k,v in E.items()},'| from Apr 2025',{k:round(float(v[fill].mean()),4) for k,v in E.items()})
sh={'cx':cen(L['cx']-L['stn']),'rob':cen(L['rob']-L['stn1']),'memory':cen(L['stn+mem']-L['stn'])}; miss=cen(-lb-L['stn'])
print('correlations of the shifts\n',pd.DataFrame(np.corrcoef([*sh.values(),miss]),index=[*sh,'the miss'],columns=[*sh,'the miss']).round(3).to_string())
# 1. own RESULT: does the shift say anything of the winner beyond the BSP? conditional logit, Newton
def logit(X):
    b=np.zeros(X.shape[1]); b[0]=1
    for _ in range(30):
        p=np.exp(lsm(X@b)); m=np.column_stack([np.bincount(g,p*x)[g] for x in X.T]); gr=X.T@(won-p*np.bincount(g,won)[g]); H=((X-m)*(p*np.bincount(g,won)[g])[:,None]).T@(X-m); d=np.linalg.solve(H,gr); b=b+d
        if abs(d).max()<1e-9: break
    return b,np.sqrt(np.diag(np.linalg.inv(H)))
for k,s in sh.items(): b,se=logit(np.column_stack([bl,s])); print(f'1. winner beyond the BSP, weight on the {k} shift {b[1]:+.3f} (se {se[1]:.3f})')
# 2. LATER prices of the same horse: next run's miss on this shift given this miss
nx=w.groupby('horse_name').cumcount(ascending=False)>0; i=np.arange(len(w)); w['i']=i; w['next']=w.groupby('horse_name')['i'].shift(-1); w['gap']=(pd.to_datetime(w.groupby('horse_name').race_date.shift(-1))-pd.to_datetime(w.race_date)).dt.days
a=w.index[w.next.notna()&(w.gap>0)].to_numpy(); j=w.next[a].astype(int).to_numpy()
for k,s in sh.items():
    X=np.column_stack([np.ones(len(a)),miss[a],s[a]]); y=miss[j]; b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*e.var()); print(f'2. next run miss on this {k} shift, given this miss {b[2]:+.3f} (se {se[2]:.3f}); this miss {b[1]:+.3f}')
# 3. gain by how soon the horse runs again, and by whether it ran before in the file
d=E['cx']-E['stn']; w['d']=d; w['b']=pd.cut(w.gap.fillna(9999),[0,7,14,30,60,120,400,9999],labels=['1-7','8-14','15-30','31-60','61-120','121-400','none held']); print('3. cx gain by days to the next run',w.groupby('b',observed=True).d.mean().round(4).to_dict())
prev=w.groupby('horse_name').cumcount(); w['p']=prev.clip(upper=5); print('   by earlier runs in the file',w.groupby('p').d.mean().round(4).to_dict()); w['band']=pd.cut(w.stn,[1,4,8,16,32,64,1e9]); print('   by our price',{str(k):v for k,v in w.groupby('band',observed=True).d.mean().round(4).items()}); w['m']=w.race_date.str[:7]; print('   by month',w.groupby('m').d.mean().round(4).to_dict())

"""Independent rebuild (verifier). Own features, own folds 2024Q3-2025Q4, own models; does the improved forecast hold on 2024H2, which the model reviewer never scored?
and does the best combined forecast (P(ran) and price, both improved) make back-then-SP pay? Races to 31 Dec 2025 only."""
import re, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
B='review/'; D=B+'data/'; O=B+'verify_edge/'
p=pd.read_parquet(D+'antepost_turnup/turnup_panel.parquet'); mk=pd.read_parquet(D+'antepost_phase0/historic_markets.parquet').set_index('market_id')
p['nm']=p.market_id.map(mk.market_name); p['off']=pd.to_datetime(p.market_id.map(mk.market_time),utc=True)
p=p[(p.race_date<='2025-12-31')&~p.nm.str.contains(r'w/o|to be placed',case=False)&~p.market_id.isin(['1.213087736','1.235922914'])].reset_index(drop=True)
p['t']=p.off-pd.to_timedelta(p.days_out,unit='D'); p['A']=np.exp(p.log_ltp); p['ran']=(p.y=='ran').astype(int)
p['live']=(p.has_price==1)&(p.marked_out==0); g=[p.market_id,p.mark]
inv=(1/p.A).where(p.live); p['book']=inv.groupby(g).transform('sum'); p['sh']=inv/p.book; p['nlive']=(p.marked_out==0).groupby(g).transform('sum'); p['rk']=p.A.where(p.live).groupby(g).rank()
# the horse's other markets: only rows whose own mark time is at or before t, race still to come, not marked out then
p['i']=p.index; s=p[['name_norm','market_id','t','off','sh','marked_out','A']]
j=p.loc[p.live,['i','name_norm','market_id','t','off']].merge(s,on='name_norm',suffixes=('','_o')); j=j[(j.market_id!=j.market_id_o)&(j.t_o<=j.t)&(j.off_o>j.t)]
j=j.sort_values('t_o').drop_duplicates(['i','market_id_o'],keep='last'); j['gap']=(j.off_o-j.off).dt.total_seconds()/86400
lv=j[j.marked_out_o==0] if 'marked_out_o' in j else j[j.marked_out==0]
p['x_n']=lv.groupby('i').size().reindex(p.i).fillna(0).values
nr=lv[lv.gap.abs()<=10]; p['x_near']=nr.groupby('i').sh.max().reindex(p.i).values; p['x_nn']=nr.groupby('i').size().reindex(p.i).fillna(0).values
p['x_far']=lv[lv.gap.abs()>10].groupby('i').sh.max().reindex(p.i).values
p['x_out']=j[(j.marked_out if 'marked_out_o' not in j else j.marked_out_o)==1].groupby('i').size().reindex(p.i).fillna(0).values
p['x_r']=np.log(p.x_near/p.sh); p['x_rf']=np.log(p.x_far/p.sh)
from sys import path; path.insert(0,'.'); import sys; sys.dont_write_bytecode=True
from antepost import turnup as tu, price as pr
tu.LGB_PARAMS['num_threads']=1; pr.PRICE_PARAMS['num_threads']=1
F0=['days_out','log_ltp','sh','book','nlive','rk','age','log_ntr','susp','chg_prev','chg_prev2','days_listed','ireland','days_since_run','runs_365','ran_14']
X=['x_n','x_nn','x_out','x_r','x_rf']
SM=dict(learning_rate=.03,num_leaves=7,min_data_in_leaf=150,lambda_l2=20,feature_fraction=.5,bagging_fraction=.8,bagging_freq=1,verbose=-1,num_threads=1)
def bag(par,Xa,ya,Xb,R,seeds=(1,2,3)): return np.mean([lgb.train(dict(SM,seed=s,**par),lgb.Dataset(Xa,ya),R).predict(Xb) for s in seeds],0)
def lin(d,cross=1):
    lp=d.log_ltp; ld=np.log(d.days_out); c=[lp,lp**2,ld,lp*ld,np.log(d.nlive),np.log(d.rk),np.log1p(d.age.clip(0)),d.log_ntr,np.log1p(d.days_since_run.fillna(365)),d.days_since_run.isna(),np.log1p(d.runs_365.fillna(0)),d.ran_14,d.chg_prev.fillna(0).clip(-2,2),d.susp]
    if cross: c+=[np.log1p(d.x_n),np.log1p(d.x_nn),np.log1p(d.x_out),d.x_r.fillna(-1).clip(-4,4),d.x_r.isna(),d.x_rf.fillna(-1).clip(-4,4),d.x_rf.isna()]
    return np.nan_to_num(np.column_stack(c).astype(float))
p['q']=pd.PeriodIndex(pd.to_datetime(p.race_date),freq='Q').astype(str); out=[]
for q in ['2024Q3','2024Q4','2025Q1','2025Q2','2025Q3','2025Q4']:
    tr=p[p.q<q]; te=p[(p.q==q)&p.live].copy(); a=tr[tr.live]
    ds=tr.drop_duplicates('market_id').race_date.sort_values(); cut=ds.iloc[int(len(ds)*.8)]; u,v=tr[tr.race_date<cut],tr[tr.race_date>=cut]
    m,r=tu.fit_gbm(u,v); m,_=tu.fit_gbm(tr,None,r); P=m.predict(te[tu.FEATURES]); te['c_ran'],te['c_void']=P[:,1],P[:,2]
    te['b2']=tu.fit_logit(tr)(te)[:,1]
    bo=dict(objective='binary'); te['n_base']=bag(bo,a[F0],a.ran,te[F0],300)
    gb=bag(bo,a[F0+X],a.ran,te[F0+X],300); te['n_x']=gb
    s=StandardScaler().fit(lin(a)); lo=LogisticRegression(C=.05,max_iter=3000).fit(s.transform(lin(a)),a.ran).predict_proba(s.transform(lin(te)))[:,1]
    l=lambda z:np.log(z/(1-z)); te['n_ens']=1/(1+np.exp(-(l(gb)+l(lo))/2))
    # price: current; and move ante-post price -> SP, L1, cross features
    pa,pb=pr.price_rows(u),pr.price_rows(v); m2,r2=pr.fit_price_gbm(pa,pb); pt=pr.price_rows(tr); m3,_=pr.fit_price_gbm(pt,None,r2); te['c_mu']=m3.predict(te[tu.FEATURES]); te['p2']=pr.fit_linear(pt)(te)
    w=pt[pt.live]; te['n_mu']=te.log_ltp+bag(dict(objective='l1'),w[F0+X],w.z-w.log_ltp,te[F0+X],300)
    # smearing E[exp(z-hat - z)] learned on the inner held-out block, A<=20
    uu,vv=pa[pa.live],pb[pb.live]; h=vv.log_ltp+bag(dict(objective='l1'),uu[F0+X],uu.z-uu.log_ltp,vv[F0+X],300); k=(vv.A<=20).values
    te['n_sm']=np.exp(h-vv.z)[k].mean(); te['c_sm']=np.exp(m2.predict(vv[tu.FEATURES])-vv.z)[k].mean(); te['cut']=tr.race_date.max(); out.append(te); print(q,len(te),te.market_id.nunique(),r,r2,te.n_sm.iloc[0].round(3),flush=True)
o=pd.concat(out); o.to_parquet(O+'v1.parquet')

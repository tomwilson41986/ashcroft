from vlib import *
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.linear_model import LogisticRegression
def bll(p,y): p=np.clip(p,1e-6,1-1e-6); return -(y*np.log(p)+(1-y)*np.log(1-p))
def slope(p,y): 
    z=np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))).reshape(-1,1); return LogisticRegression(C=1e6).fit(z,y).coef_[0,0]
def bfit(tr,va,F=tu.FEATURES,rounds=None):
    pa=dict(tu.LGB_PARAMS,objective="binary"); pa.pop("num_class"); y=lambda d:(d.y=="ran").astype(int)
    if rounds: return lgb.train(pa,lgb.Dataset(tr[F],y(tr)),rounds),rounds
    t=lgb.Dataset(tr[F],y(tr)); b=lgb.train(pa,t,3000,valid_sets=[lgb.Dataset(va[F],y(va),reference=t)],callbacks=[lgb.early_stopping(100,verbose=False)]); return b,b.best_iteration
# (1) curves: fit to Jun 25, Jul-Dec 25
tr,va,te=pr.splits(P); t=lgb.train(tu.LGB_PARAMS,lgb.Dataset(tr[tu.FEATURES],tu.y_index(tr.y)),400); yi=tu.y_index(va.y); ran=(va.y=="ran").values.astype(float); vd=(va.y=="void").values
print("void share rows",[(d.y=="void").mean().round(4) for d in (tr,va,te)])
vm=va.groupby("market_id").y.apply(lambda s:(s=="void").mean()); big=va.market_id.isin(vm[vm>.2].index).values; print("races>20% void",vm[vm>.2].index.map(MK.market_name).tolist(),big.sum())
for r in (20,44,100,150,200,300,400):
    p=t.predict(va[tu.FEATURES],num_iteration=r); l=tu.row_logloss(p,yi); q=np.quantile(p[:,1],[.1,.9])
    print(r,"3cls",l.mean().round(4),"void",l[vd].mean().round(3),"nonvoid",l[~vd].mean().round(4),"exBig",l[~big].mean().round(4),"bin",bll(p[:,1],ran).mean().round(4),"ece",round(tu.ece(p[:,1],ran),4),"slope",slope(p[:,1],ran).round(3),"dec1/10",p[:,1][p[:,1]<=q[0]].mean().round(3),p[:,1][p[:,1]>=q[1]].mean().round(3))
# (2) published 2026 predictions
T=pd.read_parquet(D+"antepost_turnup/turnup_test_predictions.parquet"); T=T.merge(P[["market_id","selection_id","mark","marked_out","has_price","days_out","bsp"]],on=["market_id","selection_id","mark"])
y=(T.y=="ran").values.astype(float); yi=tu.y_index(T.y); L={k:tu.row_logloss(T[[f"{k}_{c}" for c in tu.CLASSES]].values,yi) for k in ("model","b1_table","b2_logit")}
g=L["b1_table"]-L["model"]; v=(T.y=="void").values; ayr=T.market_id.map(MK.market_name).str.contains("Ayr Gold Cup").values
print("gain v B1",g.mean(),"void rows share of gain",g[v].sum()/g.sum(),"Ayr share",g[ayr].sum()/g.sum(),"void share rows",v.mean(),"void share of model loss",L["model"][v].sum()/L["model"].sum(),"meanPvoid",T.model_void.mean())
print("without Ayr",(-g[~ayr]).mean(),boot(-g[~ayr],T.market_id[~ayr]),"nonvoid",(-g[~v]).mean(),boot(-g[~v],T.market_id[~v]))
s=((T.has_price==1)&(T.days_out<=60)).values
for b in ("b1_table","b2_logit"):
    d=bll(T.model_ran.values,y)-bll(T[b+"_ran"].values,y); print("binary priced60-3 model less",b,d[s].mean().round(4),boot(d[s],T.market_id[s]))
print("bin ll",bll(T.model_ran.values,y)[s].mean(),bll(T.b2_logit_ran.values,y)[s].mean(),"AUC pooled priced",roc_auc_score(y[s],T.model_ran[s]),roc_auc_score(y[s],T.b2_logit_ran[s]),"slope",slope(T.model_ran.values,y),slope(T.b2_logit_ran.values,y))
h=s&(T.model_ran>=.6).values; print("P>=.6",h.sum(),T.model_ran[h].mean(),y[h].mean())
# (3) walk-forward half years, side/no-winner markets out, 3-class vs binary, SNAP features, B2
from antepost import paper as pp
Q=P[~P.market_id.isin(SIDE|NOWIN)]; rd=pd.to_datetime(Q.race_date)
A=[]
for a,b in (("2024-07-01","2025-01-01"),("2025-01-01","2025-07-01"),("2025-07-01","2026-01-01")):
    pre=Q[rd<a]; ho=Q[(rd>=a)&(rd<b)&(Q.has_price==1)].copy(); ds=pre.race_date.drop_duplicates().sort_values(); cut=ds.iloc[int(len(ds)*.7)]
    f,st=pre[pre.race_date<cut],pre[pre.race_date>=cut]
    m3,r3=tu.fit_gbm(f,st); m3,_=tu.fit_gbm(pre,None,r3); mb,rb=bfit(f,st); mb,_=bfit(pre,None,rounds=rb); ms,rs=bfit(f,st,pp.SNAP_FEATURES); ms,_=bfit(pre,None,pp.SNAP_FEATURES,rs)
    ho["p3"]=m3.predict(ho[tu.FEATURES])[:,1]; ho["pb"]=mb.predict(ho[tu.FEATURES]); ho["ps"]=ms.predict(ho[pp.SNAP_FEATURES]); ho["b2"]=tu.fit_logit(pre)(ho)[:,1]; print(a,"rounds",r3,rb,rs); A.append(ho)
A=pd.concat(A); y=(A.y=="ran").values.astype(float)
for c in ("p3","pb","ps","b2"): print(c,"ll",bll(A[c].values,y).mean().round(4),"ece",round(tu.ece(A[c].values,y),4),"slope",slope(A[c].values,y).round(3),"auc",round(roc_auc_score(y,A[c]),4))
for a,b in (("pb","p3"),("pb","b2"),("p3","b2"),("ps","b2"),("ps","pb")): d=bll(A[a].values,y)-bll(A[b].values,y); print(a,"-",b,d.mean().round(4),boot(d,A.market_id))
A.to_pickle("wf.pkl")

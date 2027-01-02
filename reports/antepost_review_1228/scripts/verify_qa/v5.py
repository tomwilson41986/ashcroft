from vlib import *
# published price predictions
T=pd.read_parquet(D+"antepost_price/price_test_predictions.parquet"); 
def rep(t,n):
    e={k:(t["pred_"+k]-t.z).abs() for k in ("model","p1_shift","p2_linear")}
    print(n,len(t),{k:round(v.mean(),4) for k,v in e.items()},[(k,round((e["model"]-e[k]).mean(),4),boot(e["model"]-e[k],t.market_id)) for k in ("p1_shift","p2_linear")]); return e
e=rep(T,"published"); s=T.market_id.isin(SIDE).values; rep(T[~s],"minus side"); d=(e["model"]-e["p2_linear"]); print("side share of gain v P2",d[s].sum()/d.sum(),"n",s.sum(),MK.loc[T[s].market_id.unique(),"market_name"].tolist())
def fit(df,tag):
    r=pr.price_rows(df); rd=pd.to_datetime(r.race_date); out=[]
    for a,b in (("2024-07-01","2025-01-01"),("2025-01-01","2025-04-01"),("2025-04-01","2025-07-01"),("2025-07-01","2025-10-01"),("2025-10-01","2026-01-01")):
        pre,ho=r[rd<a],r[(rd>=a)&(rd<b)].copy(); ds=pre.race_date.drop_duplicates().sort_values(); cut=ds.iloc[int(len(ds)*.7)]
        _,n=pr.fit_price_gbm(pre[pre.race_date<cut],pre[pre.race_date>=cut]); m,_=pr.fit_price_gbm(pre,None,n)
        ho["pred_model"]=m.predict(ho[tu.FEATURES]); ho["pred_p1_shift"]=pr.fit_shift(pre)(ho); ho["pred_p2_linear"]=pr.fit_linear(pre)(ho); ho["f"]=a; out.append(ho)
    o=pd.concat(out); rep(o,tag+" WF 24H2-25"); rep(o[o.f>="2025"],tag+" WF 2025"); [rep(g,tag+" "+k) for k,g in o.groupby("f")]
    for c in ("log_ltp","pred_model","pred_p2_linear"): print("conc",c,pr.concordance(o,o[c].values))
fit(P,"all"); C=P[~P.market_id.isin(SIDE)]; fit(C,"clean"); 
r=pr.price_rows(C); tr,va,te=pr.splits(r); _,n=pr.fit_price_gbm(tr,va); tv=pd.concat([tr,va]); m,_=pr.fit_price_gbm(tv,None,n); te=te.copy(); te["pred_model"]=m.predict(te[tu.FEATURES]); te["pred_p1_shift"]=pr.fit_shift(tv)(te); te["pred_p2_linear"]=pr.fit_linear(tv)(te); print("audit refit clean 2026 rounds",n); rep(te,"2026 clean")
# median offset
z=pr.price_rows(P); z["g"]=z.z-z.log_ltp; pl=z.market_id.isin([m for m in SIDE if "Placed" in MK.loc[m,"market_name"]]); print("med log(BSP/LTP) place",z[pl].g.median(),"all",z.g.median())

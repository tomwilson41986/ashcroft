from vsim import *
from v4lib import *
b=gb(); print("countries in books",CAT.drop_duplicates("market_id").country.value_counts().to_dict(),"GBIE rows",len(b),"of",len(B))
C,AV,sp=costs(); of=ev.fill_price
tr,va,te=pr.splits(P); t0,r=tu.fit_gbm(tr,va); t1,_=tu.fit_gbm(pd.concat([tr,va]),None,r); t2,pm2,err=ev.models(tr,va,True)
for d in ("2026-11-17","2026-11-22","2026-12-27"):
    s=ev.spread_by_band(B[B.day<=d]); e=ev.bets(ev.score(te,t2,pm2,err,s),0.); hs=np.array([s[f"b{i}"]/2 for i in range(6)]); print(d,"EV",S(e),"TO",S(sim(to.scored(te,t1),.6,.3,(1/(1+hs),1+hs))))
lt=np.exp(e.log_ltp); w=1/lt; print("EV130 >=100",(lt>=100).mean(),"1/price wt",(e.ret*w).sum()/w.sum(),"mean ltp",lt.mean(),"race-equal",e.groupby("market_id").ret.mean().mean(),"top4 races",e.market_id.value_counts().head(5).tolist(),"pred",e.ev.mean(),"p",e.p_ran.mean(),(e.y=="ran").mean())
# threads
tu.LGB_PARAMS["num_threads"]=4; pr.PRICE_PARAMS["num_threads"]=4; a=ev.bets(ev.score(te,*ev.models(tr,va,True),sp),0.); print("4 threads",S(a)); tu.LGB_PARAMS["num_threads"]=1; pr.PRICE_PARAMS["num_threads"]=1
for sd in (1,2,3): 
    tu.LGB_PARAMS["seed"]=sd; pr.PRICE_PARAMS["seed"]=sd; print("seed",sd,"valid only",S(ev.bets(ev.score(va,*ev.models(tr,va,False),sp),0.)),"TO valid",S(sim(to.scored(va,tu.fit_gbm(tr,va)[0]),.6,.3,C["code"])))
tu.LGB_PARAMS["seed"]=7; pr.PRICE_PARAMS["seed"]=7
# sim-9 last at d7
for nm,D_,t in (("2026",te,t1),("H2",va,t0)):
    z=sim(to.scored(D_,t),.6,.3,C["code"]); l=D_.sort_values("days_out").drop_duplicates(["market_id","selection_id"])[["market_id","selection_id","days_out"]]; z=z.merge(l,on=["market_id","selection_id"]); m=(z.how=="last")&(z.days_out>=7); print(nm,"last at >=d7",m.sum(),"ret held instead",np.where(m,z.settle,z.ret).mean(), "entry age"); 
# entry/exit staleness
s=to.entries(to.scored(te,t1),.6); print("entry LTP age days median/p75/p90",s.age.quantile([.5,.75,.9]).round(1).tolist())
# data-5 race
for k in ("Ultima","Kim Muir"): q=RN[RN.market_id.isin(MK[MK.market_name.str.contains(k,na=False)].index)&(RN.label=="ran")]; print(k,q.groupby(["race_day_used","event_name"]).size().to_dict())
q=RN[(RN.market_id=="1.213087736")]; print(q[["runner_name","label","race_date","race_day_used","race_event_id","removed_at"]].head(3).values.tolist())
# drop moved markets & dup names on 2026 not scored; feature drops in WF
Q=P[~P.market_id.isin(SIDE|NOWIN)]; rd=pd.to_datetime(Q.race_date); from antepost import paper as pp
sets={"all":tu.FEATURES,"-month":[f for f in tu.FEATURES if f!="month"],"-n":[f for f in tu.FEATURES if f not in("n_listed","n_priced")],"-age,ntr,susp":[f for f in tu.FEATURES if f not in("age","log_ntr","susp")],"SNAP":pp.SNAP_FEATURES}
R={k:[] for k in sets}; G=[]
for a,b_ in (("2024-07-01","2025-01-01"),("2025-01-01","2025-07-01"),("2025-07-01","2026-01-01")):
    pre=Q[rd<a]; ho=Q[(rd>=a)&(rd<b_)&(Q.has_price==1)&(Q.marked_out==0)&(Q.days_out<=60)]; ds=pre.race_date.drop_duplicates().sort_values(); cut=ds.iloc[int(len(ds)*.7)]; f,st=pre[pre.race_date<cut],pre[pre.race_date>=cut]; y=(ho.y=="ran").values.astype(float); G.append(ho.market_id.values)
    for k,F in sets.items():
        _,n=bfit(f,st,F); m,_=bfit(pre,None,F,n); R[k].append(bll(m.predict(ho[F]),y))
    R.setdefault("b2",[]).append(bll(tu.fit_logit(pre)(ho)[:,1],y))
    OF=tu.FEATURES; tu.FEATURES=pp.SNAP_FEATURES; _,n=tu.fit_gbm(f,st); m,_=tu.fit_gbm(pre,None,n); R.setdefault("SNAP3",[]).append(bll(m.predict(ho[pp.SNAP_FEATURES])[:,1],y)); tu.FEATURES=OF
g=np.concatenate(G)
for k in R: d=np.concatenate(R[k])-np.concatenate(R["all"]); e2=np.concatenate(R[k])-np.concatenate(R["b2"]); print(k,"v all",d.mean().round(4),boot(d,g),[round((x-y).mean(),4) for x,y in zip(R[k],R["all"])],"v b2",e2.mean().round(4))

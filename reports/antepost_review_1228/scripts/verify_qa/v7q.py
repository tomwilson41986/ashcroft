from vsim import *
import re
C,AV,sp=costs(); kb,kl=C["windowPH"]; kbt=C["touch"][0]
Q=P[~P.market_id.isin(SIDE|NOWIN)&(P.race_date<="2025-12-31")].copy(); rd=pd.to_datetime(Q.race_date); O=[]
FOLD=(("2024-07-01","2024-10-01"),("2024-10-01","2025-01-01"),("2025-01-01","2025-04-01"),("2025-04-01","2025-07-01"),("2025-07-01","2025-10-01"),("2025-10-01","2026-01-01")); SE=(7,1,2,3,4)
for a,b in FOLD:
    pre=Q[rd<a]; ho=Q[(rd>=a)&(rd<b)].copy(); ds=pre.race_date.drop_duplicates().sort_values(); cut=ds.iloc[int(len(ds)*.8)]; f,st=pre[pre.race_date<cut],pre[pre.race_date>=cut]
    for s in SE:
        tu.LGB_PARAMS["seed"]=s; pr.PRICE_PARAMS["seed"]=s; t,pm,err=ev.models(f,st,True)
        z=t.predict(ho[tu.FEATURES]); ho[f"r{s}"],ho[f"v{s}"]=z[:,1],z[:,2]; ho[f"m{s}"]=pm.predict(ho[tu.FEATURES])+ho.mark.map({k:e[0] for k,e in err.items()}).fillna(0); 
        ho["sd"]=ho.mark.map({k:e[1] for k,e in err.items()}).fillna(.7)
    O.append(ho)
O=pd.concat(O).reset_index(drop=True); O["ltp"]=np.exp(O.log_ltp); L=O[(O.has_price==1)&(O.marked_out==0)&O.days_out.between(3,60)].copy(); L["bd"]=BI(L.ltp)
def settle(d,A): return np.select([d.y=="ran",d.y=="void"],[net(A/d.bsp-1),0.],-1.)
L["z0"]=settle(L,L.ltp); L["zm"]=settle(L,L.ltp*kbt[L.bd]); L["zc"]=settle(L,L.ltp*C["code"][0][L.bd])
print("all live rows",len(L),L.market_id.nunique(),"all z0",L.z0.mean(),"<=20",L[L.ltp<=20].z0.mean(),"measured",L[L.ltp<=20].zm.mean(),"code",L[L.ltp<=20].zc.mean()); n=0
def evx(r,v,m,k): return r*net(L.ltp*k[L.bd]*np.exp(-m+L.sd**2/2)-1)-(1-r-v)
def one(s): return L[s].sort_values("days_out",ascending=False).drop_duplicates(["market_id","selection_id"])
W={}
for s in list(SE)+["avg"]:
    r,v,m=[(L[[f"{c}{x}" for x in SE]].mean(axis=1) if s=="avg" else L[f"{c}{s}"]) for c in "rvm"]
    e=evx(r,v,m,kbt); d=one((e>0)&(L.ltp<=20)); print("EV>0 cap20 seed",s,len(d),d.market_id.nunique(),"measured",round(d.zm.mean(),4),boot(d.zm,d.market_id),"LTP",round(d.z0.mean(),4),boot(d.z0,d.market_id)); n+=1
    W[s]=d
L["e0"]=evx(L[[f"r{x}" for x in SE]].mean(axis=1),L[[f"v{x}" for x in SE]].mean(axis=1),L[[f"m{x}" for x in SE]].mean(axis=1),np.ones(6)); L["dec"]=pd.qcut(L.e0,10,labels=False)
print(L.groupby("dec").agg(n=("z0","size"),pred=("e0","mean"),real=("z0","mean"),ltp=("ltp","median")).round(3)); t=L[L.dec==9]; print("top dec CI",boot(t.z0,t.market_id)); n+=1
r=L[[f"r{x}" for x in SE]].mean(axis=1); t=L[r>=r.quantile(.9)]; print("top P(ran) dec z0",t.z0.mean(),boot(t.z0,t.market_id)); n+=1
print("stop"); raise SystemExit
g=O.sort_values("days_out"); last=g[(g.has_price==1)].drop_duplicates(["market_id","selection_id"])[["market_id","selection_id","mark","ltp","days_out"]].rename(columns={"ltp":"xl","days_out":"xd","mark":"xm"})
anym=g.drop_duplicates(["market_id","selection_id"])[["market_id","selection_id","marked_out"]].rename(columns={"marked_out":"fin"})
d=W["avg"].merge(last,on=["market_id","selection_id"]).merge(anym,on=["market_id","selection_id"]); A=d.ltp*kbt[d.bd]; ok=(d.xd<d.days_out)&(d.fin==0)
for nm,k in (("last@LTP",np.ones(6)),("last@measured lay",kl)):
    x=np.where(d.y=="void",0,np.where(ok,net(A/(d.xl*k[BI(d.xl)])-1),d.zm)); print("exit",nm,round(x.mean(),4),boot(x,d.market_id)); n+=1
print("exit SP",d.zm.mean(),"n",len(d))
# trade-out / hold walk-forward p 0.6
for p in (.6,.7):
    Z=O.assign(p_ran=O[[f"r{x}" for x in SE]].mean(axis=1))
    for nm,c,av,md in (("zero",C["zero"],None,"trade"),("measured",C["windowPH"],None,"trade"),("measured hold SP",C["windowPH"],None,"hold")): print("WF trade-out .3 p",p,nm,S(sim(Z,p,.3,c,av,md))); n+=1
# direct return: predicted from features, zero-cost and spread, one-year WF 2025
import lightgbm as lgb
def tret(D_):
    s=D_.sort_values("days_out"); s=s[(s.has_price==1)]; la=s.drop_duplicates(["market_id","selection_id"])[["market_id","selection_id","ltp","days_out"]].rename(columns={"ltp":"xl","days_out":"xd"}); fi=D_.sort_values("days_out").drop_duplicates(["market_id","selection_id"])[["market_id","selection_id","marked_out"]].rename(columns={"marked_out":"fin"})
    e=D_[(D_.has_price==1)&(D_.marked_out==0)&D_.days_out.between(14,60)].merge(la,on=["market_id","selection_id"]).merge(fi,on=["market_id","selection_id"]); 
    for nm,k in (("g0",C["zero"]),("gs",C["windowPH"])):
        A=e.ltp*k[0][BI(e.ltp)]; e[nm]=np.where(e.y=="void",0,np.where((e.fin==0)&(e.xd<e.days_out),net(A/(e.xl*k[1][BI(e.xl)])-1),settle(e,A)))
    return e
Q["ltp"]=np.exp(Q.log_ltp); E=tret(Q); X=[]
for a,b in FOLD[1:]:
    tr=E[E.race_date<a]; te=E[(E.race_date>=a)&(E.race_date<b)].copy(); m=lgb.train(dict(objective="regression",num_leaves=7,learning_rate=.03,min_data_in_leaf=100,lambda_l2=5,feature_fraction=.7,num_threads=1,verbose=-1,seed=7),lgb.Dataset(tr[tu.FEATURES],tr.g0.clip(upper=3)),150); te["s"]=m.predict(te[tu.FEATURES]); X.append(te)
X=pd.concat(X); X["dec"]=pd.qcut(X.s,10,labels=False); print("direct return deciles zero-cost",X.groupby("dec").g0.mean().round(3).to_dict()); t=X[X.dec==9]; print("top zero",t.g0.mean(),boot(t.g0,t.market_id),"spread",t.gs.mean(),boot(t.gs,t.market_id),len(t)); n+=2
print("variants",n)
# race type flags v joined event name
u=P.drop_duplicates("market_id").copy(); et=RN[RN.label=="ran"].groupby("market_id").event_name.agg(lambda s:s.mode().iloc[0]); u["et"]=u.market_id.map(et); u=u[u.et.notna()]; hc=u.et.str.contains("Hcap",case=False); jm=u.et.str.contains(r"Chs|Hrd|NHF|Hurdle|Chase",case=False)
print("flags n",len(u),"handicap wrong",(hc!=(u.handicap==1)).sum(),"false",((u.handicap==1)&~hc).sum(),"missed",((u.handicap==0)&hc).sum(),"jumps wrong",(jm!=(u.jumps==1)).sum(),"false",((u.jumps==1)&~jm).sum(),"missed",((u.jumps==0)&jm).sum())
# break-even NRNB
c=.02; R=P[(P.race_date<="2025-12-31")&(P.has_price==1)&(P.log_ltp>np.log(3))&(P.log_ltp<=np.log(20)+1e-9)]
for k in ("d60","d45","d30","d14","d7","d3"):
    q=R[(R["mark"]==k)]; w=q[q.y=="ran"]; v=(np.exp(w.log_ltp)*(1-c)/(w.bsp-c)).mean(); pn=len(w)/(q.y!="void").sum(); print(k,"value if ran",round(v,3),"p_ran",round(pn,3),"BE NRNB",round(1/v,3),"BE all-in",round(1/(pn*v),3))

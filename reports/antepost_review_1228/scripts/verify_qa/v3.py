from vsim import *
from itertools import product
C,AV,sp=costs(); print("costs"); [print(k,np.round(v[0],3),np.round(v[1],3)) for k,v in C.items()]; print("avail",AV.round(3))
def go(df,tag,full=True):
    tr,va,te=pr.splits(df); t0,r=tu.fit_gbm(tr,va); t1,_=tu.fit_gbm(pd.concat([tr,va]),None,r); print("==",tag,"rounds",r)
    dv,dt=to.scored(va,t0),to.scored(te,t1); res={}
    for c in (["code","touch","window","windowPH","zero"] if full else ["code","windowPH"]):
        for nm,d in (("H2-25",dv),("2026",dt)):
            g={(p,x):sim(d,p,x,C[c]) for p,x in product(to.P_GRID,to.X_GRID)}
            print(tag,c,nm,"chosen .6/.3",S(g[(.6,.3)]),"| grid",round(min(t.ret.mean() for t in g.values()),3),round(max(t.ret.mean() for t in g.values()),3), "best",max(g,key=lambda k:g[k].ret.mean()))
            if c=="code": print("   exits",g[(.6,.3)].how.value_counts().to_dict(),g[(.6,.3)].y.value_counts().to_dict())
    for nm,d in (("H2-25",dv),("2026",dt)):
        print(tag,"windowPH+avail",nm,S(sim(d,.6,.3,C["windowPH"],AV)),"hold@SP measured back",S(sim(d,.6,.3,C["windowPH"],mode="hold")))
    # EV rule
    tn,pm,err=ev.models(tr,va,False); t2,pm2,_=ev.models(tr,va,True)
    for c in ("code","touch","window"):
        f=lambda lp,_s,c=c: np.exp(lp)*C[c][0][BI(np.exp(lp))]
        ev.fill_price=f
        for nm,d in (("H2-25",ev.score(va,tn,pm,err,sp)),("2026",ev.score(te,t2,pm2,err,sp))):
            for th in ev.THRESHOLDS if c!="touch" else [0.]:
                b=ev.bets(d,th); lt=np.exp(b.log_ltp); print(tag,"EV",c,nm,th,S(b),"ltp med",round(lt.median(),1) if len(b) else "",">=990",int((lt>=990).sum()),"<50",int((lt<50).sum()),"roi<990",round(b[lt<990].ret.mean(),3))
            if nm=="2026" and c=="code":
                b=ev.bets(d,0.); print("top races",b.assign(n=b.market_id.map(MK.market_name)).n.value_counts().head(5).to_dict(),"p_ran",b.p_ran.mean(),(b.y=="ran").mean(),"race-eq",b.groupby("market_id").ret.mean().mean())
go(P,"ALL"); go(P[~P.market_id.isin(SIDE)],"noSIDE",False); go(P[~P.market_id.isin(SIDE|NOWIN)],"noSIDE/NOWIN",False)

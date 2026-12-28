from vsim import *
from antepost import paper as pp
J=json.load(open(D+"antepost_recent/antepost_recent.json")); K=pd.DataFrame(J["pick_list"]); b=gb()
b["race_day"]=pd.to_datetime(b.market_start_utc,utc=True).dt.tz_convert("Europe/London").dt.date.astype(str)
rows=[]
for r in K.itertuples():
    g=b[(b.runner_name==r.runner_name)&(b.market_name==r.market_name)&(b.event_name==r.event_name)&(b.day>r.day)].sort_values("day")
    last=g.iloc[-1]; o=g[g.status=="OPEN"]; near=g[(g.do<=3)&(g.do>0)&(g.status=="OPEN")]
    c="no snapshot"; ret=np.nan
    if len(near):
        n=near.iloc[0]
        if n.act and n.real and n.last_traded>=1.01: ret=float(net(r.back1/n.lay1-1)); c=f"lay {n.lay1} {n.day}"
        else: ret=r.ret_hold; c=f"no lay {n.day} {n.runner_status}"
    rows.append([r.race_day,r.runner_name,r.back1,r.exit_day,r.exit_lay,r.exit,r.ret_cross,r.ret_hold,round(b[(b.runner_name==r.runner_name)&(b.day==r.exit_day)&(b.market_name==r.market_name)].do.max() if isinstance(r.exit_day,str) else np.nan,1),last.day,last.status,last.runner_status,last.last_traded,c,ret])
R=pd.DataFrame(rows,columns="race horse back exday exlay how cross hold exdo last st rst ltp causal rc".split()); pd.set_option("display.width",250); print(R.round(3).to_string())
s=R[R.race<"2026-12-01"]; print("settled 9: pub",s.cross.sum(),s.cross.mean(),"causal",s.rc.sum(),s.rc.mean(),boot(s.rc,s.race+s.horse.str[:0]))
mk=s.merge(K[["runner_name","market_name"]],left_on="horse",right_on="runner_name"); print("causal CI by market",boot(mk.rc,mk.market_name),"all16 w/ -1",R.cross.fillna(-1).sum(),R.cross.fillna(-1).mean(),"14:",R.cross.sum())
# causal at first open <=3.75
# approximate frozen model without run history
m,meta,_=pp.train_frozen(P); print(meta["rounds"],meta["rows"])
sn=pp.snapshot_rows(B,CAT)
for c in ("days_since_run","runs_365","ran_14"): sn[c]=np.nan
sn["p_ran"]=m.predict(sn[pp.SNAP_FEATURES])[:,1]
for sp_,lab in ((None,"no filter"),(.2,"20%")):
    t=pp.replay(sn,sp_); f=t[t.placed_day>=pp.FORWARD_START]; print(lab,len(t),t.status.value_counts().to_dict(),"fwd",len(f),f.status.value_counts().to_dict(),f[f.status=="stuck"].closed_day.tolist())
    cl=t[t.status.isin(["target","crossed"])]; print(" closed ret",net(cl.price/cl.exit_price-1).round(3).tolist())
s1=sn.copy(); s1["p_ran"]=1.; t=pp.replay(s1); print("P=1:",len(t),t.status.value_counts().to_dict(),"mkts filled",t[t.status.isin(["target","crossed","stuck","open"])].market_id.nunique(),"price>1.5 LTP",(t.price>1.5*t.ltp_at).mean(),"max",(t.price/t.ltp_at).max(),"fill where >1.5",t[t.price>1.5*t.ltp_at].filled_day.notna().sum(),"rest fill",t[t.price<=1.5*t.ltp_at].filled_day.notna().mean())
k=b[b.do.between(14,60)&b.act&(b.last_traded>=1.01)&b.back1.notna()&b.real]; print("eligible horse-days",len(k),"horses",k.groupby(["market_id","selection_id"]).ngroups,"mk",k.market_id.nunique())
# P>=.6 horses exit-lay availability
hp=sn[(sn.p_ran>=.6)&sn.active&(sn.has_price==1)&(sn.days_out.between(14,60))][["market_id","selection_id"]].drop_duplicates()
x=sn.merge(hp,on=["market_id","selection_id"]); x=x[x.active&(x.has_price==1)&x.days_out.between(2.2,3.8)]; print("avail likely runners late",len(x),(x.lay1.notna()&(x.lay1<1000)).mean())
x=sn[(sn.p_ran>=.6)&sn.active&(sn.has_price==1)&sn.days_out.between(2.2,3.8)]; print(" P>=.6 then",len(x),(x.lay1.notna()&(x.lay1<1000)).mean())
b["susp"]=b.status=="SUSPENDED"; g=b.drop_duplicates(["market_id","day"]).sort_values("day"); g["later_open"]=g[::-1].groupby("market_id").status.transform(lambda s:(s=="OPEN").cummax().shift(1)); u=g[g.susp]; print("suspended mkt-days",len(u),"reopened later",(u.later_open==True).sum(),u[u.later_open==True][["market_name","day","do"]].values.tolist())
print("rtm moves",pd.to_numeric(b.runner_total_matched,errors="coerce").describe()[["min","max"]].to_dict())
# adverse selection: rest one tick inside the lay, best back<=20, all eligible days
e=b.sort_values("day"); e=e[e.act&(e.last_traded>=1.01)]; piv={k:g for k,g in e.groupby(["market_id","selection_id"])}
rec=[]
for kk,g in piv.items():
    g=g.reset_index(drop=True); dts=pd.to_datetime(g.day).values
    for i in range(len(g)):
        r=g.iloc[i]
        if not(r.back1==r.back1 and r.real and r.back1<=20 and r.do>14): continue
        pz=pp.tick_down(r.lay1); pz=pz if pz>r.back1 else r.lay1; h=(dts>dts[i])&(dts<=dts[i]+np.timedelta64(7,"D")); w=g[h]
        if not len(w): continue
        fl=((w.last_traded>pz+1e-6)&(w.market_total_matched>r.market_total_matched)).any(); end=w.iloc[-1]
        rec.append([kk[0],"14-60" if r.do<=60 else ">60",fl,np.log(end.last_traded/r.last_traded),np.log(end.last_traded/pz),np.log((end.lay1 if end.real else np.nan)/pz)])
Z=pd.DataFrame(rec,columns="m w f d mk lay".split()); print(Z.groupby(["w","f"]).agg(n=("d","size"),mk=("m","nunique"),dltp=("d","mean"),ltp_over_fill=("mk",lambda x:np.exp(x.mean())),lay_over_fill=("lay",lambda x:np.exp(np.nanmedian(x)))).round(3)); print(Z.groupby("w").f.mean())

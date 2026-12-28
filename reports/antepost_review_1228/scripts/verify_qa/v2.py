from vlib import *
b=gb()
print("1.0 LTP by status",b[b.last_traded<1.01].runner_status.value_counts().to_dict(),"hidden w/ back or lay",b[(b.runner_status=="HIDDEN")&(b.back1.notna()|b.real)].shape[0])
h=b[b.runner_status=="HIDDEN"].groupby(["market_id","selection_id"]); print("hidden horses",h.ngroups,"never 1.0",(h.last_traded.min().fillna(9)>=1.01).sum(),"ltp null",h.last_traded.apply(lambda s:s.isna().all()).sum())
s=b[b.act&(b.last_traded>=1.01)].copy(); s["band"]=BI(s.last_traded)
two=s[s.back1.notna()&s.real].copy()
two["pos"]=np.log(two.last_traded/two.back1)/np.log(two.lay1/two.back1)
sp=ev.spread_by_band(B); print("spreads",sp); hs=[sp[f"b{i}"]/2 for i in range(6)]
def tab(name,x):
    r=[]
    for i in range(6):
        g=x[x.band==i]; ph=g.groupby(["market_id","selection_id"]).apply(lambda q:pd.Series({"bk":(q.back1/q.last_traded).median(),"ly":(q.lay1/q.last_traded).median()}))
        r.append([i,len(g),len(ph),round((g.back1/g.last_traded).median(),3),round((g.lay1/g.last_traded).median(),3),round(ph.bk.median(),3) if len(ph) else None,round(ph.ly.median(),3) if len(ph) else None,round(1/(1+hs[i]),3),round(1+hs[i],3)])
    print(name); print(pd.DataFrame(r,columns=["band","rows","horses","back/LTP","lay/LTP","perhorse b","perhorse l","code b","code l"]).to_string())
tab("two-sided all",two); tab("two-sided entry 14-60",two[two.do.between(14,60)]); tab("two-sided exit 2.2-14",two[two.do.between(2.2,14)])
bk=s[s.back1.notna()&s.do.between(2.2,60)]; print("incl one-sided back1/LTP",(bk.back1/bk.last_traded).groupby(bk.band).agg(["median","mean","size"]).round(3).to_dict("index"))
print("LTP<=back",(two.last_traded<=two.back1+1e-9).groupby(two.band).mean().round(2).to_dict(),"LTP>=lay",(two.last_traded>=two.lay1-1e-9).groupby(two.band).mean().round(2).to_dict(),"pos",two.pos.groupby(two.band).median().round(2).to_dict())
print("lay avail by band all",s.real.groupby(s.band).mean().round(3).to_dict()); 
e=s[s.do.between(2.2,14)]; print("lay avail 2.2-14",e.real.groupby(e.band).mean().round(3).to_dict(),"LTP<=20",round(e[e.last_traded<=20].real.mean(),3))
l=s[s.do.between(2.2,3.8)]; print("avail 2.2-3.8",l.real.groupby(l.band).agg(["mean","size"]).round(2).to_dict("index"), "LTP<=20",l[l.last_traded<=20].real.mean(), "lay size med",l[l.real].lay1_size.median(),"n mk",l.market_id.nunique())
q=s[(s.last_traded>=990)&s.do.between(2.2,75)]; print("LTP>=990 active: n",len(q),"back1 q10/50/90",q.back1.quantile([.1,.5,.9]).tolist(),"no back",q.back1.isna().mean())
print("days",b.day.nunique(),"gap",[d for d in pd.date_range("2026-10-07","2026-12-27").strftime("%Y-%m-%d") if d not in set(b.day)])
print("susp share",(b.status=="SUSPENDED").mean())
g=b.drop_duplicates(["market_id","day"]).sort_values("day"); mm=g.groupby("market_id").market_total_matched.agg(["first","last"]); print("matched growth GBP",round((mm["last"]-mm["first"]).sum()),"mkts",len(mm), "annualised",round((mm["last"]-mm["first"]).sum()/81*365))
g["d"]=g.groupby("market_id").market_total_matched.diff(); w=g[g.do.between(14,60)]; print("growth 14-60",round(w.d.sum()))
op=b[(b.status=="OPEN")&(b.do<=3)&(b.do>0)].groupby("market_id").day.nunique(); print("open snaps within 3d",op.value_counts().to_dict())

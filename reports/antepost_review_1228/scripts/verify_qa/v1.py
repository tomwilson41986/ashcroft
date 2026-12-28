from vlib import *
print("used",len(used),"SIDE",[(m,MK.loc[m,"market_name"],MK.loc[m,"def_numberOfWinners"]) for m in SIDE]); print("NOWIN",[(m,MK.loc[m,"market_name"],MK.loc[m,"market_time"]) for m in NOWIN])
print("side rows",P.market_id.isin(SIDE).sum(),"priced",(P.market_id.isin(SIDE)&(P.has_price==1)).sum(),"nowin rows",P.market_id.isin(NOWIN).sum())
for m in NOWIN: 
    g=RN[RN.market_id==m]; print(m,pd.crosstab(g.final_status,g.label).to_dict(),g.race_day_used.unique(),g[g.label=="ran"][["runner_name","event_name","bsp"]].values.tolist())
print("festival mean",P.festival.mean())
nm=P.drop_duplicates("market_id").assign(n=lambda d:d.market_id.map(MK.market_name),e=lambda d:d.market_id.map(MK.event_name))
for k in ["Gold Cup","King George","July Cup","Champion Chase","Ebor","County","Galway Plate","Coral Cup","Juddmonte","Ayr Gold Cup","Golden Mile","Britannia","Galway Hurdle"]:
    print(k,nm[nm.n.str.contains(k)][["n","handicap","jumps"]].drop_duplicates().values.tolist()[:4])
# removed share
r=RN[RN.market_id.isin(used)].copy(); r["yr"]=r.race_date.str[:4]
print("REMOVED share of runners",r.groupby("yr").final_status.apply(lambda s:round((s=="REMOVED").mean(),4)).to_dict())
P["yr"]=P.race_date.str[:4]; P["n"]=P.market_id.map(MK.market_name)
for k in ["Ayr Gold Cup","Stewards","Royal Hunt"]:
    a=r[r.market_id.map(MK.market_name).str.contains(k)]; print(k,pd.crosstab(a.market_id+a.yr,a.final_status).to_dict("index"))
# LTP 1000 rows
q=P[(P.has_price==1)&(np.exp(P.log_ltp)>=990)]; print("LTP>=990 rows",len(q),"==1000",(np.exp(q.log_ltp)>999.9).sum(),"ran share",(q.y=="ran").mean())
# market time changes
a=MK.loc[used]; d=((pd.to_datetime(a.market_time,utc=True)-pd.to_datetime(a.market_time_first,utc=True)).dt.total_seconds()/3600).abs()
print("changed",(a.market_time_changes>0).sum(),">1h",(d>1).sum(),">12h",(d>12).sum(),"median days",(d[d>12]/24).median(),"rows",P.market_id.isin(d[d>12].index).sum())
# dup names
u=P.drop_duplicates(["market_id","selection_id"]); g=u.groupby(["market_id","name_norm"]).size(); print("dup names",(g>1).sum(), list(g[g>1].index[:6]))
print("horses never traded & no marked_out in used", (r.n_trades.eq(0)&r.marked_out_at.isna()).mean())
print("panel unpriced unmarked",((P.has_price==0)&(P.marked_out==0)).mean())
print(MK[MK.country.isin(["GB","IE"])].market_time.max(), a.market_time.max())
for k in ["Nunthorpe","Yorkshire Oaks","Ebor","Sprint Cup","Irish Champion"]:
    z=MK[MK.country.isin(["GB","IE"])&MK.market_name.str.contains(k,na=False)]; print(k,z.market_time.str[:10].tolist())
# closed >72h
c=MK[MK.country.isin(["GB","IE"])].hours_closed_before_off; print("close>72h",(c>72).mean(), c.median())

from vsim import *
for m in ("1.213087736","1.235922914"):
    q=RN[(RN.market_id==m)&(RN.label=="ran")]; print(m,q[["runner_name","race_event_id","event_id","track_bf","event_name","race_day_used","bsp","win_lose","match_method"]].values.tolist())
u=RN[RN.market_id.isin(MK[MK.market_name.str.contains("Ultima",na=False)].index)&(RN.label=="ran")]; print(u.groupby(["race_day_used","race_event_id","track_bf"]).size())
b=gb(); l=b[(b.day=="2026-12-27")&b.event_name.str.contains("Cheltenham 2027",na=False)&b.act&b.back1.between(3,20)&b.real]; print("Chelt27 n",len(l),"med lay size",l.lay1_size.median(),"spread",(l.lay1/l.back1-1).median(), b[b.day=="2026-12-27"].event_name.value_counts().head(3).to_dict())
# handicaps wrong to 2025
P2=P[P.race_date<="2025-12-31"].drop_duplicates("market_id"); et=RN[RN.label=="ran"].groupby("market_id").event_name.agg(lambda s:s.mode().iloc[0]); e=P2.market_id.map(et); hc=e.str.contains("Hcap",case=False,na=False); print("to 2025",len(P2),"wrong hc",(hc!=(P2.handicap==1)).sum())
# moved markets: price etc not rescored; 21 dup
u=P.drop_duplicates(["market_id","selection_id"]); g=u.groupby(["market_id","name_norm"]); d=g.filter(lambda x:len(x)>1); print("dup pairs",d.groupby(["market_id","name_norm"]).ngroups,"blank",(d.name_norm=="").sum(), "both ran",d.groupby(["market_id","name_norm"]).y.apply(lambda s:(s=="ran").all()).sum())
r=RN[RN.market_id.isin(MK[MK.country.isin(["GB","IE"])].index)]; print("dup in all used runners",r[r.market_id.isin(used)].groupby(["market_id","name_norm"]).size().gt(1).sum())
# overall dup markets for one race (same race_event_id used twice)
z=RN[RN.market_id.isin(used)].groupby("market_id").race_event_id.first(); vc=z.value_counts(); dd=z[z.isin(vc[vc>1].index)]; print("races with 2+ markets",(vc>1).sum(),[(k,[MK.loc[m,"market_name"] for m in g.index],P[P.market_id.isin(g.index)].race_date.min()) for k,g in dd.groupby(dd)][:40])

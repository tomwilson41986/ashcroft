from vlib import *
q=P[P.has_price==1]; s=np.exp(-q.log_ltp).groupby([q.market_id,q.mark]).sum().unstack()["d3"]; pl=[m for m in SIDE if "Placed" in MK.loc[m,"market_name"]]; print("1/LTP sum d3 place",s.reindex(pl).round(2).tolist(),"other",s.drop([x for x in pl if x in s.index]).median().round(2))
from v4lib import bfit
tr,va,te=pr.splits(P); print("binary stop rounds",bfit(tr,va)[1])
b=gb(); from antepost import paper as pp
e=b[b.act&(b.last_traded>=1.01)&b.back1.notna()&b.real&b.do.between(14,60)].copy(); e["o"]=[max(pp.tick_down(l),0) if pp.tick_down(l)>k else l for l,k in zip(e.lay1,e.back1)]
n=b[["market_id","selection_id","day","last_traded","market_total_matched","back1","lay1","real"]].copy(); n["day"]=(pd.to_datetime(n.day)-pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"); x=e.merge(n,on=["market_id","selection_id","day"],suffixes=("","_n")); ch=(x.last_traded_n!=x.last_traded); f=ch&(x.last_traded_n>x.o)&(x.market_total_matched_n>x.market_total_matched)
print("next-day pairs",len(x),"changed & <= order",(ch&~(x.last_traded_n>x.o)).mean(),"fill",f.mean()); r=x.real_n&x.back1_n.notna(); m=np.log(np.sqrt(x.back1_n*x.lay1_n)/np.sqrt(x.back1*x.lay1)); print("mid chg fill",m[f&r].mean(),"none",m[~f&r].mean(),"horses",x[f].groupby(["market_id","selection_id"]).ngroups)
# top matched markets
g=b.drop_duplicates(["market_id","day"]).sort_values("day").groupby("market_id").market_total_matched.agg(["first","last"]); d=(g["last"]-g["first"]).sort_values(ascending=False); print("top5 share",d.head(5).sum()/d.sum())

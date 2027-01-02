from vlib import *
D2="review/external/"
q=pd.read_csv(D2+"bookmaker_vs_betfair.csv"); print(len(q),q.terms.value_counts().to_dict())
c=.02
q["v"]=np.where(q.y=="ran",q.O*(1-c)/(q.bsp-c)-1,np.where(q.y=="void",0,-1.)); q["vn"]=np.where(q.y=="ran",q.O*(1-c)/(q.bsp-c)-1,0.)
for nm,g,col in (("N NRNB",q[q.terms=="N"],"vn"),("other all-in",q[q.terms!="N"],"v")):
    print(nm,len(g),"races",g.market_id.nunique(),"O/LTP med",(g.O/g.ltp).median(),"roi",g[col].mean(),boot(g[col],g.market_id),"above LTP",(g.O>g.ltp).mean(),"above L",(g.O>g.L).mean())
r=RN.copy(); r["mn"]=r.market_id.map(MK.market_name); r["mo"]=pd.to_datetime(r.marked_out_at,utc=True,format="mixed").dt.strftime("%Y-%m-%d")
for k,d in (("Welsh","2025-12-27"),("King George","2025-12-26")): print(k,r[r.mn.str.contains(k)&(r.race_date==d)].mo.value_counts().sort_index().to_dict())
# DSR null variance
from research.overfit import null_sr_variance; print("null var 84 races",null_sr_variance(84)); print(json.load(open(D+"antepost_tradeout/antepost_tradeout.json"))["test"]["dsr"], json.load(open(D+"antepost_ev/antepost_ev.json"))["test"].get("dsr"))
J=json.load(open(D+"antepost_ev/antepost_ev.json")); print(J["test"]["bets"],J["test"]["roi"],J["test"]["interval_90"],J["valid"]["0.0"])
# spread table drift
b=B.copy()
for d in ("2026-11-17","2026-11-22","2026-12-27"): print(d,ev.spread_by_band(b[b.day<=d]))
# n_listed / month importance etc skipped; power
sd=.94
for e,rb in ((.05,2.32),(.1,2.32)): print("edge",e,"races for 80% power",((1.645+.8416)*sd/(e*rb)*1)**2 if False else None)

import sys, warnings; warnings.filterwarnings("ignore"); sys.dont_write_bytecode=True
sys.path.insert(0,".")
import numpy as np, pandas as pd, json
from antepost import turnup as tu, price as pr, ev, tradeout as to
tu.LGB_PARAMS["num_threads"]=1; pr.PRICE_PARAMS["num_threads"]=1
D="review/data/"
P=pd.read_parquet(D+"antepost_turnup/turnup_panel.parquet")
MK=pd.read_parquet(D+"antepost_phase0/historic_markets.parquet").set_index("market_id")
RN=pd.read_parquet(D+"antepost_phase0/historic_runners.parquet")
B=pd.read_parquet(D+"antepost_phase0/recorded_books.parquet")
CAT=pd.read_parquet(D+"antepost_phase0/recorded_catalogue.parquet")
used=pd.Index(P.market_id.unique())
_n=MK.loc[used,"market_name"].fillna("")
SIDE=set(used[_n.str.contains(r"w/o|without|to be placed|match bet",case=False,regex=True)])
_w=RN[RN.market_id.isin(used)].groupby("market_id").final_status.apply(lambda s:(s=="WINNER").sum())
NOWIN=set(_w[_w==0].index)
BI=lambda p: np.clip(np.searchsorted(tu.BANDS,np.asarray(p,float),side="left")-1,0,5)
def boot(x,g,**k): return tu.race_bootstrap(np.asarray(x,float),np.asarray(g),**k)
def gb():
    c=CAT.sort_values("recorded_utc").drop_duplicates(["market_id","selection_id"],keep="last")
    b=B.merge(c[["market_id","selection_id","market_name","event_name","country","market_start_utc","runner_name"]],on=["market_id","selection_id"],how="left")
    b=b[b.country.isin(["GB","IE"])].copy()
    b["do"]=(pd.to_datetime(b.market_start_utc,utc=True)-pd.to_datetime(b.polled_utc,utc=True)).dt.total_seconds()/86400
    b["act"]=(b.status=="OPEN")&(b.runner_status=="ACTIVE")
    b["real"]=b.lay1.notna()&(b.lay1<1000)
    return b

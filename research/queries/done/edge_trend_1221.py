"""edge-trend-1221 (read-only, descriptive; edge-table-1209 to 20 Dec, with the weeks and a trend): the live trader's edge on UK and Irish racing, from its own ledgers.

The owner, 9 Dec 2026: "Produce a table summarising our model edge on UK and Ireland racing, CLV, EV etc" and
"number of bets, ROI". Every live day from 30 Sep 2026 with a ledger in S3 (trading/live/<day>/ledger.csv); the
country and the race's name from the day's catalogue (betfair_live/<day>/markets_trader.csv.gz, else markets.csv.gz).

Per segment: days, horses, fills (bets matched), stake; CLV at the settled price (after the non-runners' reductions)
against the Betfair SP, stake-weighted, with its 90% day-bootstrap interval (seed 7, 10,000 draws); EV = the CLV in
GBP (stake x CLV, the profit the lay at the SP locks before commission); the settled P&L after commission (each
market's commission from the ledger's commission rows) and the ROI on stake. Segments: all, country (GB, IE), code
(all-weather by venue; jumps by the race's name: Hrd, Chs, Hurdle, Chase, NHF, Bumper; else turf flat), first backs
and top-ups, and the periods (to 21 Nov, gate_stn from 22 Nov, the last 30 race days).
"""
import gzip
import io
import os

import boto3
import numpy as np
import pandas as pd

bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
K = ["market_id", "selection_id"]
AW = ("chelmsford", "kempton", "wolverhampton", "southwell", "dundalk")
AW_NAMES = ("lingfield", "newcastle")         # all-weather unless the race is over jumps (turf at these in winter is rare)
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-09-30", "2026-12-20")]
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)


def get(key):
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception:
        return None


def cat(day):
    for n in ("markets_trader", "markets"):
        raw = get(f"betfair_live/{day}/{n}.csv.gz")
        if raw is not None:
            c = pd.read_csv(io.BytesIO(gzip.decompress(raw)), low_memory=False, dtype={"market_id": str})
            return c.drop_duplicates("market_id")[["market_id", "country", "market_name"]]
    return pd.DataFrame(columns=["market_id", "country", "market_name"])


fills, comm, missing = [], [], []
for day in DAYS:
    raw = get(f"trading/live/{day}/ledger.csv")
    if raw is None:
        missing.append(day)
        continue
    d = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype={"market_id": str})
    if "mode" in d.columns and not d["mode"].eq("live").all():
        d = d[d["mode"].eq("live")]
    for c in ["matched", "avg_price", "bsp", "selection_id", "pnl"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    b = d[(d.event == "back") & (d.matched > 0)].sort_values("ts").copy()
    if b.empty:
        continue
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["mp"] = hm.sxp / hm.m
    st = d[d.event == "settle"].drop_duplicates(K, keep="last")[K + ["result", "bsp", "avg_price", "pnl"]] \
        .rename(columns={"avg_price": "sp_", "pnl": "horse_pnl"})
    b = b.drop(columns=["result", "bsp", "pnl"], errors="ignore").merge(hm[K + ["mp"]], on=K).merge(st, on=K, how="left")
    b["ok"] = b.result.isin(["WINNER", "LOSER"]) & (b.bsp > 1)
    b["clv"] = np.where(b.ok, b.avg_price * b.sp_ / b.mp / b.bsp - 1, np.nan)
    b["kind"] = np.where(~b.duplicated(K), "first back", "top-up")
    b["day"] = day
    fills.append(b.merge(cat(day), on="market_id", how="left"))
    cm = d[d.event == "commission"].groupby("market_id")["pnl"].sum().reset_index()
    cm["day"] = day
    comm.append(cm)
f = pd.concat(fills, ignore_index=True)
cm = pd.concat(comm, ignore_index=True) if comm else pd.DataFrame(columns=["market_id", "pnl", "day"])
v = f["venue"].astype(str).str.lower()
jumps = f["market_name"].astype(str).str.contains(r"Hrd|Chs|Hurdle|Chase|NHF|Bumper|INHF", case=False)
f["code"] = np.where(jumps, "jumps", np.where(v.str.startswith(AW) | v.str.startswith(AW_NAMES), "all-weather",
                                                "turf flat"))
f["country"] = f["country"].fillna("unknown")
race_days = sorted(f.day.unique())
f["period"] = np.where(f.day < "2026-11-22", "to 21 Nov", "gate_stn from 22 Nov")
last30 = set(race_days[-30:])
print(f"live days with a ledger: {len(race_days)} ({race_days[0]}..{race_days[-1]}); no ledger: {len(missing)} days")
print(f"fills {len(f):,}; settled with a BSP {int(f.ok.sum()):,}; without a catalogue country {int((f.country == 'unknown').sum())}")
mk = f.drop_duplicates("market_id").set_index("market_id")[["country", "code", "period"]]


def row(g, name):
    s = g[g.ok]
    by = s.assign(locked=s.matched * s.clv).groupby("day")[["locked", "matched"]].sum()
    L, M = by.locked.to_numpy(), by.matched.to_numpy()
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(by), size=(10_000, len(by))) if len(by) else None
    lo, hi = (np.quantile(L[idx].sum(1) / M[idx].sum(1), [0.05, 0.95]) if idx is not None else (np.nan, np.nan))
    horses = g.drop_duplicates(["day"] + K)
    mids = set(g.market_id)
    c = cm[cm.market_id.isin(mids)].pnl.sum()
    pnl = horses.horse_pnl.sum() + c
    stake = g.matched.sum()
    return {"segment": name, "days": g.day.nunique(), "horses": len(horses), "bets": len(g), "stake": stake,
            "CLV": L.sum() / M.sum() if M.sum() else np.nan, "CLV lo": lo, "CLV hi": hi, "EV GBP": L.sum(),
            "P&L GBP": pnl, "ROI": pnl / stake if stake else np.nan}


rows = [row(f, "all")]
for col in ("country", "code", "period"):
    for k, g in f.groupby(col):
        rows.append(row(g, f"{col}: {k}"))
rows.append(row(f[f.day.isin(last30)], f"last 30 race days ({min(last30)}..)"))
for (c, k), g in f.groupby(["country", "code"]):
    rows.append(row(g, f"{c} {k}"))
t = pd.DataFrame(rows)
print("\n== the edge (CLV at the settled price vs the Betfair SP; EV = stake x CLV before commission; P&L after commission)")
print(t.round({"stake": 0, "CLV": 4, "CLV lo": 4, "CLV hi": 4, "EV GBP": 0, "P&L GBP": 0, "ROI": 4}).to_string(index=False))
k = f[f.ok].assign(locked=lambda x: x.matched * x.clv).groupby("kind")[["matched", "locked"]].sum()
k["CLV"] = k.locked / k.matched
k["bets"] = f.groupby("kind").size()
print("\n== first backs and top-ups (P&L is settled by horse, so not split)\n" + k.round(4).to_string())
f["week"] = pd.to_datetime(f.day).dt.strftime("%G-W%V")
print("\n== by week, all fills\n" + pd.DataFrame([row(g, w) for w, g in f.groupby("week")]).round(
    {"stake": 0, "CLV": 4, "CLV lo": 4, "CLV hi": 4, "EV GBP": 0, "P&L GBP": 0, "ROI": 4}).to_string(index=False))
fb = f[f.kind.eq("first back")]
print("\n== by week, first backs only (P&L column is the horse's whole result)\n" + pd.DataFrame(
    [row(g, w) for w, g in fb.groupby("week")]).round({"stake": 0, "CLV": 4, "CLV lo": 4, "CLV hi": 4, "EV GBP": 0,
                                                    "P&L GBP": 0, "ROI": 4}).to_string(index=False))
for nm, q in (("all fills", f[f.ok]), ("first backs", fb[fb.ok])):
    by = q.assign(L=q.matched * q.clv).groupby("day")[["L", "matched"]].sum()
    x = np.arange(len(by)) / 7.0
    for lab, y, wt in (("CLV (points a week)", (by.L / by.matched).to_numpy(), by.matched.to_numpy()),
                       ("EV GBP a day (change a week)", by.L.to_numpy(), np.ones(len(by)))):
        sl = lambda i: np.polyfit(x[i], y[i], 1, w=np.sqrt(wt[i]))[0]
        rng = np.random.default_rng(7)
        bs = [sl(rng.integers(0, len(by), len(by))) for _ in range(5000)]
        print(f"trend, {nm}, {lab}: {sl(np.arange(len(by))):+.4f} (90% {np.quantile(bs, .05):+.4f} to "
              f"{np.quantile(bs, .95):+.4f}), {len(by)} days")
print("done")

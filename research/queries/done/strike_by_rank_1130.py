"""Strike rate by rank of pick in a race, the live days (the owner, 30 Nov: "what is our strike rate per rank of pick
in a race"; read-only, descriptive, no rule tested).

Picks: every horse the live trader backed (ledger back rows with money matched, s3 trading/live/<day>/ledger.csv),
10 Oct - 29 Nov 2026, our own non-runners left out. The winner and the BSP: betfair_live_marks (mark 'final').
The model's price: the 06:00 forecast file (s3 predictions/<day>.csv) joined to the live catalogue by course, off and
horse, as research/queries/done/benter_blend_1020.py does. Two ranks:

A. the model's rank of the horse in the whole field (1 = the model's shortest price among the runners that ran);
B. the pick's order among our own picks in that race (1 = our pick the model makes shortest).

Each rank: picks, winners, strike rate (with its binomial se), the BSP's implied strike (1/BSP normalised in the race),
winners against that expectation (A/E), stake matched and the settled P&L before commission (the ledger's settle rows;
it includes the lay at the SP where the trader traded out).
"""
import io
import os
import sqlite3
import sys
from datetime import date, timedelta

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from betfair_prices import normalise_horse, normalise_track, race_time_to_24h, utc_iso_to_uk_hhmm  # noqa: E402

pd.set_option("display.width", 250)
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
D0, D1 = date(2026, 10, 10), date(2026, 11, 29)
DAYS = [(D0 + timedelta(n)).isoformat() for n in range((D1 - D0).days + 1)]
conn = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)


def get(key):
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception:  # noqa: BLE001
        return None


# ---- picks and their settled P&L
rows = []
for d in DAYS:
    raw = get(f"trading/live/{d}/ledger.csv")
    if raw is None:
        continue
    led = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype={"market_id": str})
    for c in ("matched", "selection_id", "pnl"):
        led[c] = pd.to_numeric(led[c], errors="coerce")
    b = led[(led.event == "back") & (led.matched > 0)]
    st = led[led.event == "settle"].drop_duplicates(["market_id", "selection_id"], keep="last")
    g = b.groupby(["market_id", "selection_id"]).matched.sum().rename("staked").reset_index()
    g = g.merge(st[["market_id", "selection_id", "pnl"]], on=["market_id", "selection_id"], how="left")
    g["day"] = d
    rows.append(g)
picks = pd.concat(rows, ignore_index=True)
picks["selection_id"] = picks.selection_id.astype("int64")
print(f"ledgers read: {len(rows)} days; picks (horse-race pairs backed): {len(picks):,}, staked GBP{picks.staked.sum():,.2f}")

# ---- the field, the model's price, the winner and the BSP
p_out = []
for d in DAYS:
    raw = get(f"predictions/{d}.csv")
    if raw is None:
        continue
    text = {c: str for c in ("date", "race_date", "venue", "track", "race_time", "runner_name", "horse_name")}
    x = pd.read_csv(io.BytesIO(raw), dtype=text, low_memory=False)
    for a, bb in (("track", "venue"), ("horse_name", "runner_name")):
        if a not in x.columns and bb in x.columns:
            x[a] = x[bb]
    x["race_date"] = d
    p_out.append(x)
p = pd.concat(p_out, ignore_index=True)
p["predicted_bfsp"] = pd.to_numeric(p.predicted_bfsp, errors="coerce")
p["_k"] = (p.race_date + "|" + p.track.map(normalise_track) + "|" + p.race_time.map(race_time_to_24h).astype(str)
           + "|" + p.horse_name.map(normalise_horse))
p = p.drop_duplicates("_k", keep="last")[["_k", "predicted_bfsp"]]

mk = pd.read_sql_query(f"""SELECT race_date, market_id, selection_id, venue, market_start_utc, runner_name
                           FROM betfair_live_markets WHERE race_date >= '{DAYS[0]}' AND race_date <= '{DAYS[-1]}'
                           AND UPPER(COALESCE(market_type, 'WIN')) = 'WIN'""", conn)
mk["_k"] = (mk.race_date + "|" + mk.venue.map(normalise_track) + "|"
            + mk.market_start_utc.map(utc_iso_to_uk_hhmm).astype(str) + "|" + mk.runner_name.map(normalise_horse))
mk = mk.drop_duplicates(["market_id", "selection_id"]).merge(p, on="_k", how="left")
mk["selection_id"] = pd.to_numeric(mk.selection_id, errors="coerce").astype("int64")
fin = pd.read_sql_query(f"""SELECT market_id, selection_id, runner_status AS fs, bsp FROM betfair_live_marks
                            WHERE mark = 'final' AND race_date >= '{DAYS[0]}' AND race_date <= '{DAYS[-1]}'""", conn)
fin["selection_id"] = pd.to_numeric(fin.selection_id, errors="coerce").astype("int64")
fin["bsp"] = pd.to_numeric(fin.bsp, errors="coerce")
mk = mk.merge(fin.drop_duplicates(["market_id", "selection_id"]), on=["market_id", "selection_id"], how="left")
print(f"live catalogue: {mk.market_id.nunique():,} markets, {len(mk):,} runners; with the model's price "
      f"{mk.predicted_bfsp.notna().mean():.1%}; final status held {mk.fs.notna().mean():.1%}")

ran = mk[mk.fs.isin(["WINNER", "LOSER"])].copy()
one = ran.groupby("market_id").fs.transform(lambda s: (s == "WINNER").sum()) == 1
whole = ran.groupby("market_id").predicted_bfsp.transform(lambda s: s.notna().all())
n0 = ran.market_id.nunique()
ran = ran[one & whole & (ran.bsp > 1)]
ran = ran[ran.groupby("market_id").bsp.transform(lambda s: (s > 1).all())]
print(f"markets that ran with one winner: {n0:,}; kept (every runner priced by the model and with a BSP): "
      f"{ran.market_id.nunique():,} ({len(ran):,} runners)")
ran["won"] = ran.fs.eq("WINNER").astype(int)
ran["q_bsp"] = (1 / ran.bsp) / ran.groupby("market_id").bsp.transform(lambda s: (1 / s).sum())
ran["model_rank"] = ran.groupby("market_id").predicted_bfsp.rank(method="first").astype(int)
ran["field"] = ran.groupby("market_id").selection_id.transform("size")

d = picks.merge(ran, on=["market_id", "selection_id"], how="inner")
print(f"picks that ran in a kept market: {len(d):,} of {len(picks):,} (dropped {len(picks) - len(d):,}: our non-runners, "
      f"races not settled with one winner, or a runner the 06:00 file did not price); staked GBP{d.staked.sum():,.2f}")
d["pick_order"] = d.groupby("market_id").predicted_bfsp.rank(method="first").astype(int)
d["picks_in_race"] = d.groupby("market_id").selection_id.transform("size")


def table(df, col, cap):
    x = df.copy()
    x[col] = np.where(x[col] >= cap, cap, x[col])
    t = x.groupby(col).agg(picks=("won", "size"), winners=("won", "sum"), exp=("q_bsp", "sum"),
                           mean_bsp=("bsp", "median"), staked=("staked", "sum"), pnl=("pnl", "sum"))
    t["strike"] = t.winners / t.picks
    t["se"] = np.sqrt(t.strike * (1 - t.strike) / t.picks)
    t["bsp_strike"] = t.exp / t.picks
    t["a_e"] = t.winners / t.exp
    t = t.rename(columns={"mean_bsp": "median_bsp"})
    t.index = [f"{i}+" if i == cap else str(i) for i in t.index]
    tot = pd.DataFrame({"picks": [len(x)], "winners": [x.won.sum()], "exp": [x.q_bsp.sum()],
                        "median_bsp": [x.bsp.median()], "staked": [x.staked.sum()], "pnl": [x.pnl.sum()]}, index=["all"])
    tot["strike"] = tot.winners / tot.picks
    tot["se"] = np.sqrt(tot.strike * (1 - tot.strike) / tot.picks)
    tot["bsp_strike"] = tot.exp / tot.picks
    tot["a_e"] = tot.winners / tot.exp
    t = pd.concat([t, tot])
    cols = ["picks", "winners", "strike", "se", "bsp_strike", "a_e", "median_bsp", "staked", "pnl"]
    return t[cols].round({"strike": 3, "se": 3, "bsp_strike": 3, "a_e": 2, "median_bsp": 2, "staked": 0, "pnl": 0})


print("\n== A. our picks by the model's rank in the whole field (1 = the model's shortest)")
print(table(d, "model_rank", 7).to_string())
print("\n== B. our picks by their order among our picks in the race (1 = our pick the model makes shortest)")
print(table(d, "pick_order", 5).to_string())
print("\n== C. context: every runner in the kept markets by the model's rank (picked or not)")
ctx = ran.assign(staked=0.0, pnl=0.0)
print(table(ctx, "model_rank", 7)[["picks", "winners", "strike", "se", "bsp_strike", "a_e", "median_bsp"]].to_string())
print(f"\nrange: {d.day.min()} to {d.day.max()}, {d.day.nunique()} days, {d.market_id.nunique():,} races with a pick")

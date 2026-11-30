"""price-level-live-1130 (ledger, registered before this run): the const price level (served price x exp(0.0759),
fitted on every development fold of gate_stn's OOS file, research-query 46388915859) against the BSP on the live
record, never fitted there. Join as done/model_error_stn_1129.py. Primary window 22-29 Nov 2026 (gate_stn served);
1 Oct-21 Nov beside (the earlier blends), not the reading. Read-only."""
import io
import os
import sqlite3
import sys
from datetime import date, timedelta

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from betfair_prices import normalise_horse, normalise_track, race_time_to_24h, utc_iso_to_uk_hhmm  # noqa: E402

pd.set_option("display.width", 220)
A = 0.0759
FACTOR = float(np.exp(A))
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
D0, D1 = date(2026, 10, 1), date(2026, 11, 29)
conn = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)


def load(prefix):
    text = {c: str for c in ("date", "race_date", "venue", "track", "race_time", "runner_name", "horse_name")}
    out, d = [], D0
    while d <= D1:
        try:
            raw = s3.get_object(Bucket=bucket, Key=f"{prefix}/{d.isoformat()}.csv")["Body"].read()
        except Exception:  # noqa: BLE001
            raw = None
        if raw is not None:
            x = pd.read_csv(io.BytesIO(raw), dtype=text, low_memory=False)
            x["file_day"] = d.isoformat()
            out.append(x)
        d += timedelta(days=1)
    p = pd.concat(out, ignore_index=True)
    for a, b in (("race_date", "date"), ("track", "venue"), ("horse_name", "runner_name")):
        if a not in p.columns and b in p.columns:
            p[a] = p[b]
    p["race_date"] = p["race_date"].fillna(p["file_day"]).astype(str).str.slice(0, 10)
    p["p"] = pd.to_numeric(p["predicted_bfsp"], errors="coerce")
    p["_k"] = (p.race_date + "|" + p.track.map(normalise_track) + "|" + p.race_time.map(race_time_to_24h).astype(str)
               + "|" + p.horse_name.map(normalise_horse))
    print(f"{prefix}: {p.file_day.nunique()} day files, {len(p):,} rows")
    return p.drop_duplicates("_k", keep="last")[["_k", "p"]]


mk = pd.read_sql_query(f"""SELECT race_date, market_id, selection_id, venue, market_start_utc, runner_name
                           FROM betfair_live_markets WHERE race_date >= '{D0}' AND race_date <= '{D1}'
                           AND UPPER(COALESCE(market_type, 'WIN')) = 'WIN'""", conn)
mk["selection_id"] = pd.to_numeric(mk.selection_id, errors="coerce")
mk = mk.drop_duplicates(["market_id", "selection_id"])
print(f"live WIN runners: {len(mk):,}")
mk["_k"] = (mk.race_date + "|" + mk.venue.map(normalise_track) + "|" + mk.market_start_utc.map(utc_iso_to_uk_hhmm).astype(str)
            + "|" + mk.runner_name.map(normalise_horse))
mk = mk.merge(load("predictions").rename(columns={"p": "served"}), on="_k", how="left")
fin = pd.read_sql_query(f"""SELECT market_id, selection_id, bsp FROM betfair_live_marks WHERE race_date >= '{D0}'
                            AND race_date <= '{D1}' AND mark = 'final'""", conn)
fin["selection_id"] = pd.to_numeric(fin.selection_id, errors="coerce")
mk = mk.merge(fin.drop_duplicates(["market_id", "selection_id"]), on=["market_id", "selection_id"], how="left")
ok = mk[(mk.bsp > 1) & (mk.served > 1)].copy()
print(f"dropped: no served price {int((~(mk.served > 1)).sum()):,}; no BSP {int((~(mk.bsp > 1)).sum()):,}; kept {len(ok):,}")
ok["lev"] = np.maximum(ok.served * FACTOR, 1.01)
ok["e_s"] = np.abs(np.log(ok.served / ok.bsp))
ok["e_l"] = np.abs(np.log(ok.lev / ok.bsp))
ok["d"] = ok.e_l - ok.e_s
ok["lr_s"] = np.log(ok.served / ok.bsp)
ok["lr_l"] = np.log(ok.lev / ok.bsp)


def boot(x, key, seed=7, n=10000):
    g = x.groupby(key).agg(s=("d", "sum"), n=("d", "size"))
    num, den = g.s.to_numpy(), g.n.to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return np.quantile(r, [0.05, 0.95])


def read(x, name):
    est = x.d.mean()
    dlo, dhi = boot(x, "race_date")
    rlo, rhi = boot(x, "market_id")
    print(f"\n== {name}: {len(x):,} runners, {x.market_id.nunique():,} races, {x.race_date.nunique()} days")
    print(f"   error served {x.e_s.mean():.4f}, levelled {x.e_l.mean():.4f}; difference {est:+.4f}"
          f" (day 90% {dlo:+.4f} to {dhi:+.4f}; race 90% {rlo:+.4f} to {rhi:+.4f})")
    print(f"   level log(price/BSP): served mean {x.lr_s.mean():+.4f} median {x.lr_s.median():+.4f};"
          f" levelled mean {x.lr_l.mean():+.4f} median {x.lr_l.median():+.4f}")
    band = pd.cut(x.served, [1, 4, 8, 16, 40, 1e9], labels=["<4", "4-8", "8-16", "16-40", "40+"])
    print(x.groupby(band, observed=True).agg(n=("d", "size"), served=("e_s", "mean"), levelled=("e_l", "mean"),
                                             diff=("d", "mean"), med_lr_served=("lr_s", "median")).round(4).to_string())
    days = x.groupby("race_date").agg(n=("d", "size"), served=("e_s", "mean"), levelled=("e_l", "mean"),
                                      diff=("d", "mean"))
    print(days.round(4).to_string())
    return est, dhi, rhi


est, dhi, rhi = read(ok[(ok.race_date >= "2026-11-22") & (ok.race_date <= "2026-11-29")], "PRIMARY 22-29 Nov (gate_stn)")
read(ok[ok.race_date <= "2026-11-21"], "BESIDE 1 Oct-21 Nov (earlier blends, not the reading)")
# race-normalised probabilities are identical under one factor: show it
x = ok.copy()
for c in ("served", "lev"):
    q = 1 / x[c]
    x["q_" + c] = q / q.groupby(x.market_id).transform("sum")
print(f"\nmax |normalised prob served - levelled|: {np.abs(x.q_served - x.q_lev).max():.2e} (Brier skill and concordance unchanged)")
ok_pass = est <= -0.0007 and dhi < 0 and rhi < 0
print(f"\nREADING price-level-live-1130: difference {est:+.4f} (<= -0.0007: {est <= -0.0007}); day 90% upper {dhi:+.4f}"
      f" (< 0: {dhi < 0}); race 90% upper {rhi:+.4f} (< 0: {rhi < 0}) -> {'PASS' if ok_pass else 'FAIL'}")

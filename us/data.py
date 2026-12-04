"""The US BSP targets: every US thoroughbred runner's Betfair SP, result and matched money, from our price-file archive.

Stage 1 of us/README.md. Read from s3://$CAPTURE_BUCKET/betfair_prices_raw/dwbfprices<market><DDMMYYYY>.csv (archived
from the UK server by betfair_prices.py --archive), never loaded into horse_racing.db. One row a runner a market:

    market_id, selection_id, horse, horse_norm, cloth, track, meeting_date, race_no, distance_m, race_type,
    race_family, off_uk, bsp, won, pp_vol, ip_vol, source_file

Beside it, the liquidity report: how much money a US runner trades before the off, by year, track and price band,
the first gate (reports/all_markets_priorities.md dropped US win in Oct 2026 as too thin for a GBP250-to-win rule).

    python -m us.data --markets                       # which archived markets look American, with file counts
    python -m us.data --build                         # S3 in, S3 out (sources/us/)
    python -m us.data --build --root /tmp/us --limit 30   # a local store, the 30 newest files (a dry run)

Read-only on Betfair (no key, no login). The parsing helpers that are not American are imported from au.data, which
is not changed.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from au.data import KEEP, cloth_and_name, event_time, meeting_date, parse_hint

#: the early and in-running columns, kept where a file has them (the BSP model's early price: MORNINGWAP)
EXTRA = ["MORNINGWAP", "MORNINGTRADEDVOL", "PPWAP", "PPMAX", "PPMIN", "IPMAX", "IPMIN"]
from us import config

log = logging.getLogger(__name__)

#: 'R3 1m Claim', 'R5 6f Mdn', 'R2 1m70y Allw', 'R7 1m1f Stk' (the distance part is optional)
NAME_RE = re.compile(r"^\s*R(?P<race>\d+)\s*(?P<dist>(?:\d+(?:\.\d+)?\s*(?:m|f|y)\s*)+)?(?P<type>.*)$", re.I)
DIST_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(m|f|y)", re.I)


def distance_m(text) -> float:
    """US distances in Betfair names -> metres: '6f' 1207, '1m' 1609, '1m70y' 1673, '1m1f' 1810, '5.5f' 1106.
    An 'm' of 400 or more is read as metres (Betfair's form elsewhere); otherwise as miles."""
    total = 0.0
    found = False
    for num, unit in DIST_PART_RE.findall(str(text or "")):
        v = float(num)
        found = True
        u = unit.lower()
        if u == "f":
            total += v * config.FURLONG_M
        elif u == "y":
            total += v * config.YARD_M
        else:
            total += v if v >= 400 else v * config.MILE_M
    return round(total, 1) if found else np.nan


def parse_event_name(name) -> dict:
    """'R3 1m70y Clm' -> {'race_no': 3, 'distance_m': 1673.3, 'race_type': 'Clm', 'harness': False}."""
    s = str(name or "")
    out = {"race_no": np.nan, "distance_m": np.nan, "race_type": None, "harness": bool(config.HARNESS_RE.search(s))}
    m = NAME_RE.match(s)
    if m:
        out.update(race_no=int(m.group("race")), distance_m=distance_m(m.group("dist")),
                   race_type=(m.group("type") or "").strip() or None)
    return out


# ------------------------------------------------------------------------------------------------------------ build

DUPLICATE_REASON = "duplicate (market, selection): the row with a BSP and a result kept"


def duplicate_rows(d: pd.DataFrame) -> tuple[pd.Series, dict]:
    """The rows to drop where a (market, selection) is written more than once, and the count of what was found.

    A market can sit in two day files, and one copy can be written before the BSP or the result is in. The row kept
    is the fullest: one with a BSP and a result, else one with a BSP, else one with a result, else the first; among
    equals, the first in file order (what the build kept blindly before 4 Dec 2026; US review item 20)."""
    key = ["market_id", "selection_id"]
    many = d.duplicated(key, keep=False)
    if not many.any():
        return pd.Series(False, index=d.index), {"rows_dropped": 0, "pairs": 0, "kept_is_not_the_first": 0,
                                                 "pairs_with_two_bsps": 0, "pairs_with_two_results": 0}
    g = d.loc[many, key + ["bsp", "won"]].copy()
    g["_bsp"], g["_res"] = g["bsp"] > 1, g["won"].isin([0, 1])
    g["_q"] = g["_bsp"].astype(int) * 2 + g["_res"].astype(int)
    g["_i"] = np.arange(len(g))
    best = g.sort_values(["_q", "_i"], ascending=[False, True], kind="mergesort").drop_duplicates(key, keep="first")
    first = g.drop_duplicates(key, keep="first")
    drop_mask = pd.Series(False, index=d.index)
    drop_mask.loc[g.index.difference(best.index)] = True
    by = g.groupby(key)
    rep = {"rows_dropped": int(drop_mask.sum()), "pairs": int(len(best)),
           "kept_is_not_the_first": int(len(best.index.difference(first.index))),
           # copies that disagree: more than one BSP, or more than one result, written for the same runner
           "pairs_with_two_bsps": int((by["bsp"].apply(lambda x: x[x > 1].nunique()) > 1).sum()),
           "pairs_with_two_results": int((by["won"].apply(lambda x: x[x.isin([0, 1])].nunique()) > 1).sum())}
    return drop_mask, rep

def build_targets(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The raw price-file rows (KEEP columns as strings, plus FILE) -> the targets table and its data report."""
    import betfair_prices as bp                              # import only: the UK/IE module is not changed

    rep: dict = {"rows_in": int(len(raw))}
    d = raw.copy()
    hints = d["MENU_HINT"].map(parse_hint)
    names = d["EVENT_NAME"].map(parse_event_name)
    d["track"] = [h["track"] if h else None for h in hints]
    d["country"] = [h["country"] if h else None for h in hints]
    d["track_abbrev"] = [bool(h and h["abbrev"]) for h in hints]
    rep["countries_seen"] = dict(Counter(c for c in d["country"] if c).most_common(10))
    rep["unreadable_hint_examples"] = d.loc[hints.isna(), "MENU_HINT"].astype(str).value_counts().head(10).to_dict()
    rep["event_name_examples"] = d["EVENT_NAME"].astype(str).value_counts().head(15).to_dict()
    d["harness"] = [n["harness"] for n in names]
    when = d["EVENT_DT"].map(event_time)
    d["meeting_date"] = [meeting_date(h["day"], h["month"], w) if h else None for h, w in zip(hints, when)]
    d["off_uk"] = [w.strftime("%Y-%m-%d %H:%M") if w else None for w in when]
    d["race_no"] = [n["race_no"] for n in names]
    d["distance_m"] = [n["distance_m"] for n in names]
    d["race_type"] = [n["race_type"] for n in names]
    cn = d["SELECTION_NAME"].map(cloth_and_name)
    d["cloth"] = [c for c, _ in cn]
    d["horse"] = [n for _, n in cn]
    d["horse_norm"] = d["horse"].map(bp.normalise_horse)
    d["market_id"] = pd.to_numeric(d["EVENT_ID"], errors="coerce").astype("Int64")
    d["selection_id"] = pd.to_numeric(d["SELECTION_ID"], errors="coerce").astype("Int64")
    d["bsp"] = pd.to_numeric(d["BSP"], errors="coerce")
    d["won"] = pd.to_numeric(d["WIN_LOSE"], errors="coerce")
    d["pp_vol"] = pd.to_numeric(d["PPTRADEDVOL"], errors="coerce")
    d["ip_vol"] = pd.to_numeric(d["IPTRADEDVOL"], errors="coerce")
    for c in EXTRA:
        d[c.lower()] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    d["source_file"] = d["FILE"]

    dropped = {}

    def drop(mask, why):
        dropped[why] = int(mask.sum())
        return d[~mask]

    d = drop(d["market_id"].isna() | d["selection_id"].isna(), "no market or selection id")
    d = drop(d["country"].isna(), "meeting name unreadable")
    d = drop(~d["country"].isin(config.COUNTRIES), "not American (country in the meeting name)")
    d = drop(d["harness"], "harness")
    d = drop(d["meeting_date"].isna(), "no meeting date")
    dup, rep["duplicates"] = duplicate_rows(d)
    log.info("duplicate (market, selection) rows: %s", rep["duplicates"])
    d = drop(dup, DUPLICATE_REASON)
    rep["dropped"] = dropped
    cols = ["market_id", "selection_id", "horse", "horse_norm", "cloth", "track", "track_abbrev", "meeting_date",
            "race_no", "distance_m", "race_type", "off_uk", "bsp", "won", "pp_vol", "ip_vol", "source_file"] + [c.lower() for c in EXTRA]
    t = d[cols].copy()
    t["race_family"] = t["race_type"].map(config.race_family)
    t["meeting_date"] = pd.to_datetime(t["meeting_date"]).dt.date.astype(str)
    t = t.sort_values(["meeting_date", "off_uk", "market_id", "selection_id"]).reset_index(drop=True)
    rep["rows_out"] = int(len(t))
    rep["markets"] = int(t["market_id"].nunique())
    rep["date_range"] = [t["meeting_date"].min(), t["meeting_date"].max()] if len(t) else None
    rep["no_bsp"] = int((~(t["bsp"] > 1)).sum())
    rep["no_result"] = int((~t["won"].isin([0, 1])).sum())
    rep["nulls"] = {c: int(t[c].isna().sum()) for c in ("horse_norm", "track", "race_no", "distance_m", "off_uk")}
    w = t[t["won"] == 1].groupby("market_id").size()
    rep["markets_winners"] = {"one": int((w == 1).sum()), "dead_heat": int((w > 1).sum()),
                              "none": int(t["market_id"].nunique() - len(w))}
    rep["rows_in_minus_out_equals_dropped"] = rep["rows_in"] - rep["rows_out"] == sum(dropped.values())
    return t, rep


def liquidity_report(t: pd.DataFrame) -> dict:
    """How much a US runner trades before the off (pp_vol, GBP): the first gate for any US betting.

    By year, by track (every track of the last 365 days) and by BSP band; the share of runners trading at least
    GBP100, GBP500 and GBP2,000 before the off, and the BSP book's overround (sum of 1/BSP a market)."""
    if t.empty:
        return {"rows": 0}
    t = t[t["bsp"] > 1].copy()

    def summary(g: pd.DataFrame) -> dict:
        v = g["pp_vol"].fillna(0)
        mk = g.groupby("market_id")["pp_vol"].sum()
        return {"runners": int(len(g)), "markets": int(g["market_id"].nunique()),
                "runner_pp_vol_median": round(float(v.median()), 1), "runner_pp_vol_p90": round(float(v.quantile(.9)), 1),
                "market_pp_vol_median": round(float(mk.median()), 1),
                "share_runners_100plus": round(float((v >= 100).mean()), 4),
                "share_runners_500plus": round(float((v >= 500).mean()), 4),
                "share_runners_2000plus": round(float((v >= 2000).mean()), 4)}

    t["year"] = t["meeting_date"].str[:4]
    rep = {"all": summary(t), "by_year": {y: summary(g) for y, g in t.groupby("year")}}
    last = t[pd.to_datetime(t["meeting_date"]) >= pd.to_datetime(t["meeting_date"]).max() - pd.Timedelta(days=365)]
    busiest = last.groupby("track")["market_id"].nunique().sort_values(ascending=False).index   # every track (the owner, 3 Dec: "add the others")
    rep["by_track_last_365_days"] = {k: summary(last[last["track"] == k]) for k in busiest}
    bands = pd.cut(t["bsp"], [1, 3, 5, 10, 20, 50, 1001], labels=["<=2/1", "2-4/1", "4-9/1", "9-19/1", "19-49/1", "49/1+"])
    rep["by_bsp_band"] = {str(b): summary(g) for b, g in t.groupby(bands, observed=True)}
    over = t.groupby("market_id")["bsp"].apply(lambda s: float((1 / s).sum()))
    rep["bsp_book_sum_median"] = round(float(over.median()), 4)
    return rep


# --------------------------------------------------------------------------------------------------------- the reads

def list_markets(s3, bucket: str) -> dict:
    """Every archived price-file market whose name looks American, with its file count and day range."""
    import betfair_prices as bp
    seen: dict = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{bp.S3_PREFIX}/"):
        for o in page.get("Contents", []):
            got = bp.parse_listed_name(o["Key"].rsplit("/", 1)[-1])
            if got:
                m = seen.setdefault(got[0], [0, got[1], got[1]])
                m[0] += 1
                m[1] = min(m[1], got[1])
                m[2] = max(m[2], got[1])
    return {"all_markets": sorted(seen),
            "american": {k: {"files": v[0], "first": v[1].isoformat(), "last": v[2].isoformat()}
                         for k, v in sorted(seen.items()) if k.startswith("us")}}


def s3_client(workers: int = 24):
    import os

    import boto3
    from botocore.config import Config
    return boto3.client("s3", region_name=os.getenv("CAPTURE_REGION") or "eu-west-2",
                        config=Config(max_pool_connections=workers + 4, retries={"max_attempts": 5}))


def read_csv_bytes(raw: bytes) -> pd.DataFrame | None:
    """au.data's reader, keeping the EXTRA columns a file has (au.data is not changed)."""
    import io
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    if not text.strip():
        return pd.DataFrame(columns=KEEP)
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    df.columns = [c.strip().upper() for c in df.columns]
    if not all(c in df.columns for c in KEEP):
        return None
    return df[KEEP + [c for c in EXTRA if c in df.columns]]


def read_archive(s3, bucket: str, market: str = config.PRICE_FILE_MARKET, limit: int | None = None,
                 workers: int = 24) -> tuple[pd.DataFrame, dict]:
    import betfair_prices as bp
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{bp.S3_PREFIX}/"):
        for o in page.get("Contents", []):
            got = bp.parse_listed_name(o["Key"].rsplit("/", 1)[-1])
            if got and got[0] == market:
                keys.append((got[1], o["Key"]))
    keys.sort()
    if limit:
        keys = keys[-limit:]

    def one(item):
        _, key = item
        try:
            df = read_csv_bytes(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        except Exception as exc:                        # a bad file is counted and named, never fatal
            return key, None, str(exc)[:120]
        if df is None:
            return key, None, "columns missing"
        return key, df.assign(FILE=key.rsplit("/", 1)[-1]), None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        got = list(ex.map(one, keys))
    bad = [(k, e) for k, df, e in got if df is None]
    frames = [df for _, df, _ in got if df is not None]
    rep = {"market": market, "files": len(keys), "unreadable": len(bad), "unreadable_examples": bad[:10],
           "empty": sum(1 for _, df, _ in got if df is not None and df.empty),
           "first_file_day": keys[0][0].isoformat() if keys else None,
           "last_file_day": keys[-1][0].isoformat() if keys else None}
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=KEEP + ["FILE"])
    return raw, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--markets", action="store_true", help="list the archived markets that look American")
    ap.add_argument("--build", action="store_true", help="read the archive, build and store the targets")
    ap.add_argument("--market", default=config.PRICE_FILE_MARKET, help="the price-file market to read")
    ap.add_argument("--root", help="a local store folder in place of S3 (sources.common.Store)")
    ap.add_argument("--limit", type=int, help="only the newest N archive files (a dry run)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not (args.markets or args.build):
        ap.error("nothing to do: pass --markets or --build")
    from sources.common import Store
    store = Store(root=args.root)
    s3 = s3_client()
    report = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if args.markets:
        report["markets"] = list_markets(s3, store.bucket)
    if args.build:
        raw, report["archive"] = read_archive(s3, store.bucket, market=args.market, limit=args.limit)
        t, report["build"] = build_targets(raw)
        liq = liquidity_report(t)
        store.put_parquet(config.TARGETS_KEY, t)
        store.put(config.TARGETS_REPORT_KEY, json.dumps(report, indent=1, default=str).encode())
        store.put(config.LIQUIDITY_KEY, json.dumps(liq, indent=1, default=str).encode())
        report["liquidity"] = liq
        report["written"] = [store.where(k) for k in (config.TARGETS_KEY, config.TARGETS_REPORT_KEY, config.LIQUIDITY_KEY)]
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

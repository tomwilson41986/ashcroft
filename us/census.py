"""The data census for the US model: what US history the Betfair Historic BASIC bundle holds (US review, 4 Dec 2026,
item 7; ledger us-scorecard-1204). Counts only, read-only: nothing is written to S3 and the tar is not downloaded.

The owner's bundle (BASIC, Horse Racing, every country, from Jan 2024) is kept in S3 as one object,
sources/betfair_historic/bundles/horse_racing_basic_2024.tar, and was streamed once by au/historic.py into one table
a year of every WIN market of every country, sources/betfair_historic/horse_racing_win_<year>.parquet: each runner's
first traded price, the last traded price 24 h, 60, 15 and 1 minute before the scheduled off, the close, the BSP and
the result. The census reads those tables:

  - US WIN markets by month (the market's scheduled off, UTC): markets, venues, runners, runners with a BSP, with a
    result and with a last traded price at each mark, and how many of the markets are in the US BSP targets;
  - the fields a stream file of the bundle carries, read from the first megabytes of the tar by a range request
    (whichever country's files come first: the plan's fields are the same for every country);
  - the size of the bundle, of the tables and of the HRN database.

Where a thing is not held the census says "no data found"; it never estimates.

    python -m us.census --out out/                       # S3 in, out/us_census.json and .md
"""

from __future__ import annotations

import argparse
import bz2
import io
import json
import logging
import re
import sys
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from us import config

log = logging.getLogger(__name__)

BUNDLE_KEY = "betfair_historic/bundles/horse_racing_basic_2024.tar"          # under the Store's sources/ prefix
IMPORT_KEY = "betfair_historic/imports/horse_racing_basic_2024.json"
TABLE_RE = re.compile(r"betfair_historic/horse_racing_win_(\d{4})\.parquet")
HRN_KEY = "us/hrn/morning_lines.sqlite"
MARKS = ["ltp_first", "ltp_t_1440", "ltp_t_60", "ltp_t_15", "ltp_t_1", "ltp_close"]
SAMPLE_BYTES = 8 * 1024 * 1024
NONE = "no data found"


def by_month(us: pd.DataFrame, target_markets: set[int] | None = None) -> dict:
    """US WIN rows of the historic tables -> one line a month of the scheduled off (UTC)."""
    d = us.copy()
    d["month"] = pd.to_datetime(d["market_time"], errors="coerce", utc=True).dt.strftime("%Y-%m")
    d["mid"] = pd.to_numeric(d["market_id"].astype(str).str.replace(r"^1\.", "", regex=True), errors="coerce")
    d["harness_name"] = d["market_name"].astype(str).map(lambda s: bool(config.HARNESS_RE.search(s)))
    out = {}
    for m, g in d.groupby("month"):
        line = {"markets": int(g["market_id"].nunique()), "venues": int(g["venue"].nunique()), "runners": int(len(g)),
                "runners_with_bsp": int((pd.to_numeric(g["bsp"], errors="coerce") > 1).sum()),
                "runners_with_result": int(g["won"].isin([0, 1]).sum()),
                "markets_named_harness": int(g.loc[g["harness_name"], "market_id"].nunique())}
        for k in MARKS:
            if k in g:
                line[f"runners_with_{k}"] = int((pd.to_numeric(g[k], errors="coerce") > 1).sum())
        if target_markets is not None:
            line["markets_in_bsp_targets"] = int(g.loc[g["mid"].isin(target_markets), "market_id"].nunique())
        out[str(m)] = line
    return out


def total(months: dict) -> dict:
    keys = [k for k in next(iter(months.values())) if k != "venues"] if months else []
    return {k: int(sum(v.get(k, 0) for v in months.values())) for k in keys}


def stream_fields(head: bytes) -> dict:
    """The fields in the stream files at the front of a bundle: every whole .bz2 member of the bytes given, its
    market definition's keys and each runner change's keys. 'ltp' alone in a runner change means last traded price
    only; 'tv', 'trd', 'batb' or 'atb' would be volume or a book."""
    rep = {"bytes_read": len(head), "files": 0, "messages": 0, "unreadable": 0}
    rc, mc, defn, countries, types, first, last = Counter(), Counter(), Counter(), Counter(), Counter(), None, None
    try:
        with tarfile.open(fileobj=io.BytesIO(head), mode="r|*") as t:
            for m in t:
                if not (m.isfile() and m.name.endswith(".bz2")) or "PaxHeaders" in m.name:
                    continue
                try:
                    text = bz2.decompress(t.extractfile(m).read())
                except Exception:
                    rep["unreadable"] += 1
                    continue
                rep["files"] += 1
                first, last = first or m.name, m.name
                for ln in text.splitlines():
                    if not ln.strip():
                        continue
                    msg = json.loads(ln)
                    rep["messages"] += 1
                    for c in msg.get("mc") or []:
                        mc.update(c.keys())
                        d = c.get("marketDefinition")
                        if d:
                            defn.update(d.keys())
                            countries[str(d.get("countryCode"))] += 1
                            types[str(d.get("marketType"))] += 1
                        for r in c.get("rc") or []:
                            rc.update(r.keys())
    except (tarfile.ReadError, EOFError, OSError):
        pass                                       # the bytes end inside a member: the whole members before it count
    rep.update(first_file=first, last_file=last, runner_change_keys=dict(rc.most_common()),
               market_change_keys=dict(mc.most_common()), market_definition_keys=sorted(defn),
               definitions_by_country=dict(countries.most_common(10)), definitions_by_market_type=dict(types.most_common()))
    rep["volume_or_book_fields"] = sorted(set(rc) & {"tv", "trd", "batb", "batl", "atb", "atl", "bdatb", "bdatl",
                                                      "spb", "spl"})
    return rep


def _head(store, key: str) -> int | None:
    from sources.common import PREFIX
    try:
        return int(store.s3.head_object(Bucket=store.bucket, Key=f"{PREFIX}/{key}")["ContentLength"])
    except Exception as exc:
        log.info("%s: %s", key, exc)
        return None


def _range(store, key: str, n: int) -> bytes | None:
    from sources.common import PREFIX
    try:
        return store.s3.get_object(Bucket=store.bucket, Key=f"{PREFIX}/{key}", Range=f"bytes=0-{n - 1}")["Body"].read()
    except Exception as exc:
        log.info("%s: %s", key, exc)
        return None


def _top_level(store, prefix: str) -> dict:
    """The objects directly under a prefix and the folders below it (one listing call a thousand keys)."""
    from sources.common import PREFIX
    files, folders = {}, []
    for page in store.s3.get_paginator("list_objects_v2").paginate(Bucket=store.bucket, Prefix=f"{PREFIX}/{prefix}",
                                                                    Delimiter="/"):
        for o in page.get("Contents", []):
            files[o["Key"][len(PREFIX) + 1:]] = int(o["Size"])
        folders += [p["Prefix"][len(PREFIX) + 1:] for p in page.get("CommonPrefixes", [])]
    return {"files": files, "folders": folders}


def census(store) -> dict:
    rep: dict = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "ledger_tag": "us-scorecard-1204"}
    size = _head(store, BUNDLE_KEY)
    rep["bundle"] = {"key": store.where(BUNDLE_KEY), "bytes": size if size is not None else NONE}
    hrn = _head(store, HRN_KEY)
    rep["hrn_database"] = {"key": store.where(HRN_KEY), "bytes": hrn if hrn is not None else NONE}
    raw = store.get(IMPORT_KEY)
    if raw:
        imp = json.loads(raw)
        s = imp.get("stream") or {}
        rep["bundle"]["import"] = {"run_at": imp.get("run_at"), "bundle_bytes": imp.get("bundle_bytes"),
                                   "files": s.get("files"), "unreadable": s.get("unreadable"),
                                   "win_rows": s.get("win_rows"), "truncated": s.get("truncated")}
    else:
        rep["bundle"]["import"] = NONE
    top = _top_level(store, "betfair_historic/")
    tables = {k: v for k, v in top["files"].items() if TABLE_RE.fullmatch(k)}
    rep["betfair_historic"] = {"folders": top["folders"], "win_tables": tables,
                               "other_files": {k: v for k, v in top["files"].items() if k not in tables}}
    if size is not None:
        head = _range(store, BUNDLE_KEY, min(SAMPLE_BYTES, size))
        rep["stream_fields_front_of_bundle"] = stream_fields(head) if head else NONE
    if not tables:
        rep["us_win_markets"] = NONE
        rep["stopped"] = ("no horse_racing_win table is held: the US count would need the whole bundle read "
                          f"({size if size is not None else 'size unknown'} bytes), which this census does not do")
        return rep
    t = store.get_parquet(config.TARGETS_KEY)
    targets = None
    if t is not None:
        targets = set(pd.to_numeric(t["market_id"], errors="coerce").dropna().astype("int64"))
        rep["bsp_targets"] = {"markets": len(targets),
                              "dates": [str(t["meeting_date"].min()), str(t["meeting_date"].max())]}
        del t
    rep["tables"], months, countries = {}, {}, Counter()
    for key in sorted(tables):
        df = store.get_parquet(key)
        per = df.groupby(df["country"].astype(str))["market_id"].nunique()
        countries.update(per.to_dict())
        rep["tables"][key] = {"rows": int(len(df)), "markets": int(df["market_id"].nunique()),
                              "columns": list(df.columns),
                              "market_time": [str(df["market_time"].min()), str(df["market_time"].max())]}
        us = df[df["country"].isin(config.COUNTRIES)]
        if len(us):
            months.update(by_month(us, targets))
    rep["win_markets_by_country"] = {str(k): int(v) for k, v in countries.most_common(25)}
    rep["us_win_markets"] = {"country_codes_counted": list(config.COUNTRIES), "by_month": dict(sorted(months.items())),
                             "total": total(months)} if months else NONE
    return rep


def markdown(rep: dict) -> str:
    us = rep.get("us_win_markets")
    out = []
    b = rep["bundle"]
    out.append(f"Bundle: {b['bytes']:,} bytes." if isinstance(b["bytes"], int) else f"Bundle: {NONE}.")
    if not isinstance(us, dict):
        return "\n".join(out + [f"US WIN markets: {NONE}."])
    head = ["month", "markets", "venues", "runners", "with BSP", "with result", "first trade", "T-24h", "T-60",
            "T-15", "T-1", "close", "markets in BSP targets"]
    keys = ["markets", "venues", "runners", "runners_with_bsp", "runners_with_result"] + \
           [f"runners_with_{k}" for k in MARKS] + ["markets_in_bsp_targets"]

    def row(name, v):
        return "| " + " | ".join([name] + [f"{v[k]:,}" if k in v else "-" for k in keys]) + " |"
    out += ["", "| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    out += [row(m, v) for m, v in us["by_month"].items()]
    out += [row("all", us["total"]), ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from sources.common import Store
    rep = census(Store())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "us_census.json").write_text(json.dumps(rep, indent=1, default=str))
    (out / "us_census.md").write_text(markdown(rep))
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

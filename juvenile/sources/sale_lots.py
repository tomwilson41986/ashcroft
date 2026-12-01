"""Every sale lot out of the dams of UK/IE two-year-olds, read-only from the Blandford sales store.

Source: Abiqb93/HorseRacesBackend's `sale_lots` table, through its public read route
`GET /api/sales/dam/<dam>` (server.jsx `app.get("/api/sales/dam/:key")`, sales/metrics.mjs `damRecord`). One
call returns every lot the store holds out of that mare, at every house and sale type, with sale, year,
lot, sire, sex, foaling year, vendor, buyer, status, price, currency and price in pounds. The owner chose
this route (30 Nov 2026: "Seed files + public API"); the house feeds supersede the seed parts in the store,
so the route carries them too. Only GET is sent; the store's POST routes are never called.

Idempotent and resumable: each dam's answer is cached as JSON (`<cache>/<sha1 of the dam key>.json`) with
the time it was read, and a rerun reads only the dams not cached (or older than --refresh-days). The
flattened table drops the store's derived `sireMedianGbp` and `ratio` (built over all years, so they would
carry later sales into earlier races).

    python -m juvenile.sources.sale_lots --db horse_racing.db --cache .juvenile_cache/dams \\
        --out data/juvenile/sale_lots.parquet --max-minutes 300
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

import pandas as pd

log = logging.getLogger("juvenile.sale_lots")

BASE_URL = os.environ.get("SALES_API_URL", "https://horseracesbackend-production.up.railway.app")
COLUMNS = ["dam_key", "year", "sale", "type", "lot", "sire", "sex", "foaled", "vendor", "buyer", "status",
           "price", "currency", "price_gbp", "read_at"]


def dam_key(raw) -> str:
    """The store's own key (sales/normalise.mjs nameKey): accents off, a country suffix off, apostrophes and
    stops dropped, upper case, anything else to single spaces."""
    s = unicodedata.normalize("NFD", str(raw or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\s*\([A-Za-z]{2,3}\)\s*$", "", s)
    s = re.sub(r"['’`´.]", "", s).upper()
    return re.sub(r"[^A-Z0-9]+", " ", s).strip()


def dams_of_two_year_olds(db_path: str, from_date: str = "2015-01-01") -> list[str]:
    """Distinct dam keys of every two-year-old runner in race_results from `from_date`."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT DISTINCT dam FROM race_results WHERE CAST(horse_age AS INTEGER) = 2 AND race_date >= ? "
            "AND dam IS NOT NULL AND TRIM(dam) <> ''", (from_date,)).fetchall()
    finally:
        con.close()
    return sorted({k for k in (dam_key(r[0]) for r in rows) if k})


def _path(cache: str, key: str) -> str:
    return os.path.join(cache, hashlib.sha1(key.encode()).hexdigest() + ".json")


def fetch(dams: list[str], cache: str, base_url: str = BASE_URL, per_second: float = 1.0,
          max_minutes: float = 300.0, refresh_days: float | None = None, timeout: float = 60.0) -> dict:
    """Read each dam not cached (or stale); polite (`per_second`), stops at `max_minutes`. Returns counts."""
    os.makedirs(cache, exist_ok=True)
    deadline = time.monotonic() + max_minutes * 60
    now = time.time()
    todo = []
    for k in dams:
        p = _path(cache, k)
        if os.path.exists(p) and (refresh_days is None or now - os.path.getmtime(p) < refresh_days * 86400):
            continue
        todo.append(k)
    got = failed = 0
    for k in todo:
        if time.monotonic() > deadline:
            break
        url = f"{base_url}/api/sales/dam/{urllib.parse.quote(k)}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "racing2-juvenile/1"}),
                                        timeout=timeout) as r:
                body = json.loads(r.read())
            body["_read_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            body["_dam_key"] = k
            with open(_path(cache, k) + ".tmp", "w") as f:
                json.dump(body, f)
            os.replace(_path(cache, k) + ".tmp", _path(cache, k))
            got += 1
        except Exception as e:                       # one dam failing never stops the rest; rerun to retry
            failed += 1
            log.warning("dam %r: %s", k, e)
        time.sleep(1.0 / per_second)
    return {"dams": len(dams), "cached_before": len(dams) - len(todo), "read": got, "failed": failed,
            "left": len(todo) - got - failed}


def flatten(dams: list[str], cache: str) -> pd.DataFrame:
    """One row per lot from the cached answers of `dams` (dams not cached are skipped and counted)."""
    rows = []
    for k in dams:
        p = _path(cache, k)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            body = json.load(f)
        for lot in body.get("lots") or []:
            rows.append({"dam_key": k, "year": lot.get("year"), "sale": lot.get("sale"), "type": lot.get("type"),
                         "lot": lot.get("lot"), "sire": lot.get("sire"), "sex": lot.get("sex"),
                         "foaled": lot.get("foaled"), "vendor": lot.get("vendor"), "buyer": lot.get("buyer"),
                         "status": lot.get("status"), "price": lot.get("price"), "currency": lot.get("currency"),
                         "price_gbp": lot.get("priceGbp"), "read_at": body.get("_read_at")})
    out = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("year", "foaled", "price", "price_gbp"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def summary(lots: pd.DataFrame) -> dict:
    """Rows, duplicates, nulls in key fields and the year range: the data check the plan asks for."""
    key = ["dam_key", "year", "sale", "lot"]
    return {"rows": int(len(lots)),
            "dams_with_lots": int(lots["dam_key"].nunique()) if len(lots) else 0,
            "duplicate_lots": int(lots.duplicated(key).sum()) if len(lots) else 0,
            "null_foaled": int(lots["foaled"].isna().sum()), "null_sale": int(lots["sale"].isna().sum()),
            "by_type": {str(k): int(v) for k, v in lots["type"].value_counts(dropna=False).items()},
            "by_status": {str(k): int(v) for k, v in lots["status"].value_counts(dropna=False).items()},
            "year_min": None if lots.empty else int(lots["year"].min()),
            "year_max": None if lots.empty else int(lots["year"].max())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="horse_racing.db")
    ap.add_argument("--from-date", default="2015-01-01")
    ap.add_argument("--cache", default=".juvenile_cache/dams")
    ap.add_argument("--out", default="data/juvenile/sale_lots.parquet")
    ap.add_argument("--summary", default="reports/juvenile/sale_lots_summary.json")
    ap.add_argument("--per-second", type=float, default=1.0)
    ap.add_argument("--max-minutes", type=float, default=300.0)
    ap.add_argument("--refresh-days", type=float, default=None)
    ap.add_argument("--no-fetch", action="store_true", help="flatten the cache only")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dams = dams_of_two_year_olds(a.db, a.from_date)
    log.info("dams of two-year-olds since %s: %d", a.from_date, len(dams))
    counts = {} if a.no_fetch else fetch(dams, a.cache, per_second=a.per_second, max_minutes=a.max_minutes,
                                         refresh_days=a.refresh_days)
    lots = flatten(dams, a.cache)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    lots.to_parquet(a.out, index=False)
    rep = {"source": f"{BASE_URL}/api/sales/dam/<dam>", "fetch": counts, **summary(lots),
           "written": a.out, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(a.summary) or ".", exist_ok=True)
    with open(a.summary, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

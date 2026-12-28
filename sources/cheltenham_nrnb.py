"""racing² - bookmakers' ante-post prices for the Cheltenham Festival 2027 beside Betfair's (the owner, 28 Dec 2026:
"Log Cheltenham prices"; reports/antepost_review_1228.md section 4). Read-only: no bet is placed anywhere.

One read of Oddschecker's page for each Festival race through the owner's Parse API (1 credit a race, about 28 a day):
every firm's price, with Betfair's and Matchbook's on the same page at the same moment. The page does not say whether a
price is Non Runner No Bet (NRNB), so the terms come from ``data/antepost/nrnb_terms_2027.csv``: one line a firm, the day
its offer began, the races it covers ("all" or slugs joined by |) and the page that says so. A price is marked NRNB only
from that day on; with no line it is "unknown", never assumed.

Raw responses and the table go to the private store (s3://$CAPTURE_BUCKET/sources/antepost_bookmakers/), never to the
repository, which is public. Mondays only until 25 Jan 2027 (the 2026 offers began about 30 Jan), then daily to the
Festival's last day, 19 Mar 2027.

    python -m sources.cheltenham_nrnb --log [--force] [--root <folder>]
    python -m sources.cheltenham_nrnb --build [--root <folder>]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from sources.common import Store, gunzip, gz
from sources.parse_odds import UK, OutOfCredits, Parse, _data, _now, fractional

SOURCE = "antepost_bookmakers"
TERMS = Path(__file__).resolve().parents[1] / "data" / "antepost" / "nrnb_terms_2027.csv"
DAILY_FROM, LAST_DAY = date(2027, 1, 25), date(2027, 3, 19)
PREFIX = "cheltenham-festival/"
SEARCHES = ("Ante-Post Racing Cheltenham Festival", "Cheltenham Festival Arkle", "Cheltenham Festival Plate Handicap Chase")
EXCHANGES = {"BF": "Betfair", "MA": "Matchbook"}
#: The races listed on 28 Dec 2026 (the Arkle and the Plate were not yet); each run's search adds any new one.
RACES = tuple(PREFIX + s + "/winner" for s in (
    "supreme-novices-hurdle", "ultima-handicap-chase", "champion-hurdle", "national-hunt-novices-handicap-chase",
    "hallgarten-and-novum-wines-juvenile-handicap-hurdle", "turners-novices-hurdle", "brown-advisory-novices-chase",
    "cross-country-chase", "champion-chase", "johnny-henderson-grand-annual-handicap-chase", "champion-bumper",
    "bet-mgm-cup-handicap-hurdle", "mares-novices-hurdle", "jack-richards-novices-handicap-chase", "ryanair-chase",
    "mares-hurdle", "stayers-hurdle", "pertemps-network-final-handicap-hurdle",
    "fulke-walwyn-kim-muir-amateur-jockeys-handicap-chase", "triumph-hurdle", "county-handicap-hurdle", "mares-chase",
    "cheltenham-gold-cup", "hunters-chase", "martin-pipe-handicap-hurdle", "albert-bartlett-novices-hurdle"))


def due(today: date) -> bool:
    return today <= LAST_DAY and (today >= DAILY_FROM or today.weekday() == 0)


def found_races(responses: list[dict]) -> set[str]:
    out = set()
    for body in responses:
        for r in ((body.get("data") or {}).get("results") or []) if body.get("status") == "success" else []:
            slug = str(r.get("market_map") or "")
            if re.fullmatch(re.escape(PREFIX) + r"[a-z0-9-]+/winner", slug) and str(r.get("start_time") or "")[:6] == "202703":
                out.add(slug)
    return out


def log_prices(store: Store, p: Parse) -> dict:
    """One read of every race. A race that fails is reported, never filled in."""
    seen, failed = [], {}
    for q in SEARCHES:
        seen.append(p.call("oddschecker", "search_events", {"query": q}, tries=2)["body"])
    slugs = sorted(set(RACES) | found_races(seen))
    priced = 0
    for slug in slugs:
        at = _now()
        got = p.call("oddschecker", "get_race_odds", {"market_slug": slug})
        env = {"fetched_utc": at.isoformat(), "market_slug": slug, "status_code": got["status_code"],
               "credits": got["credits"], "response": got["body"]}
        store.put(f"{SOURCE}/raw/{at:%Y-%m-%d}/{at:%H%M%S%f}_{slug.split('/')[1]}.json.gz", gz(json.dumps(env).encode()))
        if ((_data(env) or {}).get("runners")):
            priced += 1
        else:
            failed[slug] = got["status_code"]
    return {"races": len(slugs), "priced": priced, "no_prices": failed, "new_races": sorted(set(slugs) - set(RACES)),
            "credits_spent": p.spent, "credits_left": p.remaining}


def read_terms(path: Path = TERMS) -> pd.DataFrame:
    t = pd.read_csv(path, dtype=str)
    bad = t[t[["firm", "from_date_uk", "races", "source_url"]].isna().any(axis=1)]
    if len(bad):
        raise ValueError(f"terms without a firm, date, races or source: {bad['firm'].tolist()}")
    return t


def terms_of(firm: str, slug: str, day: str, terms: pd.DataFrame) -> str:
    for r in terms[terms["firm"] == firm].itertuples():
        if day >= r.from_date_uk and (r.races == "all" or slug.split("/")[1] in r.races.split("|")):
            return "nrnb"
    return "unknown"


def table(store: Store, terms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key in sorted(store.listing(f"{SOURCE}/raw/")):
        env = json.loads(gunzip(store.get(key)))
        d = _data(env) or {}
        names = {k: v.get("bookmakerName") for k, v in (d.get("bookmakers") or {}).items()}
        day = datetime.fromisoformat(env["fetched_utc"]).astimezone(UK).date().isoformat()
        for r in d.get("runners") or []:
            odds = r.get("odds") or {}
            for code, frac in odds.items():
                firm = names.get(code) or code
                rows.append({"fetched_utc": env["fetched_utc"], "day_uk": day, "race": env["market_slug"].split("/")[1],
                             "horse": r.get("name"), "code": code, "firm": firm, "fractional": frac,
                             "price": fractional(frac), "exchange": code in EXCHANGES,
                             "terms": "all-in" if code in EXCHANGES else terms_of(firm, env["market_slug"], day, terms),
                             "betfair_shown": fractional(odds.get("BF")), "matchbook_shown": fractional(odds.get("MA"))})
    return pd.DataFrame(rows)


def build(store: Store) -> dict:
    t = table(store, read_terms())
    if t.empty:
        return {"rows": 0}
    dup = int(t.duplicated(["fetched_utc", "race", "horse", "code"]).sum())
    store.put_parquet(f"{SOURCE}/prices.parquet", t)
    return {"rows": len(t), "duplicates": dup, "unpriced": int(t["price"].isna().sum()), "races": int(t["race"].nunique()),
            "horses": int(t.groupby("race")["horse"].nunique().sum()), "firms": int(t.loc[~t["exchange"], "firm"].nunique()),
            "days": [t["day_uk"].min(), t["day_uk"].max(), int(t["day_uk"].nunique())],
            "betfair_beside": round(float(t.loc[~t["exchange"], "betfair_shown"].notna().mean()), 3),
            "terms": t["terms"].value_counts().to_dict()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--force", action="store_true", help="read today even if today is not a logging day")
    ap.add_argument("--floor", type=int, default=200, help="stop when the account's credits fall under this")
    ap.add_argument("--root", default=None, help="a local folder in place of S3")
    a = ap.parse_args(argv)
    store, out, rc = Store(a.root), {}, 0
    if a.log and (a.force or due(_now().astimezone(UK).date())):
        try:
            out["log"] = log_prices(store, Parse(floor=a.floor))
            rc = 0 if out["log"]["priced"] else 1          # nothing read is a failure, not a quiet success
        except OutOfCredits as exc:
            out["log"], rc = {"stopped": str(exc)}, 1
    elif a.log:
        out["log"] = "not a logging day"
    if a.build:
        out["build"] = build(store)
    print(json.dumps(out, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())

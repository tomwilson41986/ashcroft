"""The race header of an HRN entries-results page: distance, surface, class and purse (US review, 4 Dec 2026, item 7).

us/hrn_parse.py reads the runners of a page and leaves the header of each race unread. The header is where HRN prints
what Betfair's US price files do not hold: the surface, the class with its claiming price, the age and sex conditions
and the purse.

    <a class="race-header" id="race-1"> Churchill Downs Race # 1, <time class="race-time" datetime="...Z">
    <div class="... race-distance"> 5F, Dirt, Maiden Special Weight </div>
    <div class="... race-restrictions"> Fillies | 2 Year Olds </div>
    <div class="... race-purse"> Purse: $92,000 </div>

One row a race: the text as printed, and what was read from it. A part that cannot be read is left empty (None), never
guessed; ``parse_rate`` counts them. Pages are untrusted data: only the text of these four elements is read, nothing
is followed or executed. Nothing is written: the pages table is opened read-only.

    python -m us.hrn_header --db ~/.ashcroft/us/morning_lines.sqlite          # the parse rate on every page held
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import zlib
from collections import Counter
from fractions import Fraction

from us import config

#: '6 1/2F', '1M', '1 1/16M', '1 m', '6 f', '400Y', '1 3/8 m'; '1M 70Y' is two parts
DIST_PART_RE = re.compile(r"(\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)\s*([mfy])\b", re.I)
UNIT_M = {"m": config.MILE_M, "f": config.FURLONG_M, "y": config.YARD_M}
#: HRN's surface words -> one of dirt, turf, synthetic; a word not listed here is kept as printed and counted
SURFACES = {"dirt": "dirt", "turf": "turf", "inner turf": "turf", "outer turf": "turf", "inner dirt": "dirt",
            "all weather track": "synthetic", "all weather": "synthetic", "synthetic": "synthetic",
            "tapeta": "synthetic", "polytrack": "synthetic"}
MONEY_RE = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)")
#: a stakes race is printed by its name: 'John Valene Memorial S.', 'Clark S. (G2)', '... Stakes', '... H.'
STAKES_RE = re.compile(r"(?:\bS\.|\bH\.|\bStakes\b|\(G[123]\)|\bDerby\b|\bOaks\b|\bFuturity\b)(?:\s*\(.*\))?\s*$", re.I)
FIELDS = ("distance_m", "surface", "race_class", "purse_usd")


def distance_m(text) -> float | None:
    """'6 1/2F' 1307.6, '1M 70Y' 1673.4, '1 1/16M' 1709.9, '400Y' 365.8 (metres, one decimal); None when unreadable.
    The whole text must be distance parts: 'About 6F' or a stray word gives None, not a guess."""
    s = " ".join(str(text or "").split())
    parts = DIST_PART_RE.findall(s)
    if not parts or DIST_PART_RE.sub("", s).strip(" ,"):
        return None
    total = 0.0
    for num, unit in parts:
        total += float(sum(Fraction(x) for x in num.split())) * UNIT_M[unit.lower()]
    return round(total, 1) if total > 0 else None


def race_class(text) -> dict:
    """The class as printed -> its family (us.config.race_family's words, with a named race read as stakes) and the
    claiming price where one is printed ('$5,000 Claiming' 5000.0). 'other' is a class not recognised, kept as text."""
    s = " ".join(str(text or "").split())
    if not s:
        return {"race_class": None, "claim_price_usd": None}
    m = MONEY_RE.match(s)
    fam = config.race_family(s)
    if fam == "other" and STAKES_RE.search(s):
        fam = "stakes"
    return {"race_class": fam, "claim_price_usd": float(m.group(1).replace(",", "")) if m else None}


def _text(el) -> str:
    return " ".join(el.get_text(" ", strip=True).split()) if el is not None else ""


def parse_headers(html: str, slug: str = "", race_date: str = "") -> list[dict]:
    """Every race header on one page, in page order."""
    from bs4 import BeautifulSoup

    out = []
    for chunk in str(html).split('<a class="race-header"')[1:]:
        soup = BeautifulSoup('<a class="race-header"' + chunk, "html.parser")
        head = soup.find("a", class_="race-header")
        rm = re.search(r"Race\s*#\s*(\d+)", _text(head))
        if not rm:
            continue
        t = head.find("time") if head is not None else None
        line = _text(soup.find(class_="race-distance"))
        # 'distance, surface, class': the class may hold commas of its own ('$5,000 Claiming'), so split twice only
        bits = [b.strip() for b in line.split(",", 2)] if line else []
        dist_text = bits[0] if bits else ""
        surf_text = bits[1] if len(bits) > 1 else ""
        class_text = bits[2].strip(" ,") if len(bits) > 2 else ""
        restr = _text(soup.find(class_="race-restrictions"))
        sex, _, age = (x.strip() for x in restr.partition("|"))
        purse_text = _text(soup.find(class_="race-purse"))
        pm = MONEY_RE.search(purse_text)
        dm = distance_m(dist_text)
        row = {"slug": slug, "race_date": race_date, "race": int(rm.group(1)),
               "post_time_utc": (t.get("datetime") or None) if t is not None else None,
               "distance_text": dist_text or None, "distance_m": dm,
               "surface_text": surf_text or None, "surface": SURFACES.get(surf_text.lower()),
               "class_text": class_text or None, **race_class(class_text),
               "sex_text": sex or None, "age_text": age or None,
               "purse_usd": float(pm.group(1).replace(",", "")) if pm else None}
        out.append(row)
    return out


def parse_rate(rows: list[dict]) -> dict:
    """How much of the headers was read: per field, the races with a value; the texts that were not read."""
    n = len(rows)
    rep = {"races": n,
           "read": {f: sum(1 for r in rows if r.get(f) is not None) for f in FIELDS},
           "all_four_read": sum(1 for r in rows if all(r.get(f) is not None for f in FIELDS)),
           "class_other": sum(1 for r in rows if r.get("race_class") == "other"),
           "surfaces": dict(Counter(r["surface"] or f"unread: {r['surface_text']}" for r in rows).most_common()),
           "classes": dict(Counter(str(r["race_class"]) for r in rows).most_common()),
           "claim_price_read": sum(1 for r in rows if r.get("claim_price_usd") is not None),
           "post_time_read": sum(1 for r in rows if r.get("post_time_utc")),
           "unread_distance_texts": dict(Counter(str(r["distance_text"]) for r in rows
                                                 if r["distance_m"] is None).most_common(20)),
           "class_other_texts": dict(Counter(str(r["class_text"]) for r in rows
                                             if r.get("race_class") in (None, "other")).most_common(20))}
    rep["share_all_four"] = round(rep["all_four_read"] / n, 4) if n else None
    return rep


def read_db(path: str) -> tuple[list[dict], dict]:
    """Every stored page of an HRN database (us/hrn_feed.py's pages table), opened read-only -> the header rows and
    the page accounting (pages in, pages with a body, pages with no race header)."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows, pages = [], Counter()
    try:
        for slug, day, kind, status, body in con.execute(
                "select slug, race_date, kind, http_status, body_zlib from pages order by slug, race_date, kind"):
            pages["pages"] += 1
            pages[f"kind {kind}"] += 1
            if not body:
                pages["no body"] += 1
                continue
            try:
                html = zlib.decompress(body).decode("utf-8", "replace")
            except zlib.error:
                pages["body unreadable"] += 1
                continue
            got = parse_headers(html, slug, day)
            # a page fetched in the morning and again in the evening prints the same header twice: both are counted
            # (the parse rate is per page held), and the kind is kept so a later table can choose one
            for r in got:
                r["kind"] = kind
            pages["pages with a race header"] += bool(got)
            pages["race-header anchors"] += html.count('<a class="race-header"')
            rows += got
    finally:
        con.close()
    return rows, dict(pages)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True, help="an HRN database (pages table); opened read-only")
    a = ap.parse_args(argv)
    rows, pages = read_db(a.db)
    rep = {"db": a.db, "pages": pages, **parse_rate(rows),
           "races_one_a_slug_day": len({(r["slug"], r["race_date"], r["race"]) for r in rows}),
           "slugs": len({r["slug"] for r in rows}),
           "dates": sorted({r["race_date"] for r in rows})[:1] + sorted({r["race_date"] for r in rows})[-1:]}
    rep["headers_equal_anchors"] = rep["races"] == pages.get("race-header anchors")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

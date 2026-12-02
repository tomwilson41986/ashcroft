"""What is American about the US model: the jurisdiction's settings, kept apart from the UK/IE code (us/README.md).

Only what the data in hand shows is filled in; each later stage adds its part.
"""

from __future__ import annotations

import re

#: the Betfair price-file market (reports/all_markets_priorities.md: USA win files archived from 2018 by
#: betfair_prices.py --archive). The name is checked by us.data --markets before the build reads it.
PRICE_FILE_MARKET = "usawin"
#: the country codes Betfair writes in US meeting names; the build reports every code it meets
COUNTRIES = ("US", "USA")

#: the S3 store keys (under s3://$CAPTURE_BUCKET/sources/, sources.common.Store)
TARGETS_KEY = "us/bsp_targets.parquet"
TARGETS_REPORT_KEY = "us/bsp_targets_report.json"
LIQUIDITY_KEY = "us/liquidity_report.json"

#: US race times in UK hours: day cards from about 16:00 UK, night cards to about 05:00 UK the next morning
UK_HOURS = ("16:00", "05:00")

#: Betfair's US harness markets, if any sit in the same files, carry the gait in their names
HARNESS_RE = re.compile(r"\b(?:Pace|Trot|Harness)\b", re.I)

#: a furlong and a yard in metres, for US race distances written in miles, furlongs and yards
FURLONG_M = 201.168
YARD_M = 0.9144
MILE_M = 1609.344


def race_family(race_type) -> str:
    """The race-type words in Betfair's US market name as a family: stakes, allowance, maiden claiming, maiden,
    starter, claiming, handicap, other. Descriptive only, from the words Betfair writes."""
    t = str(race_type or "").strip().lower()
    if re.search(r"\b(?:stk|stakes|grd|g[123]|listed)\b", t):
        return "stakes"
    if re.search(r"\b(?:mdn|maiden)\b", t) and re.search(r"\b(?:clm|claim)", t):
        return "maiden claiming"
    if re.search(r"\b(?:mdn|maiden|msw)\b", t):
        return "maiden"
    if re.search(r"\b(?:strt|starter)\b", t):
        return "starter"
    if re.search(r"\b(?:alw|allw|allow|aoc|opt)", t):
        return "allowance"
    if re.search(r"\b(?:clm|claim)", t):
        return "claiming"
    if re.search(r"\b(?:hcap|handicap)\b", t):
        return "handicap"
    return "other"

"""What is American about the US model: the jurisdiction's settings, kept apart from the UK/IE code (us/README.md).

Only what the data in hand shows is filled in; each later stage adds its part.
"""

from __future__ import annotations

import os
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

#: Betfair commission on US markets, on a market's net winnings: 2%, CONFIRMED from the account's settled bets (the
#: owner, 10 Dec 2026: "make the 2% change and register the follow-up"; us-execution-check.yml run 48525682868,
#: us/commission_check_us.py, artifact us-commission-2 commission_us.json: 461 bets on 308 markets, 104 charged, every
#: charged market's half-penny interval meets in [0.02, 0.02006], pass true, pooled 0.02007, account discountRate 14.0;
#: ledger us-commission-1203). This is the working rate: every US P&L not already registered and read is at it.
COMMISSION_US = 0.02
#: the 2% the first US reads were scored at (au/model.py's figure, ledger us-picks-bsp-1202 and us-bsp-model-1202).
#: The same figure as COMMISSION_US since 10 Dec 2026; kept for the tables whose key names it (us/review_day.py c2).
COMMISSION_US_EARLIER = 0.02
#: the 5% that was the UNCONFIRMED working figure from 4 Dec 2026 (US review, decision 1) until the 10 Dec 2026
#: confirmation. Fixed: the reads registered and read at it keep it (us-tom-earlyprice-1209 in us/tom_early.py,
#: us-lay-bsp-1204 in us/lay_study.py). Otherwise only ever shown beside COMMISSION_US; nothing new is judged at it.
COMMISSION_US_UNCONFIRMED = 0.05
#: the rates a report shows side by side: the working (confirmed) 2% first, then the earlier unconfirmed 5%
COMMISSIONS_SHOWN = (COMMISSION_US, COMMISSION_US_UNCONFIRMED)

#: how the picks bettor (us/bettor.py) sends a bet, from the environment variable US_ORDER_MODE:
#:   take  (the default: the behaviour of 4 Dec 2026) a LIMIT back at the best back 2 minutes before the scheduled
#:         off, unmatched part at the BSP; with no price holding the stake by 1 minute out, a MARKET_ON_CLOSE back;
#:   sp    one MARKET_ON_CLOSE back 2 minutes out: the stake at the BSP. NOT a LIMIT_ON_CLOSE at 31.0: a back's
#:         limit on close is its MINIMUM price (us/bettor.py sp_instruction gives the sources), so that order would
#:         bet only the horses whose BSP is 31.0 or longer. No Betfair order caps a back's BSP from above: in every
#:         mode the 30-1 cap is held when the bet is decided against the best back, Betfair's near SP and its far SP
#:         (us/bettor.py cap_ok, US review 7 Dec 2026), and in this mode a horse with no back price to hold it
#:         against is not bet. The BSP can still drift past 31 after the decision: us/sp_verify.py counts it.
ORDER_MODES = ("take", "sp")
ORDER_MODE_ENV = "US_ORDER_MODE"
#: the 30-1 cap as decimal odds (the owner, 25 Nov 2026: "I don't want to bet 30-1 shots at all")
SP_LIMIT_PRICE = 31.0

#: the bettor's hardening (us/bettor.py: the decided set restored from the ledger, the catalogue re-read, the loop
#: kept until every market is off), from US_BETTOR_HARDEN: 'yes' or 'no'; unset, it is on for paper and OFF for live
#: orders, so the live bettor is as it was until the owner turns it on.
HARDEN_ENV = "US_BETTOR_HARDEN"
#: seconds between catalogue reads when the hardening is on
CATALOGUE_REFRESH_SECONDS = 300


def harden(live: bool, env=None) -> bool:
    v = str((os.environ if env is None else env).get(HARDEN_ENV) or "").strip().lower()
    if v not in ("", "yes", "no"):
        raise ValueError(f"{HARDEN_ENV}={v!r}: must be yes, no or unset")
    return v == "yes" or (v == "" and not live)


def order_mode(env=None) -> str:
    """The order mode in force: US_ORDER_MODE, 'take' when unset or blank. Any other word is an error, never a guess:
    a mistyped mode must not place money in a mode nobody chose."""
    v = str((os.environ if env is None else env).get(ORDER_MODE_ENV) or "").strip().lower() or "take"
    if v not in ORDER_MODES:
        raise ValueError(f"{ORDER_MODE_ENV}={v!r}: must be one of {ORDER_MODES}")
    return v


#: the mode when the variable is unset. The variable is read when the bettor starts (order_mode()), not on import, so
#: a mistyped value stops the bettor and nothing else that imports this module
ORDER_MODE = "take"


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

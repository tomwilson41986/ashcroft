"""When a sale lot became public: the sale calendar, at month resolution.

No source the 2yo model can read holds a sale's exact dates historically (docs/juvenile_model_plan.md,
"Gap"). The calendar (juvenile/sale_calendar.csv) gives each sale, by a pattern on its name, the month it
opens per the house scrapers in Abiqb93/HorseRacesBackend (each row cites its file and line), and a later
month where another source disagrees (the Guineas Breeze-Up: April in the backend, May in equineeconomics).

The leak rule is conservative: a lot is public from the first day of the month after its latest month
(`available_from`). A sale whose month is not in the calendar is public only from 1 January of the year
after the sale, which never hides a foal or yearling sale from a two-year-old's races but does hide an
unknown in-season (breeze-up, horses-in-training) sale until it is verified. `days_since` is measured from
the last day of the latest month, so it is a lower bound on the true days since the sale.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

CALENDAR_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sale_calendar.csv")


@dataclass(frozen=True)
class Rule:
    pattern: str
    sale_type: str
    month_lo: int
    month_hi: int
    source: str


def norm_sale(name) -> str:
    """'Tattersalls Craven Breeze-Up' -> 'tattersalls craven breeze up'."""
    return re.sub(r"[^a-z0-9&]+", " ", str(name or "").lower()).strip()


@lru_cache(maxsize=4)
def rules(path: str = CALENDAR_PATH) -> tuple[Rule, ...]:
    with open(path, newline="") as f:
        out = [Rule(norm_sale(r["pattern"]), r["sale_type"], int(r["month_lo"]), int(r["month_hi"]), r["source"])
               for r in csv.DictReader(f)]
    # The longest pattern first, so 'goffs orby book 2' wins over 'goffs orby'.
    return tuple(sorted(out, key=lambda r: -len(r.pattern)))


def rule_for(sale_name, path: str = CALENDAR_PATH) -> Rule | None:
    s = norm_sale(sale_name)
    for r in rules(path):
        if r.pattern and r.pattern in s:
            return r
    return None


def availability(sales: pd.DataFrame, path: str = CALENDAR_PATH) -> pd.DataFrame:
    """For a frame with `sale` (name) and `year`: `available_from` (Timestamp), `sale_end` (the last day of
    the latest month, NaT where the month is unknown) and `calendar_source` ('' where no rule matched)."""
    names = sales["sale"].astype(str)
    year = pd.to_numeric(sales["year"], errors="coerce")
    found = {n: rule_for(n, path) for n in names.unique()}
    hi = names.map(lambda n: found[n].month_hi if found[n] else None).astype("float")
    src = names.map(lambda n: found[n].source if found[n] else "")
    known = hi.notna() & year.notna()
    first_of_next = pd.to_datetime(
        pd.DataFrame({"year": year.where(known, 2000), "month": hi.where(known, 1), "day": 1}).astype(int)
    ) + pd.offsets.MonthBegin(1)
    end = (first_of_next - pd.Timedelta(days=1)).where(known)
    fallback = pd.to_datetime((year.fillna(1999) + 1).astype(int).astype(str) + "-01-01")
    return pd.DataFrame({"available_from": first_of_next.where(known, fallback).where(year.notna()),
                         "sale_end": end, "calendar_source": src}, index=sales.index)

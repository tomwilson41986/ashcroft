"""The US research harness's splits: monthly expanding walk-forward folds, a purge, inner folds and the lockbox.

US model review of 7 Dec 2026 (reports/us_model_review_1207.md, section 4 "Validation" and "Hold-out", section 8
PR C; ledger us-harness-1208). Every US read that goes through us/block_batch.py is split here:

  - Outer folds, monthly and expanding. For each test month M the fit window is every row dated before the first day
    of M less ``purge_days`` (default 1): with a 1-day purge the last day before the month is in neither the fit nor
    the test, so a feature built over a US night card that crosses midnight UK cannot carry a test-day row into the
    fit. The test is every row dated in M. A month is never refitted inside itself.
  - Inner folds, for any tuning or early stopping: the last ``inner_months`` (default 3) calendar months of each fit
    window, one inner fold a month, each split the same way (its own fit before its first day less the purge). The
    outer test month is never read to choose a setting.
  - The lockbox. LOCKBOX_START is the first day no research read may load. 2026-12-08 is the REVIEW'S PROPOSAL
    (section 4 "Hold-out": 1-7 Dec 2026 have been looked at already and are treated as burned; section 9 decision
    4). The owner has not confirmed it: every function takes the date as an argument, so another date is a change
    of argument, not of code. ``lockbox_guard`` raises if any row on or after the start is present; the outer folds
    end the day before it.

M0's ORIGINAL scheme is not this one. us/model.py (ledger us-bsp-model-1202, run 46848320847) fitted M0 by year
through au.model.walk_forward: for test year Y, fit on every runner dated before 1 Jan Y, price every runner of Y,
no purge, no inner folds, 400 rounds. ``yearly_folds`` describes that scheme as Fold objects so the reproduction
can show its splits are the same rows (us/block_batch.py --reproduce fits it with au.model.walk_forward itself).

Nothing here reads S3 or fits a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

#: the lockbox start the review PROPOSES (reports/us_model_review_1207.md section 4 "Hold-out", section 9 decision 4).
#: Not confirmed by the owner: pass another date to any function here to change it.
LOCKBOX_START = "2026-12-08"
#: the purge between a fit window and its test month, in days (review section 4 "Validation")
PURGE_DAYS = 1
#: the inner folds: the last months of each fit window (review section 4 "Validation")
INNER_MONTHS = 3
DATE_COL = "meeting_date"


class LockboxError(RuntimeError):
    """A row on or after the lockbox start reached a research read."""


@dataclass(frozen=True)
class Fold:
    """One split. Dates are ISO days; ``fit_before`` is exclusive, ``test_from`` and ``test_to`` inclusive.
    ``fit_from`` is None for an expanding window (every earlier row)."""
    name: str
    fit_before: str
    test_from: str
    test_to: str
    fit_from: str | None = None
    inner: tuple[Fold, ...] = field(default_factory=tuple)

    def fit_mask(self, dates: pd.Series) -> pd.Series:
        d = _days(dates)
        m = d < pd.Timestamp(self.fit_before)
        if self.fit_from is not None:
            m &= d >= pd.Timestamp(self.fit_from)
        return m

    def test_mask(self, dates: pd.Series) -> pd.Series:
        d = _days(dates)
        return (d >= pd.Timestamp(self.test_from)) & (d <= pd.Timestamp(self.test_to))

    def purged(self) -> list[str]:
        """The days in neither the fit nor the test: from fit_before to the day before test_from."""
        lo, hi = pd.Timestamp(self.fit_before), pd.Timestamp(self.test_from) - pd.Timedelta(days=1)
        return [d.strftime("%Y-%m-%d") for d in pd.date_range(lo, hi)] if lo <= hi else []


def _days(dates) -> pd.Series:
    """Any date column (ISO strings, datetimes) as midnight timestamps."""
    s = pd.Series(dates) if not isinstance(dates, pd.Series) else dates
    return pd.to_datetime(s.astype(str).str[:10], format="%Y-%m-%d")


def lockbox_guard(df: pd.DataFrame, start: str = LOCKBOX_START, date_col: str = DATE_COL) -> dict:
    """Raise LockboxError if any row of ``df`` is dated on or after ``start``; otherwise the rows and last date held.
    A read must cut the lockbox away BEFORE it builds anything, then call this on what it kept."""
    if date_col not in df:
        raise LockboxError(f"no {date_col!r} column: the lockbox cannot be checked, so nothing is read")
    d = _days(df[date_col])
    if d.isna().any():
        raise LockboxError(f"{int(d.isna().sum())} rows have no {date_col}: the lockbox cannot be checked")
    late = d >= pd.Timestamp(start)
    if late.any():
        raise LockboxError(f"{int(late.sum())} rows dated on or after the lockbox start {start} "
                           f"(first {d[late].min():%Y-%m-%d}, last {d[late].max():%Y-%m-%d}): a research read "
                           "never loads the lockbox")
    return {"lockbox_start": start, "rows": len(df),
            "last_date": d.max().strftime("%Y-%m-%d") if len(d) else None}


def cut_lockbox(df: pd.DataFrame, start: str = LOCKBOX_START, date_col: str = DATE_COL) -> tuple[pd.DataFrame, dict]:
    """``df`` without its rows on or after ``start``, the count dropped, and the guard's check of what is left."""
    late = _days(df[date_col]) >= pd.Timestamp(start)
    kept = df[~late]
    rep = {"rows_in": len(df), "rows_dropped_lockbox": int(late.sum())}
    rep.update(lockbox_guard(kept, start, date_col))
    return kept, rep


def _month_start(x) -> pd.Timestamp:
    t = pd.Timestamp(str(x)[:7] + "-01")
    return t


def _inner(fit_before: pd.Timestamp, first_day: pd.Timestamp, months: int, purge: int) -> tuple[Fold, ...]:
    """The last ``months`` calendar months of a fit window that ends the day before ``fit_before``."""
    last_day = fit_before - pd.Timedelta(days=1)
    out = []
    for k in range(months - 1, -1, -1):
        m0 = _month_start(last_day) - pd.DateOffset(months=k)
        lo = max(m0, first_day)
        hi = min(m0 + pd.DateOffset(months=1) - pd.Timedelta(days=1), last_day)
        if lo > hi:
            continue
        ifit = lo - pd.Timedelta(days=purge)
        if ifit <= first_day:                 # no row to fit before this inner month
            continue
        out.append(Fold(f"inner-{lo:%Y-%m}", ifit.strftime("%Y-%m-%d"), lo.strftime("%Y-%m-%d"),
                        hi.strftime("%Y-%m-%d")))
    return tuple(out)


def monthly_folds(first_test_month: str, last_test_month: str, first_day: str, purge_days: int = PURGE_DAYS,
                  inner_months: int = INNER_MONTHS, lockbox_start: str = LOCKBOX_START) -> list[Fold]:
    """Monthly expanding folds, test months ``first_test_month`` to ``last_test_month`` (YYYY-MM), each with its inner
    folds. ``first_day`` is the earliest date held (the inner folds start no earlier). A test month is cut the day
    before ``lockbox_start``; a month that starts on or after it is not a fold."""
    if purge_days < 0 or inner_months < 0:
        raise ValueError("the purge and the inner months cannot be negative")
    box = pd.Timestamp(lockbox_start)
    first = pd.Timestamp(first_day)
    out = []
    m = _month_start(first_test_month)
    stop = _month_start(last_test_month)
    while m <= stop:
        if m >= box:
            break
        hi = min(m + pd.DateOffset(months=1) - pd.Timedelta(days=1), box - pd.Timedelta(days=1))
        fb = m - pd.Timedelta(days=purge_days)
        if fb > first:
            out.append(Fold(f"{m:%Y-%m}", fb.strftime("%Y-%m-%d"), m.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d"),
                            inner=_inner(fb, first, inner_months, purge_days)))
        m = m + pd.DateOffset(months=1)
    return out


def folds_for(df: pd.DataFrame, first_test_month: str, last_test_month: str | None = None,
              date_col: str = DATE_COL, lockbox_start: str = LOCKBOX_START, **kw) -> list[Fold]:
    """monthly_folds over the dates ``df`` holds: guarded first (raises on any lockbox row), the last test month the
    last month held unless given."""
    info = lockbox_guard(df, lockbox_start, date_col)
    d = _days(df[date_col])
    last = last_test_month or info["last_date"][:7]
    return monthly_folds(first_test_month, last, d.min().strftime("%Y-%m-%d"), lockbox_start=lockbox_start, **kw)


def yearly_folds(years) -> list[Fold]:
    """M0's original scheme (us/model.py through au.model.walk_forward): fit before 1 Jan Y, test all of Y, no purge,
    no inner folds. For showing the reproduction's splits; the fit itself is au.model.walk_forward's."""
    return [Fold(str(y), f"{y}-01-01", f"{y}-01-01", f"{y}-12-31") for y in years]


def describe(folds: list[Fold], dates: pd.Series | None = None) -> list[dict]:
    """Each fold's dates, purged days and inner folds, and its row counts when ``dates`` is given."""
    out = []
    for f in folds:
        row = {"name": f.name, "fit_before": f.fit_before, "test": [f.test_from, f.test_to], "purged": f.purged(),
               "inner": [{"name": i.name, "fit_before": i.fit_before, "test": [i.test_from, i.test_to]}
                         for i in f.inner]}
        if dates is not None:
            row["fit_rows"], row["test_rows"] = int(f.fit_mask(dates).sum()), int(f.test_mask(dates).sum())
        out.append(row)
    return out

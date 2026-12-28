"""Real class: the company a horse has kept, re-rated on what those rivals have done since, against today's rivals'.

The last race's field strength less today's (closed_form's cf_*_field_l1) lined up with what our served price leaves
better than any served feature (24 Dec 2026): a horse dropping in REAL class starts shorter than we say. That reading is
weaker than it need be. Inside a race today's field is one number, so it is only the last race's field; that field is
rated as it stood on its own morning; and one race is read where the horse has met a dozen fields. A ratings compiler
re-rates a past race each time its runners run again, and asks what company today's RIVALS have kept.

A rating is two halves added up, and our price misses mostly the second:

    rating = the mean over its runs of (own: how far above its field it ran) + (company: how good that field was)

Nothing is fitted here. closed_form holds each horse's rating as at its last run. Every SNAP_DAYS from 1 January 2018
(_origin.py), on three of its metrics (c the capped margin, t the time figure, x the log share of the Betfair SP book),
those ratings are carried PASSES steps of closed_form's own rule over the races of the WINDOW days before the day (a race
weighted 2^(-age / HALF)), so that every run since, and every rival's, is read. The shrink is K = 1 run, not closed_form's
5: a field's mean is over many horses, whose noise cancels, and more only pulls it to nothing. A field, to one of its
runners, is the mean rating of its RIVALS, last time and today alike, so the same field met twice reads the same (one with
no reading yet is left out, not read as 0), in units of the spread between races; where no metric is named, of the mean of
the three. Flat and jumps are on one scale, as in closed_form. A row reads the horse's last LAST race days before its own, a
run weighted 2^(-age / HALF).

    cm_co_res  cm_co_clk  cm_co_mkt   the company it has kept, its past rivals' ratings now (on c, t, x), less the mean of
                                      the same over today's other runners
    cm_news       how far those fields have been re-rated since they met, less the mean of today's rivals'
    cm_field_co   the company today's field has kept, one value a race: all an unraced horse has
    cm_drop_l1    the last race's field, re-rated now, less today's: above zero, dropping in real class (NaN where no rival
                  of today's is rated)
    cm_trend      the last two races' company less that of the three before: up or down before today
    cm_held       the strongest field in YEAR days in which it finished in the front half, less today's
    cm_depth      how far the best two rivals stood above the mean of them all in its races, less the same of today's (three
                  rated rivals or more)
    cm_known      how much is known of the company: its rivals' weighted runs r, as r / (r + 5)
    cm_own_riv    the rating's other half (on c), less the mean of today's rivals'

Earlier days only. NaN for a horse with no run in the window, but in cm_field_co.
(comments.py, never served, also names its features cm_: no name is shared.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.blocks import time_figure as _tf
from model.blocks._origin import snapshots
from model.blocks.closed_form import _codes, capped_margin
from model.freshness_features import _Days, _col
from model.race_shape import day_index, race_key

METRICS = {"c": "res", "t": "clk", "x": "mkt"}
FEATURES = ["cm_co_res", "cm_co_clk", "cm_co_mkt", "cm_news", "cm_field_co", "cm_drop_l1", "cm_trend", "cm_held", "cm_depth",
            "cm_known", "cm_own_riv"]
POST_RACE: set[str] = set()
AFTER = ("closed_form",)
READS = sorted(set(_tf.READS) | {"number_of_runners", "bfsp"} | {f"cf_{m}_h" for m in METRICS})
SNAP_DAYS = 10
WINDOW = 3 * 365
HALF = 365.0
YEAR = 365
LAST = 12
PASSES = 3          # on real rows to 27 Mar 2026 cm_co_res is within r 0.995 of a full fit every 10 days (one every 30: 0.986)
K = 1.0
K_KNOWN = 5.0
LIMIT = 15.0
TEST_REACH = {"SNAP_DAYS": 3, "WINDOW": 60, "HALF": 30.0, "YEAR": 30}      # 3: see mm_ratings


def metrics(df: pd.DataFrame, race: np.ndarray) -> dict[str, np.ndarray]:
    """closed_form's c, t and x: each run's own reading (post-race; NaN without one)."""
    bsp = pd.to_numeric(_col(df, "bfsp"), errors="coerce").to_numpy(float)
    priced = np.isfinite(bsp) & (bsp > 1.0)
    inv = np.where(priced, 1.0 / np.where(priced, bsp, 1.0), 0.0)
    tot = np.bincount(race, weights=inv)[race]
    return {"c": capped_margin(df, LIMIT), "t": np.asarray(_tf.figures(df)["fig"], dtype=float),
            "x": np.log(np.where(priced, inv / np.where(tot > 0, tot, 1.0), np.nan))}


def above(v: np.ndarray, race: np.ndarray) -> np.ndarray:
    """How far above its field's mean each run was, x n / (n - 1); NaN without a reading, or with nobody else's."""
    f = np.isfinite(v)
    n = np.bincount(race, weights=f.astype(float))[race]
    mean = np.bincount(race, weights=np.where(f, v, 0.0))[race] / np.maximum(n, 1.0)
    return np.where(f & (n > 1), (v - mean) * n / np.maximum(n - 1.0, 1.0), np.nan)


def steps(theta, race, horse, own, w):
    """PASSES steps of closed_form.solve's rule from `theta` (a rating a horse code), undamped. race: contiguous codes;
    own: `above` of the metric; w: row weights. Returns (the ratings, the weight of the runs behind each)."""
    has = np.isfinite(own)
    r, h, own, w = race[has], horse[has], own[has], w[has]
    runs = np.bincount(h, weights=w, minlength=len(theta))
    rest = np.bincount(r)[r] - 1.0                                              # at least 1: `above` needs two readings
    for _ in range(PASSES):
        mine = theta[h]
        rivals = (np.bincount(r, weights=mine)[r] - mine) / rest
        theta = np.bincount(h, weights=w * (rivals + own), minlength=len(theta)) / (runs + K)
    return theta, runs


class _Races:
    """Rows that lie race by race. race: codes 0..; first: each race's first row."""

    def __init__(self, race: np.ndarray, first: np.ndarray):
        self.race, self.first = race, first

    def sums(self, v, f):
        """(the sum of v, the count) over each race's rows with f."""
        return np.add.reduceat(np.where(f, v, 0.0), self.first), np.add.reduceat(f.astype(float), self.first)

    def others(self, v, f, at):
        """The mean of v over the other runners with f of the race each row `at` is in; NaN where there is none."""
        s, n = self.sums(v, f)
        rest = n[self.race[at]] - f[at]
        return np.where(rest > 0, (s[self.race[at]] - np.where(f[at], v[at], 0.0)) / np.maximum(rest, 1.0), np.nan)

    def best(self, v):
        """Each race's three highest values of v, a column each (-inf where it has fewer)."""
        v, at, out = v.copy(), np.arange(len(v)), []
        for _ in range(3):
            out.append(np.maximum.reduceat(v, self.first))
            v[np.minimum.reduceat(np.where(v == out[-1][self.race], at, len(v) - 1), self.first)] = -np.inf   # one of equals
        return out


def _mean(w: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The weighted mean down the runs of those with a value; NaN with none."""
    f = np.isfinite(v)
    den = (w * f).sum(axis=0)
    return np.where(den > 0, (w * np.where(f, v, 0.0)).sum(axis=0) / np.where(den > 0, den, 1.0), np.nan)


def build(df: pd.DataFrame) -> pd.DataFrame:
    day, race = day_index(df), pd.factorize(race_key(df), sort=True)[0].astype(np.int64)
    horse = _codes(_col(df, "horse_name"))
    pos = pd.to_numeric(_col(df, "placing_numerical"), errors="coerce").to_numpy(float)
    n = pd.to_numeric(_col(df, "number_of_runners"), errors="coerce").to_numpy(float)
    after = metrics(df, race)                                                               # known after the race
    after["front"] = np.isfinite(pos) & (pos >= 1) & (n > 1) & (n - pos >= 0.5 * (n - 1))
    held = {m: pd.to_numeric(_col(df, f"cf_{m}_h"), errors="coerce").to_numpy(float) for m in METRICS}      # and before it
    # by day, race and horse, whatever order the rows came in: a race is a run of rows, a window a slice
    o = np.lexsort((horse, race, day))
    o = o[(horse[o] >= 0) & (day[o] >= 0)]
    cols = {c: np.full(len(df), np.nan) for c in FEATURES}
    if len(o):
        got = _company(day[o], race[o], horse[o], {k: v[o] for k, v in after.items()}, {k: v[o] for k, v in held.items()})
        for c in FEATURES:
            cols[c][o] = got[c]
    new = pd.DataFrame(cols, index=df.index)[FEATURES]
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)


def _company(day, race, horse, after, held) -> dict[str, np.ndarray]:
    rows, nh = np.arange(len(day)), int(horse.max()) + 1
    new = np.r_[True, (race[1:] != race[:-1]) | (day[1:] != day[:-1])]
    race, starts = np.cumsum(new) - 1, np.flatnonzero(new)
    after |= {m: above(after[m], race) for m in METRICS}                # among the rows kept: `steps` needs a rival for each
    H = _Days(horse, day)
    run = np.empty(len(H.u), dtype=np.int64)
    run[H.inv[::-1]] = rows[::-1]                                       # a horse twice on a day: its first race by race key
    out = {c: np.full(len(day), np.nan) for c in FEATURES}
    co_all, then = np.full(len(day), np.nan), np.full(len(day), np.nan)
    last, seen, ago = {m: np.zeros(nh) for m in METRICS}, 0, np.arange(1, LAST + 1)[:, None]
    for snap in snapshots(day, SNAP_DAYS):
        lo, hi, end = np.searchsorted(day, [snap - WINDOW, snap, snap + SNAP_DAYS])
        for m, v in held.items():                                       # closed_form's rating at each horse's last run
            ok = seen + np.flatnonzero(np.isfinite(v[seen:hi]))
            last[m][horse[ok]] = v[ok]                                  # in the order of the days: the last one stays
        seen = hi
        if hi == lo or end == hi:
            continue
        # the window's rows and the days ahead's; `card` the latter, `at` the runs behind each, the latest first
        past, h, r0 = slice(lo, hi), horse[lo:end], race[lo]
        R = _Races(race[lo:end] - r0, starts[r0:race[end - 1] + 1] - lo)
        n_past = race[hi - 1] - r0 + 1
        w = np.power(2.0, -(snap - day[past]) / HALF)
        card = np.arange(hi, end)
        at = run[np.where(H.pos[H.inv[card]] >= ago, H.inv[card] - ago, 0)]
        had = (H.pos[H.inv[card]] >= ago) & (at >= lo)
        at = np.where(had, at, lo)
        age = day[card] - day[at]
        wt = np.where(had, np.power(2.0, -age / HALF), 0.0)
        behind = lambda v, f: np.where(had, R.others(v, f, at - lo), np.nan)                  # noqa: E731

        total, count = np.zeros(end - lo), np.zeros(end - lo)
        for m, tag in METRICS.items():
            theta, runs = steps(last[m], R.race[:hi - lo], horse[past], after[m][past], w)
            v, f = theta[h], runs[h] > 0
            s, n = (x[:n_past] for x in R.sums(v, f))
            unit = float(np.std(s[n > 0] / n[n > 0])) if (n > 0).any() else 0.0
            if not unit > 1e-9:
                continue
            v = v / unit
            total, count = total + np.where(f, v, 0.0), count + f
            out[f"cm_co_{tag}"][card] = _mean(wt, behind(v, f))
            if m == "c":
                out["cm_own_riv"][card] = _mean(wt, np.where(had, after[m][at] / unit, np.nan))
        f = count > 0
        if not f.any():
            continue
        v = np.where(f, total / np.maximum(count, 1.0), -np.inf)
        co = behind(v, f)                                               # each past field, as rated now
        today = then[card] = R.others(v, f, card - lo)                  # and today's: its rivals too, never its own rating
        co_all[card] = _mean(wt, co)
        out["cm_news"][card] = _mean(wt, np.where(had, co - then[at], np.nan))
        out["cm_drop_l1"][card] = co[0] - today
        out["cm_trend"][card] = _mean(np.ones_like(co[:2]), co[:2]) - _mean(np.ones_like(co[2:5]), co[2:5])
        top = np.where((age <= YEAR) & after["front"][at] & np.isfinite(co), co, -np.inf).max(axis=0)
        out["cm_held"][card] = np.where(np.isfinite(top), top, np.nan) - today
        (a, b, c), rated = R.best(v), R.sums(v, f)[1]

        def depth(i):
            """The best two of the others less the mean of the others, where three or more are rated."""
            q, x = R.race[i], v[i]
            ok = rated[q] - f[i] >= 3
            a_, b_, c_ = (np.where(ok, z[q], 0.0) for z in (a, b, c))
            two = np.where(f[i] & (x >= a_), b_ + c_, np.where(f[i] & (x >= b_), a_ + c_, a_ + b_)) / 2.0
            return np.where(ok, two - R.others(v, f, i), np.nan)
        out["cm_depth"][card] = _mean(wt, np.where(had, depth(at - lo), np.nan)) - depth(card - lo)
        runs = np.bincount(horse[past], weights=w, minlength=nh)[h]
        out["cm_known"][card] = _mean(wt, behind(runs / (runs + K_KNOWN), np.ones(end - lo, bool)))
    whole = _Races(race, starts)
    for c in ("cm_co_res", "cm_co_clk", "cm_co_mkt", "cm_news", "cm_own_riv"):
        out[c] -= whole.others(out[c], np.isfinite(out[c]), rows)
    s, n = whole.sums(co_all, np.isfinite(co_all))
    out["cm_field_co"] = np.where(n > 0, s / np.maximum(n, 1.0), np.nan)[race]
    return out

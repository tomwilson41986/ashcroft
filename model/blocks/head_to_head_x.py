"""Head-to-head with expectancy: how a jockey (a trainer) has fared against each of today's rivals, beyond the price.

From the owner's reading of 12 Nov 2026: a rider's record against another rider in the races both rode in says
little until expectancy is added. With it: over the earlier races where jockeys A and B both rode, A finished ahead
of B so many times; the Betfair SPs said to expect so many; the difference is A's head-to-head wins above expectation
against B. A positive figure against most of today's rivals is a rider who beats the riders he is up against by more
than the market allows.

What the SPs say to expect is the market's own record, not the two prices as a match: p_A / (p_A + p_B) is the
chance A wins given that one of the two does, and it has the shorter price ahead too often. On the 141,867 runners of
the walk-forward to 27 Mar 2026 it says 0.71 where the shorter price finished ahead 0.63 of the time, and 0.87 where
it was 0.75, so a rider usually on the shorter price read below his worth by construction. Here the expectation is
the finished-ahead rate of EARLIER days, decayed as the records are, over the pairs whose price ratio stood where
this pair's does (steps of STEP in its log) with the shorter price in the same band (LEVELS): at one ratio a pair
headed by a 2.0 shot goes to it 0.04 more often than the ratio alone says, one headed by a 20.0 shot 0.01 to 0.02
less. p_A / (p_A + p_B) is the prior, worth PRIOR pairs, where there is little history.

Every pair of runners in every race is one meeting of two jockeys (and of two trainers; the same on both sides is
left out). For each directed pair the record over earlier days is decayed (half-life HALF days) and shrunk to zero
by K meetings; today's runner reads the mean of it over today's rivals.

    hx_jk  hx_tr          the mean head-to-head edge against today's rival jockeys (trainers), per meeting
    hx_jk_n  hx_tr_n      the mean number of earlier meetings behind it
    hx_jk_min  hx_tr_min  the worst of them: the one rival who has had the better of this rider (yard)
    hx_jk_raw             the same record without the price: finished ahead less a half (what expectancy removes)

A non-finisher is behind every finisher; two non-finishers, and a dead heat, are no result. Earlier days only.
The pairs (10 million on the history from 2018) are worked a block at a time, never all held at once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.freshness_features import _col
from model.race_shape import asof_decayed_mean, day_index, race_key

FEATURES = ["hx_jk", "hx_tr", "hx_jk_n", "hx_tr_n", "hx_jk_min", "hx_tr_min", "hx_jk_raw"]
POST_RACE: set[str] = set()
READS = ["raceid", "race_date", "race_time", "track", "horse_name", "trainer", "jockey_name", "placing_numerical", "bfsp"]
HALF = 3 * 365.0
K = 20.0
MAX_FIELD = 30
STEP, STEPS = 0.25, 21              # the log of the price ratio, the last step open: a pair 5.0 (148 to 1) or more apart
LEVELS = (3.0, 6.0, 12.0)           # the shorter price's bands
PRIOR = 50.0                        # pairs
BLOCK = 500_000                     # pairs held at once


def _codes(s: pd.Series) -> np.ndarray:
    t = s.fillna("").astype(str).str.strip().str.lower()
    return np.where(t.isin(["", "nan", "none"]).to_numpy(), -1, pd.factorize(t, sort=True)[0]).astype(np.int64)


def _pairs(race: np.ndarray, code: np.ndarray):
    """Every ordered pair (i, j), i != j, of rows in one race (fields over MAX_FIELD are left out), in blocks of about
    BLOCK pairs: all the pairs of one code's runners fall in one block, so its records are whole there, and a runner's
    pairs are together. code: per row (-1: no pairs)."""
    order = np.argsort(race, kind="stable")
    r = race[order]
    first = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
    size = np.diff(np.r_[first, len(r)])
    start, field = np.empty(len(r), dtype=np.int64), np.empty(len(r), dtype=np.int64)
    start[order], field[order] = np.repeat(first, size), np.repeat(size, size)      # by row: its race's place in order
    left = np.argsort(code, kind="stable")
    left = left[(code[left] >= 0) & (field[left] >= 2) & (field[left] <= MAX_FIELD)]
    if not len(left):
        return
    c, n = code[left], np.cumsum(field[left])
    ends = np.r_[np.flatnonzero(c[1:] != c[:-1]) + 1, len(c)]                       # where a code's runners end
    ends = ends[np.r_[np.diff(n[ends - 1] // BLOCK) > 0, True]]
    for lo, hi in zip(np.r_[0, ends[:-1]], ends):
        rows = left[lo:hi]
        k = field[rows]
        i = np.repeat(rows, k)
        j = order[np.repeat(start[rows] - (np.cumsum(k) - k), k) + np.arange(len(i))]
        yield i[i != j], j[i != j]


def _step(p, i, j):
    """Each pair's price cell: the step of its price ratio's log x the shorter price's band."""
    pi, pj = p[i], p[j]
    up = np.where(pi >= pj, pi, pj)
    with np.errstate(invalid="ignore"):
        s = np.minimum(np.floor(np.abs(np.log(pi) - np.log(pj)) / STEP), STEPS - 1)
    return np.where(np.isfinite(s), s, 0).astype(np.int64) * (len(LEVELS) + 1) + np.digitize(1.0 / up, LEVELS)


def _ahead(rank, i, j):
    """1 where i finished ahead of j, 0 behind, NaN with no result."""
    a, b = rank[i], rank[j]
    return np.where(a != b, (a < b).astype(float), np.nan)


def market_miss(race, day, p, rank):
    """(table, days): how much oftener than p_i / (p_i + p_j) the shorter price of a pair has finished ahead over
    earlier days, by price cell and the day read on; shrunk to 0 by PRIOR pairs."""
    days, at = np.unique(day, return_inverse=True)
    cells = STEPS * (len(LEVELS) + 1)
    s, c = np.zeros(cells * len(days)), np.zeros(cells * len(days))
    for i, j in _pairs(race, np.where(day >= 0, race, -1)):
        a = _ahead(rank, i, j)
        ok = (p[i] > p[j]) & np.isfinite(a)                                         # each pair once, the shorter first
        i, j, a = i[ok], j[ok], a[ok]
        cell = _step(p, i, j) * len(days) + at[i]
        s += np.bincount(cell, weights=a - p[i] / (p[i] + p[j]), minlength=len(s))
        c += np.bincount(cell, minlength=len(c))
    key, d = np.repeat(np.arange(cells), len(days)), np.tile(days, cells)
    ms, n = asof_decayed_mean(key, d, np.where(c > 0, s, np.nan), key, d, halflife_days=HALF)
    mc, _ = asof_decayed_mean(key, d, np.where(c > 0, c, np.nan), key, d, halflife_days=HALF)
    with np.errstate(invalid="ignore"):
        miss = np.where(n > 0, ms * n / (mc * n + PRIOR), 0.0)
    return miss.reshape(cells, len(days)), days


def build(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    day = day_index(df)
    race = pd.factorize(race_key(df), sort=True)[0].astype(np.int64)
    pos = pd.to_numeric(_col(df, "placing_numerical"), errors="coerce").to_numpy(float)
    bsp = pd.to_numeric(_col(df, "bfsp"), errors="coerce").to_numpy(float)
    p = np.where(np.isfinite(bsp) & (bsp > 1.0), 1.0 / np.where(bsp > 1.0, bsp, 1.0), np.nan)
    rank = np.where(np.isfinite(pos) & (pos >= 1), pos, np.inf)
    miss, days = market_miss(race, day, p, rank)
    at = np.searchsorted(days, day)
    cols = {c: np.full(n, np.nan) for c in FEATURES}
    for tag, code in (("jk", _codes(_col(df, "jockey_name"))), ("tr", _codes(_col(df, "trainer")))):
        width = int(code.max(initial=0)) + 1
        for i, j in _pairs(race, code):
            a, b = code[i], code[j]
            ok = (b >= 0) & (a != b)
            i, j, a, b = i[ok], j[ok], a[ok], b[ok]                                 # named on both sides, and two of them
            if not len(i):
                continue
            key, d, ahead = a * width + b, day[i], _ahead(rank, i, j)
            exp = p[i] / (p[i] + p[j]) + np.sign(p[i] - p[j]) * miss[_step(p, i, j), at[i]]
            first = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])                    # a runner's pairs are together
            row, rivals = i[first], np.diff(np.r_[first, len(i)])
            m, k = asof_decayed_mean(key, d, ahead - exp, key, d, halflife_days=HALF)
            edge = np.nan_to_num(m) * k / (k + K)
            cols[f"hx_{tag}"][row] = np.add.reduceat(edge, first) / rivals
            cols[f"hx_{tag}_n"][row] = np.add.reduceat(k, first) / rivals
            cols[f"hx_{tag}_min"][row] = np.minimum.reduceat(edge, first)
            if tag == "jk":
                m, k = asof_decayed_mean(key, d, ahead - 0.5, key, d, halflife_days=HALF)
                cols["hx_jk_raw"][row] = np.add.reduceat(np.nan_to_num(m) * k / (k + K), first) / rivals
    new = pd.DataFrame(cols, index=df.index)[FEATURES]
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

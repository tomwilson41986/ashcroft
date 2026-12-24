"""The miss memory: today's prices corrected by what our earlier prices got wrong. Research only (24 Dec 2026): nothing
in the live trader or the served model imports this.

    apply(prices_today, past_misses, coef, aliases=None) -> prices_today with mem_* columns and price_mem

A MISS is log(BSP / our price) less its race's mean over the runners that ran, so the price level drops out. Terms, each
a weighted mean of misses from days BEFORE the day priced, shrunk towards zero:

  own   the horse's own misses: exp(-days/120) x 0.8^(runs ago) x code x distance, shrunk by 3 runs. Code: same 1, turf
        and all-weather or hurdle and chase 0.6, any other change 0.2; distance: the shorter trip over the longer.
  riv   how the horses it met in its last 5 races have been missed SINCE those races (the race's weight as above x
        exp(-days since the rival's run/120), shrunk by 3 runs): the form of the race, read through our own errors.
  jky   the jockey's misses, exp(-days/120), shrunk by 30 rides.
  trn   the trainer's, the same. ltrk: horses whose last run was at the same track, same code, exp(-days/60), by 30 runs.
        Neither is in TERMS: each is read as an increment only.

A miss first has its race's mean expected correction added back (a horse missed by nothing in a field we expected to
close short was itself missed): solved in three passes, each reading earlier days only.

    new price = price x exp(shift - the race's mean shift), then the race's book put back to what it came in at.

The constants were set on the development folds (28 Dec 2024 to 27 Mar 2026, the 24 Dec 2026 review); the coefficients
come from ``refit`` on those folds. ``price`` is ALWAYS the price before this layer, or it would cancel itself.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

TAU, LAM, K_OWN, K_RIV, BACK = 120.0, 0.8, 3.0, 3.0, 5
K_CONN, TAU_TRACK, K_TRACK = 30.0, 60.0, 30.0
CODE_NEAR, CODE_FAR = 0.6, 0.2
MAX_AGE, PASSES = 460, 3
TERMS = ("own", "riv", "jky")
ALL_TERMS = ("own", "riv", "jky", "trn", "ltrk")
NEED = ["date", "race", "horse", "track", "race_type", "code", "dist", "price", "jockey", "trainer"]


def horse_key(name) -> str:
    """'1. Casts Tasha (IRE)' -> 'caststasha': the key betfair_prices.normalise_horse gives, so cards agree."""
    s = re.sub(r"^\d+\.\s*", "", str(name or "").lower().strip())
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\s*\([a-z]{2,3}\)\s*$", "", s))


def name_key(name) -> str:
    """A jockey's or trainer's name as letters only; '' when there is none."""
    s = str(name or "").lower()
    return "" if s in ("nan", "none") else re.sub(r"[^a-z]", "", s)


def _track_key(name) -> str:
    return re.sub(r"[^a-z]", "", re.sub(r"\(.*?\)", "", str(name or "").lower()))


def discipline(race_type: pd.Series, code: pd.Series) -> np.ndarray:
    """0 turf flat, 1 all-weather, 2 hurdle, 3 chase, 4 bumper."""
    t, c = race_type.fillna("").astype(str), code.fillna("").astype(str).str.lower()
    return np.select([t.str.contains("Chase"), t.str.contains("Hurdle"), t.str.contains("NH Flat"),
                      c.isin(["all weather", "aw"])], [3, 2, 4, 1], 0)


def _code_weight(a, b):
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    near = ((lo == 0) & (hi == 1)) | ((lo == 2) & (hi == 3))
    return np.where(lo == hi, 1.0, np.where(near, CODE_NEAR, CODE_FAR))


class _Book:
    """All runs in one frame with the index structures the terms need. y is the race-centred miss, NaN when unknown."""

    def __init__(self, df: pd.DataFrame):
        n = self.n = len(df)
        self.day = (pd.to_datetime(df["date"]) - pd.Timestamp("2020-01-01")).dt.days.to_numpy()
        self.t0 = int(self.day.max())
        self.race = pd.factorize(df["date"].astype(str) + "|" + df["race"].astype(str))[0]
        self.nr = np.bincount(self.race)
        self.h = pd.factorize(df["_h"])[0].astype(np.int64)
        self.disc = discipline(df["race_type"], df["code"])
        dist = np.log(pd.to_numeric(df["dist"], errors="coerce").clip(lower=1).to_numpy(float))
        self.hk = self.h * 100_000 + self.day
        self.o = np.argsort(self.hk, kind="stable")
        self.ks = self.hk[self.o]
        self.pos = np.empty(n, int)
        self.pos[self.o] = np.arange(n)
        # pairs: run i with each earlier-day run j of the same horse, the latest first
        start, end = np.searchsorted(self.ks, self.h * 100_000), np.searchsorted(self.ks, self.hk)
        cnt = end - start
        i = np.repeat(np.arange(n), cnt)
        ago = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        j = self.o[np.repeat(end, cnt) - 1 - ago]
        age = self.day[i] - self.day[j]
        ok = age <= MAX_AGE
        self.i, self.j, self.ago, age = i[ok], j[ok], ago[ok], age[ok]
        gap = np.abs(dist[self.i] - dist[self.j])
        self.w = np.exp(-age / TAU - np.where(np.isfinite(gap), gap, 0.0)) * LAM ** self.ago \
            * _code_weight(self.disc[self.i], self.disc[self.j])
        self.runs = np.bincount(self.i, minlength=n)
        last = self.ago == 0
        tr, ltr = pd.factorize(df["track"].map(_track_key))[0], np.full(n, -1)
        ltr[self.i[last]] = tr[self.j[last]]
        self.key = {"ltrk": ((ltr + 1).astype(np.int64) * 10 + self.disc, ltr >= 0, TAU_TRACK, K_TRACK)}
        for t, c in (("jky", "jockey"), ("trn", "trainer")):
            nm = df[c].map(name_key)
            self.key[t] = (pd.factorize(nm)[0].astype(np.int64), nm.ne("").to_numpy(), TAU, K_CONN)
        self.by_race = np.argsort(self.race, kind="stable")
        self.r0 = np.r_[0, np.cumsum(self.nr)]
        self.links()

    def links(self):
        """run i -> each rival r of its last BACK races, with r's runs after that race and before i's day as a span."""
        q = np.flatnonzero(self.ago < BACK)
        i, j = self.i[q], self.j[q]
        m = self.nr[self.race[j]]
        off = np.repeat(np.arange(len(q)), m)
        r = self.by_race[np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + self.r0[self.race[j]][off]]
        a, b = self.pos[r] + 1, np.searchsorted(self.ks, self.h[r] * 100_000 + self.day[i][off])
        ok = (self.h[r] != self.h[i][off]) & (b > a)
        self.li, self.la, self.lb = i[off][ok], a[ok], b[ok]
        self.lw = self.w[q][off][ok] * np.exp(-(self.day[self.li] - self.t0) / TAU)

    def key_mean(self, term, v, seen):
        """The decayed, shrunk mean miss of everything that shares this row's key, from earlier days; 0 with no key."""
        key, known, tau, k = self.key[term]
        o = np.lexsort((self.day, key))
        ks, d = key[o] * 100_000 + self.day[o], np.exp((self.day - self.t0) / tau) * seen
        c1, c0 = np.r_[0, np.cumsum((v * d)[o])], np.r_[0, np.cumsum(d[o])]
        a, b = np.searchsorted(ks, key * 100_000), np.searchsorted(ks, key * 100_000 + self.day)
        e = np.exp(-(self.day - self.t0) / tau)
        return np.where(known, (c1[b] - c1[a]) * e / ((c0[b] - c0[a]) * e + k), 0.0)

    def terms(self, v, seen, which=TERMS):
        """v: the adjusted miss (0 where unknown); seen: 1 where the miss is known."""
        n, w, out = self.n, self.w * seen[self.j], []
        for t in which:
            if t == "own":
                out.append(np.bincount(self.i, w * v[self.j], n) / (np.bincount(self.i, w, n) + K_OWN))
            elif t == "riv":
                d = np.exp((self.day - self.t0) / TAU) * seen
                c1, c0 = np.r_[0, np.cumsum((v * d)[self.o])], np.r_[0, np.cumsum(d[self.o])]
                out.append(np.bincount(self.li, self.lw * (c1[self.lb] - c1[self.la]), n)
                           / (np.bincount(self.li, self.lw * (c0[self.lb] - c0[self.la]), n) + K_RIV))
            else:
                out.append(self.key_mean(t, v, seen))
        return np.column_stack(out)

    def solve(self, miss, coef):
        """(terms, shift): the fixed point of adjusted miss = miss + race mean of the shift expected that day."""
        seen = np.isfinite(miss).astype(float)
        y, which, b, shift = np.where(seen > 0, miss, 0.0), tuple(coef), np.array(list(coef.values()), float), np.zeros(self.n)
        for _ in range(PASSES):
            # over the runners whose miss is known, the same set the miss was centred on
            m = np.bincount(self.race, shift * seen, len(self.nr)) / np.maximum(np.bincount(self.race, seen, len(self.nr)), 1)
            X = self.terms(y + m[self.race] * seen, seen, which)
            shift = X @ b
        return X, shift


def _clean(df: pd.DataFrame, past: bool, aliases: dict | None) -> pd.DataFrame:
    miss = [c for c in NEED + (["bsp"] if past else []) if c not in df.columns]
    if miss:
        raise ValueError(f"missing columns {miss}")
    x = df[NEED + (["bsp"] if past else [])].copy()
    x["date"] = pd.to_datetime(x["date"]).dt.strftime("%Y-%m-%d")
    x["price"] = pd.to_numeric(x["price"], errors="coerce")
    x["_h"] = x["horse"].map(horse_key)
    if aliases:
        x["_h"] = x["_h"].replace({horse_key(a): horse_key(b) for a, b in aliases.items()})
    if past:                                                  # a non-runner has no BSP and leaves no miss
        x["bsp"] = pd.to_numeric(x["bsp"], errors="coerce")
        x = x[(x["bsp"] > 1) & (x["price"] > 1) & (x["_h"] != "")]
        x = x.drop_duplicates(["date", "race", "_h"], keep="last")
        x = x[x.groupby(["date", "race"])["_h"].transform("size") > 1]
    return x


def _centred(x, race_keys):
    return x - x.groupby(race_keys).transform("mean")


def frame(past: pd.DataFrame, aliases=None):
    """(book, race-centred miss) of a history frame; rows in a fixed order, so the input's order does not matter."""
    p = _clean(past, True, aliases).sort_values(["date", "race", "_h"], kind="stable")
    miss = _centred(np.log(p["bsp"] / p["price"]), [p["date"], p["race"]])
    return p, _Book(p), miss.to_numpy(float)


def apply(prices_today: pd.DataFrame, past_misses: pd.DataFrame, coef: dict, aliases: dict | None = None) -> pd.DataFrame:
    """Today's rows, in their order, with a mem_<term> for each term of ``coef``, mem_runs (the horse's earlier runs in the
    record), mem_shift (the race-centred log correction) and price_mem. One date only; past rows on or after it are
    ignored. A race with any price missing keeps its prices."""
    t = _clean(prices_today, False, aliases)
    if t["date"].nunique() != 1:
        raise ValueError("prices_today must hold exactly one date")
    if t["_h"].eq("").any() or t.duplicated(["race", "_h"]).any():
        raise ValueError("a blank horse name or the same horse twice in a race on today's card")
    day = t["date"].iloc[0]
    p = _clean(past_misses, True, aliases)
    p = p[(p["date"] < day) & (p["date"] >= (pd.Timestamp(day) - pd.Timedelta(days=MAX_AGE)).strftime("%Y-%m-%d"))]
    p = p.sort_values(["date", "race", "_h"], kind="stable")
    miss = _centred(np.log(p["bsp"] / p["price"]), [p["date"], p["race"]]).to_numpy(float)
    out, n = prices_today.copy(), len(p)
    book = _Book(pd.concat([p, t.assign(bsp=np.nan)], ignore_index=True))
    X, shift = book.solve(np.r_[miss, np.full(len(t), np.nan)], coef)
    for c, name in enumerate(coef):
        out[f"mem_{name}"] = X[n:, c]
    out["mem_runs"] = book.runs[n:]
    race, s, px = t["race"].to_numpy(), pd.Series(shift[n:]), pd.Series(t["price"].to_numpy(float))
    s = s - s.groupby(race).transform("mean")
    ok = (px > 1).groupby(race).transform("all")
    new = px * np.exp(s)
    new *= (1 / new).groupby(race).transform("sum") / (1 / px).groupby(race).transform("sum")
    out["mem_shift"] = np.where(ok, s, 0.0)
    out["price_mem"] = np.where(ok, np.maximum(new, 1.01), px)
    return out


def safe_apply(prices_today, past_misses, **kw) -> pd.DataFrame:
    """apply, never stopping the predictions: on any failure the prices come back as they were, mem_status says why."""
    try:
        return apply(prices_today, past_misses, **kw).assign(mem_status="ok")
    except Exception as e:  # noqa: BLE001
        return prices_today.assign(price_mem=prices_today.get("price"), mem_shift=0.0, mem_status=f"not applied: {e}")


def backtest(past: pd.DataFrame, coef: dict) -> pd.Series:
    """The race-centred log correction of every row of a history, each from the days before its own (index = past's)."""
    p, book, miss = frame(past)
    s = pd.Series(book.solve(miss, coef)[1], index=p.index)
    return s - s.groupby([p["date"], p["race"]]).transform("mean")


def refit(past: pd.DataFrame, from_date: str, which=TERMS, rounds: int = 4, to_date: str = "9999") -> dict:
    """Least-squares coefficients of the race-centred miss on the race-centred terms, on runs from from_date (leave the
    earlier ones as warm-up)."""
    p, book, miss = frame(past[past["date"].astype(str).str[:10] < to_date])
    keep, coef = (p["date"] >= from_date).to_numpy(), {t: 0.6 for t in which}
    for _ in range(rounds):
        X, _s = book.solve(miss, coef)
        Z = X - np.column_stack([np.bincount(book.race, c) / book.nr for c in X.T])[book.race]
        b = np.linalg.lstsq(Z[keep], miss[keep], rcond=None)[0]
        coef = dict(zip(which, (float(v) for v in b)))
    return coef

"""The miss memory: today's prices corrected by what our earlier prices got wrong (24 Dec 2026; ledger miss-memory-1224,
memory-layer-1224, miss-memory-live-1224, memory-layer-live-1224).

Serving (``maybe_apply``, called by predict_bfsp_today.py after the blend and before the all-weather correction) is OFF
unless MISS_MEMORY_FILE names a coefficient file. With one, the price with the memory is written to its own column,
predicted_bfsp_memory, and predicted_bfsp is left as it was (the shadow); only with MISS_MEMORY_REPLACE=yes does it take
predicted_bfsp's place, the price before it kept in predicted_bfsp_pre_memory. Any failure leaves every price as it was.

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

import json
import logging
import os
import re
import sqlite3
import traceback

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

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


# ---------------------------------------------------------------------------------------------------------------
# serving
# ---------------------------------------------------------------------------------------------------------------

FILE_ENV, REPLACE_ENV = "MISS_MEMORY_FILE", "MISS_MEMORY_REPLACE"
#: the first day whose served prices are on S3 as the live record reads them (predictions/<day>.csv)
LIVE_FROM = "2026-10-01"
#: the share of the past days with a result whose predictions may be missing before the memory is not applied
UNREAD = 0.10
#: the price before this layer, newest name first: what the misses are measured against
PRICE_COLS = ("predicted_bfsp_pre_memory", "predicted_bfsp_pre_aw", "predicted_bfsp_before_retrained", "predicted_bfsp")
# (_before_retrained: from 16 Jan 2027 predicted_bfsp is the retrained price, pipeline/retrained.py, which this layer was never fitted on)
_CODE_TYPE = {"chase": "Chase", "hurdle": "Hurdle", "nhflat": "NH Flat"}


def _s3_reader(day: str) -> pd.DataFrame:
    from ultra_betting.data.s3 import read_csv
    return read_csv("predictions", day)


def _facts(df: pd.DataFrame, price, bsp=None) -> pd.DataFrame:
    """The input contract from rows in the results table's columns (race_results, or the card made to match it)."""
    from model.aw_member import code_of
    code = pd.Series(code_of(df), index=df.index).astype(str)
    said = df.get("race_code", pd.Series("", index=df.index)).fillna("").astype(str).str.lower().str.contains("weather")
    going = df.get("going_description", pd.Series("", index=df.index)).fillna("").astype(str).str.lower().str.contains("standard")
    code = code.mask(code.eq("flat") & (said | going), "aw")          # the results name the code; the card the going
    day = pd.to_datetime(df["race_date"]).dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({"date": day, "race": df["track"].astype(str).str.strip() + "|" + df["race_time"].astype(str).str.strip(),
                        "horse": df["horse_name"], "track": df["track"], "race_type": code.map(_CODE_TYPE).fillna(""), "code": code,
                        "dist": df.get("dist_furlongs", pd.Series(np.nan, index=df.index)), "price": price,
                        "jockey": df.get("jockey_name", pd.Series("", index=df.index)), "trainer": df.get("trainer", pd.Series("", index=df.index))},
                       index=df.index)
    return out if bsp is None else out.assign(bsp=bsp)


def live_history(day: str, db: str = "horse_racing.db", reader=None, first: str = LIVE_FROM) -> pd.DataFrame:
    """Every runner we priced on a day before ``day`` that ran: our price before this layer, from the day's own
    predictions file, with the BSP, the jockey and the race from race_results. A day with no file or no result yet is
    simply not there; a card shown again on a day with no racing (23 Dec 2026) finds no result and drops out."""
    reader = reader or _s3_reader
    start = max(first, (pd.Timestamp(day) - pd.Timedelta(days=MAX_AGE)).strftime("%Y-%m-%d"))
    con = sqlite3.connect(f"file:{os.path.abspath(db)}?mode=ro", uri=True)
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
        use = [c for c in ("race_date", "race_time", "track", "horse_name", "jockey_name", "trainer", "race_type", "race_code", "race_name", "surface_type",
                           "going_description", "dist_furlongs", "bfsp") if c in cols]
        res = pd.read_sql_query(f"SELECT {', '.join(use)} FROM race_results WHERE race_date >= ? AND race_date < ?", con, params=(start, day))
    finally:
        con.close()
    if res.empty:
        return pd.DataFrame(columns=NEED + ["bsp"])
    res["_day"], res["_h"] = res["race_date"].astype(str).str[:10], res["horse_name"].map(horse_key)
    res = res.drop_duplicates(["_day", "_h"], keep="last")
    got, days, unread = [], sorted(res["_day"].unique()), 0
    for d in days:
        p = reader(d)
        if p is None or p.empty or "runner_name" not in p.columns:
            unread += 1                                       # the reader makes every S3 error an empty file: a few are a weaker
            if unread > UNREAD * len(days):                   # memory, many are no memory, and a file that hangs takes minutes
                raise ValueError(f"{unread} of {len(days)} days' predictions not read (the last {d})")
            continue
        price = pd.Series(np.nan, index=p.index)
        for c in PRICE_COLS:
            if c in p.columns:
                price = price.fillna(pd.to_numeric(p[c], errors="coerce"))
        got.append(pd.DataFrame({"_day": d, "_h": p["runner_name"].map(horse_key), "_price": price}))
    if not got:
        return pd.DataFrame(columns=NEED + ["bsp"])
    j = res.merge(pd.concat(got, ignore_index=True).drop_duplicates(["_day", "_h"], keep="last"), on=["_day", "_h"], how="inner")
    return _facts(j, j["_price"], pd.to_numeric(j["bfsp"], errors="coerce"))


def aw_for(target_df: pd.DataFrame, prepared, file: str | None = None):
    """The all-weather correction that goes with the price just made (model/aw_member.prepare's tuple): the one refitted on
    the memory's price where the memory took the price's place ("aw_member_file" beside the coefficients), else the one given.
    So the two go on and off together, and a day the memory fails is corrected as it always was."""
    if prepared is None or "predicted_bfsp_pre_memory" not in target_df.columns:
        return prepared
    file = file if file is not None else os.environ.get(FILE_ENV)
    try:
        from pathlib import Path

        from model import aw_member
        with open(file) as f:
            path = Path(file).parent / json.load(f)["aw_member_file"]
        booster, meta = aw_member.load(path)
        return booster, meta, prepared[2], str(path)
    except Exception:  # noqa: BLE001 - the correction as it was is a small level off, never a reason not to serve
        log.warning(f"the all-weather correction refitted on the memory's price NOT loaded, the usual one used:\n{traceback.format_exc()}")
        return prepared


def maybe_apply(target_df: pd.DataFrame, db: str = "horse_racing.db", file: str | None = None, replace: bool | None = None,
                reader=None) -> pd.DataFrame:
    """The day's predictions with the memory's column added (and, with ``replace``, in place of predicted_bfsp), or
    unchanged when no file is named or anything fails."""
    file = file if file is not None else os.environ.get(FILE_ENV)
    if not file:
        return target_df
    replace = os.environ.get(REPLACE_ENV, "").strip().lower() == "yes" if replace is None else replace
    try:
        with open(file) as f:
            meta = json.load(f)
        coef = {t: float(meta["coef"][t]) for t in meta["coef"]}
        if not coef or not set(coef) <= set(ALL_TERMS):
            raise ValueError(f"coefficients for {sorted(coef)}, terms are {ALL_TERMS}")
        raw = pd.to_numeric(target_df["predicted_bfsp"], errors="coerce")
        t = _facts(target_df, raw)
        t["_h"] = t["horse"].map(horse_key)
        ok = t["_h"].ne("") & ~t.duplicated(["race", "_h"], keep=False)        # a doubled or blank name keeps its price
        day = t["date"].iloc[0]
        past = live_history(day, db, reader)
        if past.empty:
            raise ValueError("no earlier prices with a result")
        got = apply(t.loc[ok].drop(columns="_h"), past, coef)
        whole = ok.groupby(t["race"]).transform("all")                         # and so does the rest of its race
        new = raw.copy()
        new.loc[got.index] = got["price_mem"]
        new = new.where(whole, raw)
        priced = raw > 1                                                       # a runner alone in its race is priced 1.0 and stays so
        if not (np.isfinite(new[priced]).all() and (new[priced] > 1).all()):
            raise ValueError("a price that is not a price")
        move = np.log(new / raw)
        out = target_df.copy()
        out["predicted_bfsp_memory"] = new
        known = got["mem_runs"].gt(0)
        rides = t.loc[ok, "jockey"].map(name_key)
        log.info(f"miss memory ({meta.get('tag')}, {file}) {'SERVED' if replace else 'beside the served price (shadow)'}: {len(past):,} priced runs "
                 f"{past['date'].min()} to {past['date'].max()} on {past['date'].nunique()} days; {int(known.sum())} of {len(out)} runners seen before, "
                 f"jockeys seen before {rides.isin(set(past['jockey'].map(name_key))).mean():.2f}; |log move| median {move.abs().median():.3f}, "
                 f"largest {move.abs().max():.3f}")
        if replace:
            out["predicted_bfsp_pre_memory"] = raw
            out["predicted_bfsp"] = new
            if "predicted_win_prob_norm" in out.columns:
                p = 1.0 / new
                out["predicted_win_prob_norm"] = p / p.groupby(t["race"]).transform("sum")
        return out
    except Exception:  # noqa: BLE001 - never a reason not to serve
        log.warning(f"miss memory NOT applied (prices unchanged):\n{traceback.format_exc()}")
        return target_df

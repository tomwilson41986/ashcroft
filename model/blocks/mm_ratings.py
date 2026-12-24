"""Strengths by Hunter's MM model: who beat whom, credited for the opposition, refitted on earlier races only.

The owner, 12 Nov 2026: "what about Hunter's Min-Max? Discover how we could use this." The ratings so far (Elo, the
market rating, the connections rating) are filters: each race is read once, and an old field is never re-rated when
its horses run again. Hunter's model (2004, MM algorithms for generalised Bradley-Terry models) fits every strength at
once, so a race is credited for what its field went on to do. Here it is the Plackett-Luce form on the front of each
race: a race is a sequence of choices (the winner from the field, the second from the rest, ... to STAGES places),
each runner chosen with a chance in proportion to its strength.

Every SNAP_DAYS from 1 January 2018 (_origin.py) a fit is made on the races of the WINDOW days before the snapshot, a
race weighted by 2^(-age / HALF), each strength with a gamma prior worth PRIOR runs at 1; the rows of the days from the
snapshot to the next read that fit. So a row never sees its own day or a later one, its strengths are up to SNAP_DAYS
old, and a snapshot is a function of its window's races alone: where the history starts does not move it.

Three fits:
  horses        strength = the horse's
  connections   strength = the runner's share of the Betfair SP book x trainer x jockey x sire: what each adds
                beyond the price, fitted together (the exact form of crediting a jockey net of his trainers)
  the draw      strength = the BSP share x the stall's third of the field at this course, trip band and code (turf,
                all-weather, jumps), in races with stalls: the draw the price has not allowed for

A share of the book is a chance to WIN. The favourite beaten into the places is not second as often as its share of
what is left says (Harville's error): on the 141,867 runners of the walk-forward to 27 Mar 2026 the second, third and
fourth places go by the share to the power 0.77, 0.65 and 0.50, the win by 1.00. Read at power 1 throughout, a yard
with short-priced runners was marked down for its prices. So in the two price fits the whole strength at each later
place is raised to an exponent, fitted on the same earlier races before the multipliers are (Henery, Stern; the
discounted Harville form). On made-up races with a known trainer effect that gave the effect back best (correlation
0.67, the winner alone 0.56, power 1 throughout 0.58). On the real runners with yards drawn at random, whose effect is
nil, the strength's slope on the yard's mean log share fell from -0.21 to +0.02 (the winner alone -0.01).

    mmr_h  mmr_h_w            the horse's log strength (0 with no race in the window), and the weighted number of
                              choices behind it: each race counts once for every place, up to STAGES, it was still in
                              the running for
    mmr_share  mmr_lshare     its share of today's field's strengths (an unrated horse at the prior), and
                              log(runners x share)
    mmr_z  mmr_field          its log strength within the race, standardised; the field's mean log strength
    mmr_tr  mmr_jk  mmr_sire  the trainer's, jockey's and sire's log multipliers beyond the price (0 with none yet)
    mmr_conn  mmr_conn_z      their sum, and that standardised within the race
    mmr_draw                  today's stall third's log multiplier at this course, trip band and code
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.blocks._origin import snapshots
from model.freshness_features import _col
from model.race_shape import DIST_BANDS, bands, day_index, race_code, race_key

FEATURES = ["mmr_h", "mmr_h_w", "mmr_share", "mmr_lshare", "mmr_z", "mmr_field", "mmr_tr", "mmr_jk", "mmr_sire",
            "mmr_conn", "mmr_conn_z", "mmr_draw"]
POST_RACE: set[str] = set()
READS = ["raceid", "race_date", "race_time", "track", "horse_name", "trainer", "jockey_name", "stallion",
         "placing_numerical", "number_of_runners", "bfsp", "stall", "dist_furlongs", "race_type", "surface_type"]
STAGES = 4
SNAP_DAYS = 30
WINDOW = 3 * 365
HALF = 365.0
PRIOR = 3.0
STAGE_PRIOR = 20.0      # the pull of a later place's exponent to 1, in races' worth of evidence
TOL = 1e-4              # a fit stops once no log strength moves by more: the step after would be under 1e-6
TEST_REACH = {"SNAP_DAYS": 3, "WINDOW": 60, "HALF": 30.0}      # 3: the days the tests rewrite and cut at are snapshots


def _codes(s: pd.Series) -> np.ndarray:
    t = s.fillna("").astype(str).str.strip().str.lower()
    return np.where(t.isin(["", "nan", "none"]).to_numpy(), -1, pd.factorize(t, sort=True)[0]).astype(np.int64)


def _stages(race, pos):
    """The choices in the races (rows of one race together): each race's first row and each row's race, and for each
    place whether the race has that choice, which rows were still in the running for it and which row took it. A race
    has it when exactly one runner holds the place, it has every earlier one, and a rival remains."""
    first = np.flatnonzero(np.r_[True, race[1:] != race[:-1]])
    rows = np.diff(np.r_[first, len(race)])
    r = np.repeat(np.arange(len(first)), rows)
    at = np.where((pos >= 1) & (pos <= STAGES), pos, 0).astype(int)
    live, out = np.ones(len(first), dtype=bool), []
    for t in range(1, STAGES + 1):
        live = live & (np.add.reduceat((at == t).astype(float), first) == 1) & (rows > t)
        out.append((live, ((at == 0) | (at >= t)).astype(float), np.flatnonzero((at == t) & live[r])))
    return first, r, out


def _exponents(x, w, first, r, stages) -> list[float]:
    """The power of the share, from 0 to 2, that best says who took each later place, on these races (w: a weight per
    race); the win's is 1. One concave likelihood a place, by Newton's method."""
    lam = [1.0]
    for live, inrun, took in stages[1:]:
        a, ww = 1.0, w * live
        for _ in range(25):
            v = np.exp(a * x) * inrun
            tot = np.add.reduceat(v, first)
            vx = v * np.take(1.0 / np.where(tot > 0, tot, 1.0), r) * x
            mean = np.add.reduceat(vx, first)
            up = np.dot(w[r[took]], x[took]) - np.dot(ww, mean) - STAGE_PRIOR * (a - 1.0)
            step = up / (np.dot(ww, np.add.reduceat(vx * x, first) - mean * mean) + STAGE_PRIOR)
            was, a = a, min(max(a + step, 0.0), 2.0)                       # 0: the price says nothing of this place
            if abs(a - was) < 1e-9:
                break
        lam.append(a)
    return lam


def fit(race, pos, weight, entities, x=None):
    """The strengths that make the front of these races likeliest, under the gamma prior: the maximum Hunter's MM
    climbs to. One MM step to start, then Newton steps, each solved by conjugate gradients: four or five of them reach
    it to 1e-6, where 40 MM sweeps left a trainer and his stable jockey up to 0.04 short.

    race: codes, the rows of one race together; pos: finishing position (NaN: not placed); weight: per row, one value a
    race; entities: a list of code arrays (-1: none, strength 1); x: the log share of the book, and then the later
    places take their exponents. Returns one log-strength array an entity list (0 for a code not seen), the weighted
    number of choices behind each, and the exponents."""
    first, r, stages = _stages(race, pos)
    w = weight[first]
    lam = [1.0] * STAGES if x is None else _exponents(x, w, first, r, stages)
    x = np.zeros(len(race)) if x is None else x
    # one vector for every entity seen here; its last place is "none", held at 0. Numbered by who is seen, so a name
    # that is only in the rest of the frame changes nothing, not even the rounding
    seen, idx, size = [], [], 0
    for e in entities:
        s = np.zeros(max(int(e.max()) + 1, 1), dtype=bool)
        s[e[e >= 0]] = True
        seen.append(s)
        idx.append((np.cumsum(s) - 1 + size)[e])
        size += int(s.sum())
    idx = [np.where(e >= 0, i, size) for e, i in zip(entities, idx)]
    prior = np.r_[np.full(size, PRIOR), 0.0]

    def to_rows(q):
        z = np.take(q, idx[0])
        for i in idx[1:]:
            z = z + np.take(q, i)
        return z

    def to_ents(v):
        out = np.zeros(size + 1)
        for i in idx:
            out += np.bincount(i, weights=v, minlength=size + 1)
        out[size] = 0.0
        return out

    won, took_part = np.zeros(len(race)), np.zeros(len(race))
    for a, (live, inrun, took) in zip(lam, stages):
        won[took] += a * weight[took]
        took_part += np.take(live, r) * inrun * weight
    won = to_ents(won)

    def look(q):
        """At log strengths q: the log likelihood, its slope, and what its curvature is made of."""
        lg = x + to_rows(q)
        f, down, curve, own, p = np.dot(prior, q - np.exp(q)), 0.0, 0.0, 0.0, []
        for k, (a, (live, inrun, took)) in enumerate(zip(lam, stages)):
            if k == 0 or a != lam[k - 1]:
                strength = np.exp(a * lg)
            v = strength * inrun
            tot = np.where(live, np.add.reduceat(v, first), 1.0)
            f += a * np.dot(weight[took], lg[took]) - np.dot(w, np.log(tot))
            v = v * np.take(live / tot, r)                              # the chance of being the one chosen
            vw = v * weight
            down, curve, own = down + a * vw, curve + a * a * vw, own + a * a * vw * (1.0 - v)
            p.append((v, a * a * w))
        return f, won - to_ents(down) + prior * (1.0 - np.exp(q)), curve, to_ents(own) + prior * np.exp(q), p

    up = look(np.zeros(size + 1))[1]
    q = np.log1p(up / (won - up + PRIOR)) / len(entities)               # MM's own first step, shared out
    q[size] = 0.0
    f, up, curve, own, p = look(q)
    moved = 1.0
    for _ in range(50):
        own[size], pull = 1.0, prior * np.exp(q)
        step, left = np.zeros(size + 1), up.copy()                      # conjugate gradients for curvature x step = up
        y = left / own
        d, ry = y, np.dot(left, y)
        goal = min(0.1, moved) ** 2 * ry                                # solved more closely as the top nears
        for _ in range(200):
            if ry <= goal:
                break
            z = to_rows(d)
            hz = curve * z
            for v, aw in p:
                hz -= v * np.take(aw * np.add.reduceat(v * z, first), r)
            hd = to_ents(hz) + pull * d
            a = ry / np.dot(d, hd)
            step, left = step + a * d, left - a * hd
            y = left / own
            ry, was = np.dot(left, y), ry
            d = y + ry / was * d
        for _ in range(20):                                             # a step that overshoots the top is halved
            new = look(q + step)
            if new[0] >= f - 1e-9 * abs(f):
                break
            step = step / 2.0
        q = q + step
        f, up, curve, own, p = new
        moved = np.abs(step).max()
        if moved < TOL:
            break
    part = to_ents(took_part)
    gam, exposure, at = [], [], 0
    for s in seen:
        g, n, k = np.zeros(len(s)), np.zeros(len(s)), int(s.sum())
        g[s], n[s] = q[at:at + k], part[at:at + k]
        gam.append(g)
        exposure.append(n)
        at += k
    return gam, exposure, lam


def _read(values, code):
    """Each code's value: 0, the prior, for one the fit has not seen, wherever its name falls in the alphabet; NaN for
    no name."""
    known = (code >= 0) & (code < len(values))
    return np.where(known, values[np.where(known, code, 0)], np.where(code >= 0, 0.0, np.nan))


def build(df: pd.DataFrame) -> pd.DataFrame:
    race = pd.factorize(race_key(df), sort=True)[0].astype(np.int64)
    # each race's runners together and always in the same order, so the rows' order cannot reach a sum's last bit
    horse = _codes(_col(df, "horse_name"))
    order = np.lexsort((horse, race))
    race, horse, day = race[order], horse[order], day_index(df)[order]
    trainer, jockey, sire, course = (_codes(_col(df, c))[order] for c in ("trainer", "jockey_name", "stallion", "track"))
    pos, n, bsp, stall, dist = (pd.to_numeric(_col(df, c), errors="coerce").to_numpy(float)[order] for c in
                                ("placing_numerical", "number_of_runners", "bfsp", "stall", "dist_furlongs"))
    code = race_code(df).map({"flat": 0, "aw": 1}).fillna(2).to_numpy(np.int64)[order]      # turf, all-weather, jumps
    rs = pd.Series(race)
    priced = np.isfinite(bsp) & (bsp > 1.0)
    inv = pd.Series(np.where(priced, 1.0 / np.where(priced, bsp, 1.0), 0.0))
    tot = inv.groupby(rs).transform("sum").to_numpy()
    rows = rs.groupby(rs).transform("size").to_numpy(float)
    whole = pd.Series(priced).groupby(rs).transform("all").to_numpy()   # the price fits need every runner priced
    lshare = np.log(np.where(whole, inv.to_numpy() / np.where(tot > 0, tot, 1.0), 1.0))
    # the stalls run to the declared field: with non-runners the count of those that ran is short of them, so the
    # third is of the higher of the two, read the same way on the card
    stall = np.where(stall > 0, stall, np.nan)
    top = np.fmax(n, pd.Series(stall).groupby(rs).transform("max").to_numpy(float))
    trip = pd.Series(bands(dist, DIST_BANDS)).fillna(-1).to_numpy().astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        third = np.minimum(np.floor(3.0 * (stall - 1) / top), 2.0)
    drawn = np.isfinite(third) & (top > 2) & (course >= 0) & (trip >= 0)
    draw = np.where(drawn, ((course * 16 + trip) * 3 + code) * 3 + np.where(drawn, third, 0).astype(np.int64), -1)
    staged = pd.Series(drawn).groupby(rs).transform("all").to_numpy()

    out = {c: np.full(len(df), np.nan) for c in ("h", "h_w", "tr", "jk", "sire", "draw")}
    ok_day = day >= 0
    fitted = np.zeros(len(df), dtype=bool)                             # a snapshot covers the row
    if ok_day.any():
        for snap in snapshots(day, SNAP_DAYS):
            past = ok_day & (day < snap) & (day >= snap - WINDOW)
            te = np.flatnonzero(ok_day & (day >= snap) & (day < snap + SNAP_DAYS))
            if not past.any() or not len(te):
                continue
            fitted[te] = True
            for rows_in, names, x in ((past, {"h": horse}, None),
                                      (past & whole, {"tr": trainer, "jk": jockey, "sire": sire}, lshare),
                                      (past & whole & staged, {"draw": draw}, lshare)):
                i = np.flatnonzero(rows_in)
                if not len(i):
                    continue
                w = np.power(2.0, -(snap - day[i]) / HALF)
                g, part, _ = fit(race[i], pos[i], w, [c[i] for c in names.values()], None if x is None else x[i])
                for (name, c), v in zip(names.items(), g):
                    out[name][te] = _read(v, c[te])
                if x is None:
                    out["h_w"][te] = _read(part[0], horse[te])

    cols: dict[str, np.ndarray] = {"mmr_h": out["h"], "mmr_h_w": out["h_w"], "mmr_tr": out["tr"], "mmr_jk": out["jk"],
                                   "mmr_sire": out["sire"], "mmr_draw": out["draw"]}
    lg = pd.Series(np.where(np.isfinite(out["h"]), out["h"], np.where(fitted, 0.0, np.nan)))
    g = lg.groupby(rs)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        e = np.exp(lg - g.transform("max"))
        sh = (e / e.groupby(rs).transform("sum")).to_numpy(float)
        z = ((lg - g.transform("mean")) / g.transform("std")).where(g.transform("count") >= 3)
        cols["mmr_share"], cols["mmr_lshare"] = sh, np.log(rows * sh)
    cols["mmr_z"] = z.replace([np.inf, -np.inf], np.nan).to_numpy(float)
    cols["mmr_field"] = g.transform("mean").to_numpy(float)
    conn = pd.Series(np.nan_to_num(out["tr"]) + np.nan_to_num(out["jk"]) + np.nan_to_num(out["sire"])) \
        .where(np.isfinite(out["tr"]) | np.isfinite(out["jk"]) | np.isfinite(out["sire"]))
    gc = conn.groupby(rs)
    with np.errstate(invalid="ignore", divide="ignore"):
        zc = ((conn - gc.transform("mean")) / gc.transform("std")).where(gc.transform("count") >= 3)
    cols["mmr_conn"], cols["mmr_conn_z"] = conn.to_numpy(float), zc.replace([np.inf, -np.inf], np.nan).to_numpy(float)
    back = np.argsort(order)                                            # to the rows as they came
    new = pd.DataFrame({c: cols[c][back] for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

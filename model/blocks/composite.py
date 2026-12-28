"""Composites: one precision-weighted estimate a measure, one number a family, and the straight line through them.

The matrix holds the same few measures over many windows (career, last run, last 3, last 5, last 10, decayed) and the
trees must rebuild from them what a sum does in one step: average the noisy windows, trust a record by its length, take
off what the rivals hold, and add ability, trip, going, course, yard and freshness together. The served members have few
splits a feature (min_child_samples 500) and `extra_trees` tries one random cut a feature, so a sum of eight weak terms
is never drawn. This block does the adding, with weights fitted on earlier days only.

1. READINGS, one a run, from the run's own race (they feed later days only):
     lb   the race's mean pounds beaten less the horse's, over the usual spread for the field size (nbl_rating)
     pos  the normalised finishing position, 1 to 0
     fig  the time figure less the code's average, held to +-45 lb (time_figure)
     mv   log(runners x share of the Betfair SP book), races with 90% of runners priced
     cls  log(1 + prize) less its median for flat or jumps
   A run not finished reads as runners 80-90% down the field ran: lb NF_LB, pos NF_POS. A race with no finisher reads
   nothing (a card, a void race).

2. LEVEL, per measure m, per horse in today's pool (flat with all-weather, or jumps):
     w_j = rho^(runs back - 1) x 2^(-days/H)
     level_m = (sum w_j y_j + K prior_m) / (sum w_j + K)
     prior_m = the average reading of runs at this exposure (runs in the pool x has run in the other pool), pulled to
               the pool by 100 runs, plus the yard's difference from it, shrunk by K_YARD runs
   (rho, H, K) are the values whose level best sorts today's pounds beaten within the race (rank correlation) before
   FIT_UNTIL. K is the noise of one run over the spread between horses, so a horse with one run sits near its yard's and
   its stage's average, a debutant on it.

3. NEWS of a run: its centred reading less what the levels expected (a ridge on earlier folds), in result (lb) and in
   market (mv). From the news, each shrunk to 0:
     form    fast level (rho 0.5, H 60 days) less the level, K 1.5; and the mean recent news, H 90 days, K 2
     trip    (mean news at trips like today's less mean news at any trip) x n / (n + 2), n = sum w k, over the last 12
             runs, w = 2^(-days/365), k = exp(-(ln(trip then / trip now) / 0.15)^2 / 2)
     going   the same, k = exp(-(going then - going now)^2 / 2) on the engine's going scale, 0 across turf and sand
     course  the same, k = 1 at today's course, w = 2^(-days/90)
     conn    the yard's mean news (H 365 days, K 30) and the rider's beyond the yard's (K 50)
     fresh   the average news of horses at this many days off x exposure x pool (K 200)

4. WEIGHTS: ridge regressions by pool, on race-centred inputs, refitted every FOLD_DAYS on the TRAIN_DAYS before.
   Target M is the race-centred mv (where the market will put the horse), target R the race-centred lb. A family's
   feature is its terms x their M weights, each less the race's mean: already "how much shorter or longer, in log
   price, for this family, against today's field". The levels are fitted first and the rest on the news left over, so
   a family's sign is its own and not the leavings of a term beside it.

     cx_abil cx_mkt                                          the levels' line: results (lb, pos, fig, cls), the market
     cx_form cx_trip cx_going cx_course cx_conn cx_fresh     what each adds to it today
     cx_today     form + trip + going + course + fresh: today against the horse's level
     cx_idx       every term, and the plain sums w k e / (n + 2), fitted together on M; cx_gap less the best rival's; cx_lshare log(runners x softmax)
     cx_res       every term fitted together on R: spreads better than the field expected on results
     cx_lb cx_pos cx_mv   the levels themselves, not centred
     cx_n         the lb level's effective number of runs (how far it is the horse's own)

Not new: nb_, mr_, cf_, fr_, cr_ hold parts of this (reports/research_ledger.jsonl iter57, iter118, iter120, iter129).
What is new is the common shrinkage to stage and yard, the news net of it, and the fitted sum.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.blocks import nbl_rating as _nb
from model.blocks import time_figure as _tf
from model.feature_fixes import going_code
from model.freshness_features import _Days, _col
from model.race_shape import asof_decayed_mean, day_index, race_code, race_key

FAMILIES = ("abil", "mkt", "form", "trip", "going", "course", "conn", "fresh")
FEATURES = [f"cx_{f}" for f in FAMILIES] + ["cx_today", "cx_idx", "cx_gap", "cx_lshare", "cx_res", "cx_lb", "cx_pos",
                                            "cx_mv", "cx_n"]
POST_RACE: set[str] = set()
READS = sorted(set(_nb.READS) | set(_tf.READS) | {"bfsp", "trainer", "jockey_name", "days_since_lr"})

FIT_UNTIL = "2021-01-01"
MIN_FIT = 20000                 # runners before FIT_UNTIL needed to choose (rho, H, K); else the defaults
GRID_RHO, GRID_H, GRID_K = (0.5, 0.6, 0.7, 0.8, 0.9), (90.0, 180.0, 365.0, 1000.0), (1.0, 2.0, 4.0)
DEFAULT = (0.7, 180.0, 2.0)
MEASURES = ("lb", "pos", "fig", "mv", "cls")
NF_LB, NF_POS = -0.9, 0.15      # a run not finished, when too few races before FIT_UNTIL to read it off
FIG_CAP = 45.0
K_STAGE, K_YARD, K_JOCKEY, K_FRESH, K_FORM, K_COND = 100.0, 30.0, 50.0, 200.0, 1.5, 2.0
YARD_H, STAGE_H = 730.0, 1095.0
FORM_RHO, FORM_H = 0.5, 60.0
LAST = 12                       # runs back read for trip, going and course
TRIP_W, GOING_W, COND_H, COURSE_H = 0.15, 1.0, 365.0, 90.0
GAPS = (7, 14, 21, 30, 45, 60, 100, 200, 400)
FOLD_DAYS, TRAIN_DAYS, MIN_TRAIN, RIDGE = 182, 4 * 365, 20000, 50.0
TEST_REACH = {"FOLD_DAYS": 10, "MIN_TRAIN": 60, "RIDGE": 5.0}
_BITS = 20


def _codes(s: pd.Series) -> np.ndarray:
    t = s.fillna("").astype(str).str.strip().str.lower()
    return np.where(t.isin(["", "nan", "none"]).to_numpy(), -1, pd.factorize(t, sort=True)[0]).astype(np.int64)


def _num(df, c):
    return pd.to_numeric(_col(df, c), errors="coerce").to_numpy(dtype=float)


def _centre(v, race, n_race):
    """v less its race mean over the runners who have one; NaN stays NaN."""
    ok = np.isfinite(v)
    s = np.bincount(race, weights=np.where(ok, v, 0.0), minlength=n_race)
    c = np.bincount(race, weights=ok.astype(float), minlength=n_race)
    return v - (s / np.where(c > 0, c, 1.0))[race]


def readings(df: pd.DataFrame, race: np.ndarray, jumps: np.ndarray, early: np.ndarray) -> dict[str, np.ndarray]:
    """Each run's readings, from its own race (post-race)."""
    p = _nb.run_parts(df)
    rel_s = p["rel"] / _nb._s_of(p["n"], _nb.spread_by_field(p["rel"], p["n"], race, early))
    pos = _num(df, "placing_numerical")
    fin = np.isfinite(pos) & (pos > 0)
    n = p["n"]
    finishers = np.bincount(race, weights=fin.astype(float))[race]
    nf = ~fin & (finishers >= 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        nfp = np.where(fin & (n > 1), np.clip((n - pos) / (n - 1), 0.0, 1.0), np.nan)
    lb = rel_s.copy()
    for j in (False, True):
        at = early & fin & (jumps == j) & (nfp >= 0.1) & (nfp <= 0.2) & np.isfinite(rel_s)
        lb = np.where(nf & (jumps == j), float(np.mean(rel_s[at])) if at.sum() >= 500 else NF_LB, lb)
    if not np.isfinite(rel_s).any():
        lb = np.full(len(df), np.nan)
    cls = p["prize"].copy()
    for j in (False, True):
        k = jumps == j
        ref = cls[k & early] if np.isfinite(cls[k & early]).any() else cls[k]
        if np.isfinite(ref).any():
            cls = np.where(k, cls - np.nanmedian(ref), cls)
    bsp = _num(df, "bfsp")
    ok = np.isfinite(bsp) & (bsp > 1.0)
    inv = np.where(ok, 1.0 / np.where(ok, bsp, 1.0), 0.0)
    rows = np.bincount(race).astype(float)[race]
    tot, priced = np.bincount(race, weights=inv)[race], np.bincount(race, weights=ok.astype(float))[race]
    with np.errstate(invalid="ignore", divide="ignore"):
        mv = np.where(ok & (priced >= 2) & (priced >= 0.9 * rows), np.log(rows * inv / np.where(tot > 0, tot, 1.0)),
                      np.nan)
    day, code = day_index(df), pd.factorize(race_code(df), sort=True)[0].astype(np.int64)
    fig = np.asarray(_tf.figures(df)["fig"], dtype=float)
    base, held = asof_decayed_mean(code, day, fig, code, day, halflife_days=STAGE_H)
    fig = np.where(held >= 20, np.clip(fig - base, -FIG_CAP, FIG_CAP), np.nan)
    return {"lb": lb, "pos": np.where(nf, NF_POS, nfp), "fig": fig, "mv": mv, "cls": cls}


class _State:
    """Decayed sums of a key's readings, read on any later day: weight rho^(runs back - 1) x 2^(-days/H)."""

    def __init__(self, key: np.ndarray, day: np.ndarray):
        self.H = _Days(key, day)
        self.code = np.where(self.H.valid, (self.H.key << _BITS) | np.maximum(self.H.day, 0), -1)
        self.new = np.r_[True, self.H.key[1:] != self.H.key[:-1]]
        self.gap = np.where(self.new, 0, np.r_[0, np.diff(self.H.day)]).astype(float)

    def at(self, qkey, qday):
        q = np.where((qkey >= 0) & (qday >= 0), (qkey << _BITS) | np.maximum(qday, 0), 0)
        p = np.searchsorted(self.code, q, side="left") - 1
        p0 = np.clip(p, 0, None)
        ok = (p >= 0) & (qkey >= 0) & (qday >= 0) & self.H.valid[p0] & (self.H.key[p0] == qkey)
        return p0, ok, np.where(ok, qday - self.H.day[p0], 0).astype(float)

    def sums(self, v_block, rho, half, where):
        p0, ok, back = where
        f = np.isfinite(v_block) & self.H.valid
        step = np.where(self.new, 0.0, np.log(rho) - self.gap / half * np.log(2.0))
        c = pd.Series(step).groupby(self.H.key).cumsum().to_numpy()
        up, dn = np.exp(-c), np.exp(c)
        k = pd.Series(self.H.key)
        s = dn * pd.Series(np.where(f, up * np.where(f, v_block, 0.0), 0.0)).groupby(k).cumsum().to_numpy()
        n = dn * pd.Series(np.where(f, up, 0.0)).groupby(k).cumsum().to_numpy()
        fade = np.exp2(-back / half)
        return np.where(ok, s[p0] * fade, 0.0), np.where(ok, n[p0] * fade, 0.0)


def _rank_score(est, y_rank, race, n_race):
    """Spearman's correlation of the race-centred estimate with a race-centred outcome already ranked."""
    a = _centre(est, race, n_race)
    ok = np.isfinite(a)
    return float(pd.Series(a[ok]).rank().corr(pd.Series(y_rank[ok]))) if ok.sum() > 100 else np.nan


def _ridge_folds(X, y, day, pool):
    """Walk-forward weights: for each fold of FOLD_DAYS and pool, a ridge (inputs scaled by their training spread, no
    intercept: everything is race-centred) on the TRAIN_DAYS before it. X * weights, NaN before the first fit."""
    out = np.full(X.shape, np.nan)
    live = day >= 0
    if not live.any():
        return out
    d0, d1 = int(day[live].min()), int(day[live].max())
    for start in range(d0 + FOLD_DAYS, d1 + 1, FOLD_DAYS):
        past, now = live & (day < start) & (day >= start - TRAIN_DAYS) & np.isfinite(y), live & (day >= start) \
            & (day < start + FOLD_DAYS)
        for g in (0, 1):
            tr, te = past & (pool == g), now & (pool == g)
            if tr.sum() < MIN_TRAIN or not te.any():
                continue
            A, b = X[tr], y[tr]
            sd = np.sqrt((A * A).mean(axis=0))
            sd = np.where(sd > 1e-9, sd, np.inf)
            Z = A / sd
            w = np.linalg.solve(Z.T @ Z + RIDGE * np.eye(Z.shape[1]), Z.T @ b) / sd
            out[te] = X[te] * w
    return out


def _parts(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Every feature, on a frame already in (day, race, horse) order."""
    n_rows = len(df)
    day = day_index(df)
    race = pd.factorize(race_key(df), sort=True)[0].astype(np.int64)
    n_race = int(race.max()) + 1 if n_rows else 0
    jumps = race_code(df).isin(["hurdle", "chase", "nhflat"]).to_numpy()
    pool = jumps.astype(np.int64)
    early = (pd.to_datetime(df["race_date"], errors="coerce") < pd.Timestamp(FIT_UNTIL)).to_numpy()
    R = readings(df, race, jumps, early)
    horse = _codes(df["horse_name"])
    yard, rider = _codes(_col(df, "trainer")), _codes(_col(df, "jockey_name"))
    key = np.where(horse >= 0, horse * 2 + pool, -1)
    S = _State(key, day)
    own = S.at(key, day)
    H = S.H
    runs = np.where(key >= 0, H.pos[H.inv], 0).astype(np.int64)                       # earlier days in today's pool
    other = S.at(np.where(horse >= 0, horse * 2 + 1 - pool, -1), day)[1]
    stage = np.digitize(runs, (1, 2, 4, 7)) + 5 * other.astype(np.int64) + 10 * pool

    # ---- 2. levels
    fit = np.flatnonzero(early & (day >= 0) & np.isfinite(R["lb"]))
    choose = len(fit) >= MIN_FIT
    y_fit = pd.Series(_centre(R["lb"][fit], race[fit], n_race)).rank().to_numpy() if choose else None
    level, eff, prior, blocks = {}, {}, {}, {}
    for m in MEASURES:
        v = R[m]
        all_, _ = asof_decayed_mean(pool, day, v, pool, day, STAGE_H)
        cell, nc = asof_decayed_mean(stage, day, v, stage, day, STAGE_H)
        base = (np.nan_to_num(cell) * nc + K_STAGE * all_) / (nc + K_STAGE)
        ydev, ny = asof_decayed_mean(yard, day, v - base, yard, day, YARD_H)
        prior[m] = base + np.where(ny > 0, np.nan_to_num(ydev) * ny / (ny + K_YARD), 0.0)
        blocks[m] = H.per_block(v, how="max")
        best = None
        for rho in GRID_RHO if choose else (DEFAULT[0],):
            for half in GRID_H if choose else (DEFAULT[1],):
                s, w = S.sums(blocks[m], rho, half, own)
                for k in GRID_K if choose else (DEFAULT[2],):
                    est = (s + k * prior[m]) / (w + k)
                    score = _rank_score(est[fit], y_fit, race[fit], n_race) if choose else 0.0
                    if np.isfinite(score) and (best is None or score > best[0] + 1e-9):
                        best = (score, est, w, (rho, half, k))
        if best is None:                                                                # a measure the frame lacks
            best = (0.0, np.full(n_rows, np.nan), np.zeros(n_rows), DEFAULT)
        level[m], eff[m] = best[1], best[2]

    def centred(v):
        return np.nan_to_num(_centre(v, race, n_race))

    y_r, y_m = _centre(R["lb"], race, n_race), _centre(R["mv"], race, n_race)
    L = np.column_stack([centred(level[m]) for m in MEASURES])

    # ---- 3. news of each run beyond its levels (before the first fit: beyond its own level alone)
    news, by_level = {}, {}
    for t, y, m in (("r", y_r, "lb"), ("m", y_m, "mv")):
        by_level[t] = _ridge_folds(L, y, day, pool)
        exp = by_level[t].sum(axis=1)
        news[t] = y - np.where(np.isfinite(exp), exp, centred(level[m]))
    dist, going = _num(df, "dist_furlongs"), _col(df, "going_description")
    with np.errstate(invalid="ignore", divide="ignore"):
        ltrip = np.where(dist > 0, np.log(np.where(dist > 0, dist, 1.0)), np.nan)
    u = {g: going_code(g) for g in going.dropna().unique()}
    gnow = going.map(u).to_numpy(dtype=float) + 100.0 * (race_code(df) == "aw").to_numpy()   # sand apart from turf
    course = _codes(_col(df, "track"))
    fam = {f: [] for f in FAMILIES[2:]}
    plain = []                                              # the plain news sums, for the lines fitted whole only
    b_of, idx = H.inv, np.arange(len(H.u))
    bt, bg, bc = (H.per_block(x, how="max") for x in (ltrip, gnow, course.astype(float)))
    for t, m in (("r", "lb"), ("m", "mv")):
        e = H.per_block(news[t], how="max")
        s, w = S.sums(blocks[m], FORM_RHO, FORM_H, own)
        fam["form"].append(centred((s + K_FORM * level[m]) / (w + K_FORM) - level[m]))
        top = {c: np.zeros(n_rows) for c in ("trip", "going", "course")}
        bot, any_top, any_bot = ({c: np.zeros(n_rows) for c in top} for _ in range(3))
        for j in range(1, LAST + 1):
            i = b_of - j
            i0 = np.clip(i, 0, None)
            ok = (key >= 0) & (runs >= j) & np.isfinite(e[i0])
            if not ok.any():
                continue
            back = np.where(ok, day - H.day[i0], 0).astype(float)
            with np.errstate(invalid="ignore"):
                kern = {"trip": np.exp(-0.5 * ((bt[i0] - ltrip) / TRIP_W) ** 2),
                        "going": np.where(np.abs(bg[i0] - gnow) < 50, np.exp(-0.5 * ((bg[i0] - gnow) / GOING_W) ** 2), 0.0),
                        "course": ((bc[i0] == course) & (course >= 0)).astype(float)}
            for c, k in kern.items():
                w = np.where(ok, np.exp2(-back / (COURSE_H if c == "course" else COND_H)), 0.0)
                kw = np.where(np.isfinite(k), w * np.nan_to_num(k), 0.0)
                x = np.where(ok, e[i0], 0.0)
                top[c] += kw * x
                bot[c] += kw
                any_top[c] += w * x
                any_bot[c] += w
        fam["form"].append(centred(any_top["course"] / (any_bot["course"] + K_COND)))
        for c in top:
            plain.append(centred(top[c] / (bot[c] + K_COND)))
            some = bot[c] > 1e-6
            here = np.where(some, top[c] / np.where(some, bot[c], 1.0), 0.0)
            away = np.where(some, any_top[c] / np.where(some, any_bot[c], 1.0), 0.0)
            fam[c].append(centred((here - away) * bot[c] / (bot[c] + K_COND)))
        ty, ny = asof_decayed_mean(yard, day, news[t], yard, day, 365.0)
        ty = np.nan_to_num(ty) * ny / (ny + K_YARD)
        tj, nj = asof_decayed_mean(rider, day, news[t] - ty, rider, day, 365.0)
        fam["conn"] += [centred(ty), centred(np.nan_to_num(tj) * nj / (nj + K_JOCKEY))]
        gap = _num(df, "days_since_lr")
        held = np.where(own[1], own[2], np.nan)
        gap = np.where(np.isfinite(gap) & (gap > 0), gap, held)
        cell = np.where(np.isfinite(gap), 1 + np.digitize(np.nan_to_num(gap), GAPS, right=True), 0) * 100 + stage
        tf, nf = asof_decayed_mean(cell, day, news[t], cell, day, STAGE_H)
        fam["fresh"].append(centred(np.nan_to_num(tf) * nf / (nf + K_FRESH)))

    # ---- 4. the fitted sum
    today = [f for f in FAMILIES if f not in ("abil", "mkt")]
    names = [f for f in today for _ in fam[f]]
    P = np.column_stack([c for f in today for c in fam[f]])
    X = np.column_stack([L, P, *plain])
    CM, CR = _ridge_folds(X, y_m, day, pool), _ridge_folds(X, y_r, day, pool)
    # the families: the levels' own line first, then what today adds to it (fitted on the market's news)
    CP = _ridge_folds(P, news["m"], day, pool)
    i_mv = MEASURES.index("mv")
    col = {"cx_mkt": by_level["m"][:, i_mv], "cx_abil": np.delete(by_level["m"], i_mv, axis=1).sum(axis=1)}
    col.update({f"cx_{f}": CP[:, [i for i, g in enumerate(names) if g == f]].sum(axis=1) for f in today})
    col["cx_today"] = sum(col[f"cx_{f}"] for f in ("form", "trip", "going", "course", "fresh"))
    z = CM.sum(axis=1)
    col["cx_idx"], col["cx_res"] = z, CR.sum(axis=1)
    zz = pd.Series(np.where(np.isfinite(z), z, -np.inf))
    g = zz.groupby(race)
    top1 = g.transform("max").to_numpy()
    ties = pd.Series(zz.to_numpy() == top1).groupby(race).transform("sum").to_numpy()
    top2 = zz.where(zz.to_numpy() < top1, -np.inf).groupby(race).transform("max").to_numpy()
    rival = np.where((zz.to_numpy() == top1) & (ties < 2), top2, top1)
    with np.errstate(invalid="ignore", divide="ignore"):
        col["cx_gap"] = np.where(np.isfinite(z) & np.isfinite(rival), z - rival, np.nan)
        x = np.where(np.isfinite(z), np.exp(z - top1), 0.0)
        tot = np.bincount(race, weights=x, minlength=n_race)[race]
        size = np.bincount(race, minlength=n_race).astype(float)[race]
        col["cx_lshare"] = np.where(np.isfinite(z) & (x > 0), np.log(size * x / tot), np.nan)
    col["cx_lb"], col["cx_pos"], col["cx_mv"], col["cx_n"] = level["lb"], level["pos"], level["mv"], eff["lb"]
    return col


def build(df: pd.DataFrame) -> pd.DataFrame:
    order = np.lexsort((_codes(df["horse_name"]), pd.factorize(race_key(df), sort=True)[0], day_index(df)))
    col = _parts(df.iloc[order].reset_index(drop=True))
    back = np.empty(len(df), dtype=np.int64)
    back[order] = np.arange(len(df))
    new = pd.DataFrame({c: np.asarray(col[c], dtype=float)[back] for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

"""The chance of leading early, learned: a first-stage model of who leads, on every code.

The owner, 9 Dec 2026 ("still use chance of leading as a model feature"; "test it in the main model across all race
types"). aw-pace-1207 built a better forecast of who leads early on the all-weather (research/aw_pace.py; PASSED) but
as an input to the all-weather member it moved nothing (aw-member-pace-1207). This block learns the same thing on
every code (flat, all-weather, hurdle, chase, bumper) for the main price model.

The target: led early, the run's own early position (the engine's rs_epf, 0 = led) at 0. Post-race, never an input.
The inputs, every one from earlier days or the card:

    the horse          share of runs led and the mean early position, decayed by runs (half-lives 2 and 6); its
                       last run's; its share led at today's course and in today's code
    the connections    the trainer's and the jockey's share of runners led (half-life 365 days), and the jockey's at
                       today's course
    pace_v2            its windows, course and trip readings, projection and race readings (p2_), served already
    the race           runners, the stall as a share of the field, trip, code, the horse's rank in the race by its
                       led share, the best of the rivals' led shares and how many rivals lead 30% of their runs

A LightGBM classifier (and an l2 regression of the early position on the same inputs) refitted every FOLD_DAYS on the
runs of the TRAIN_DAYS before the fold only, forecasting the fold's runs, as model/blocks/expected_time.py does; the
rows are fitted in (day, race, horse) order so the frame's own order cannot move a forecast.

    lc_p        the raw chance of leading
    lc_q        lc_p normalised within the race (the race's chances sum to one)
    lc_rank     its rank in the race by lc_q (1 the likeliest leader)
    lc_rival    the best of the rivals' lc_q
    lc_gap      lc_q less lc_rival (a clear leader is well above zero)
    lc_e        the forecast early position (0 led .. 1 last)
    lc_e_rank   its rank in the race by lc_e (1 the most forward)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.blocks import pace_v2 as _p2
from model.freshness_features import _col
from model.race_shape import asof_decayed_mean, day_index, horse_decayed_prior, race_code, race_key

FEATURES = ["lc_p", "lc_q", "lc_rank", "lc_rival", "lc_gap", "lc_e", "lc_e_rank"]
ENGINE = ("race_shape",)
AFTER = ("pace_v2",)
P2_IN = [c for c in _p2.FEATURES if not c.startswith("p2_ae_")]
READS = sorted(set(_p2.READS) | {"stall", "number_of_runners", "race_type", "surface_type"} | set(P2_IN))
FOLD_DAYS = 365
TRAIN_DAYS = 4 * 365
MIN_TRAIN = 20000
N_TREES = 300
MIN_CHILD = 200
#: the 60-day synthetic history of tests/test_feature_blocks.py: folds of 10 days on the 20 before, a small fit
TEST_REACH = {"FOLD_DAYS": 10, "TRAIN_DAYS": 20, "MIN_TRAIN": 50, "MIN_CHILD": 5}


def _name_codes(s: pd.Series) -> np.ndarray:
    t = s.fillna("").astype(str).str.strip().str.lower()
    return np.where(t.isin(["", "nan", "none"]).to_numpy(), -1, pd.factorize(t, sort=True)[0]).astype(np.int64)


def _key(*parts) -> np.ndarray:
    a = np.vstack([np.asarray(p, dtype=np.int64) for p in parts]).T
    bad = (a < 0).any(axis=1)
    k = pd.factorize(pd.Series(map(tuple, a)), sort=True)[0].astype(np.int64)
    return np.where(bad, -1, k)


def inputs(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    day = day_index(df)
    epf = pd.to_numeric(_col(df, "rs_epf"), errors="coerce").to_numpy(float)
    led = np.where(np.isfinite(epf), (epf <= 1e-9).astype(float), np.nan)
    horse = _name_codes(_col(df, "horse_name"))
    course = _name_codes(_col(df, "track"))
    code = pd.factorize(race_code(df), sort=True)[0].astype(np.int64)
    X: dict[str, np.ndarray] = {}

    names = np.where(horse >= 0, _col(df, "horse_name").fillna("").astype(str).str.lower(), "")
    for hl in (2.0, 6.0):
        s, c, _ = horse_decayed_prior(names, day, {"led": led, "epf": epf}, halflife_runs=hl)
        with np.errstate(invalid="ignore", divide="ignore"):
            X[f"h_led_{int(hl)}"] = np.where((horse >= 0) & (c["led"] > 0), s["led"] / c["led"], np.nan)
            X[f"h_epf_{int(hl)}"] = np.where((horse >= 0) & (c["epf"] > 0), s["epf"] / c["epf"], np.nan)
        X[f"h_n_{int(hl)}"] = np.where(horse >= 0, c["led"], np.nan)
    for tag, key, half in (("h_trk", _key(horse, course), np.inf), ("h_code", _key(horse, code), np.inf),
                           ("t", _name_codes(_col(df, "trainer")), 365.0),
                           ("j", _name_codes(_col(df, "jockey_name")), 365.0),
                           ("j_trk", _key(_name_codes(_col(df, "jockey_name")), course), 730.0)):
        m, n = asof_decayed_mean(key, day, led, key, day, halflife_days=half)
        X[f"{tag}_led"], X[f"{tag}_n"] = m, n
    for c in P2_IN:
        X[c] = pd.to_numeric(_col(df, c), errors="coerce").to_numpy(float)

    rk = pd.Series(pd.factorize(race_key(df), sort=True)[0], index=df.index)
    n = pd.to_numeric(_col(df, "number_of_runners"), errors="coerce").to_numpy(float)
    stall = pd.to_numeric(_col(df, "stall"), errors="coerce").to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        X["stall_pct"] = np.where((stall > 0) & (n > 1), (stall - 1) / (n - 1), np.nan)
    X["runners"] = n
    X["dist"] = pd.to_numeric(_col(df, "dist_furlongs"), errors="coerce").to_numpy(float)
    X["code"] = code.astype(float)
    l6 = pd.Series(X["h_led_6"], index=df.index)
    g = l6.groupby(rk)
    X["rank_led6"] = g.rank(ascending=False, method="min").to_numpy(float)
    top = g.transform("max")
    second = l6.where(l6 < top).groupby(rk).transform("max")
    ties = (l6 == top).groupby(rk).transform("sum")
    X["rival_best_led6"] = np.where((l6 == top) & (ties < 2), second, top)
    lead30 = (l6 >= 0.3).astype(float)
    X["rivals_leading"] = (lead30.groupby(rk).transform("sum") - lead30).to_numpy(float)
    return pd.DataFrame(X, index=df.index), led, epf, day


def _fit(A, y, day, order, objective):
    import lightgbm as lgb

    pred = np.full(len(A), np.nan)
    ok = day >= 0
    if not ok.any():
        return pred
    d0, d1 = int(day[ok].min()), int(day[ok].max())
    for start in range(d0 + FOLD_DAYS, d1 + 1, FOLD_DAYS):
        tr = ok & (day < start) & (day >= start - TRAIN_DAYS) & np.isfinite(y)
        te = ok & (day >= start) & (day < start + FOLD_DAYS)
        if tr.sum() < MIN_TRAIN or not te.any():
            continue
        kw = dict(n_estimators=N_TREES, learning_rate=0.05, num_leaves=31, min_child_samples=MIN_CHILD, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=7, n_jobs=4,
                  deterministic=True, force_row_wise=True, verbose=-1)
        m = lgb.LGBMClassifier(**kw) if objective == "binary" else lgb.LGBMRegressor(**kw)
        rows = order[tr[order]]
        m.fit(A[rows], y[rows].astype(int) if objective == "binary" else y[rows])
        pred[te] = m.predict_proba(A[te])[:, 1] if objective == "binary" else np.clip(m.predict(A[te]), 0.0, 1.0)
    return pred


def build(df: pd.DataFrame) -> pd.DataFrame:
    if "rs_epf" not in df.columns:
        raise ValueError("lead_chance reads the engine's rs_epf (the race-shape block): build the engine first")
    X, led, epf, day = inputs(df)
    rk = pd.Series(pd.factorize(race_key(df), sort=True)[0], index=df.index)
    order = np.lexsort((_name_codes(df["horse_name"]), rk.to_numpy(), day))
    A = X.to_numpy(dtype=np.float32)
    p = pd.Series(_fit(A, led, day, order, "binary"), index=df.index)
    e = pd.Series(_fit(A, epf, day, order, "l2"), index=df.index)
    q = p.clip(lower=1e-4) / p.clip(lower=1e-4).groupby(rk).transform("sum")
    q = q.where(p.notna())
    g = q.groupby(rk)
    top = g.transform("max")
    second = q.where(q < top).groupby(rk).transform("max")
    ties = (q == top).groupby(rk).transform("sum")
    rival = np.where((q == top) & (ties < 2), second, top)
    cols = {"lc_p": p.to_numpy(float), "lc_q": q.to_numpy(float),
            "lc_rank": g.rank(ascending=False, method="min").to_numpy(float),
            "lc_rival": np.asarray(rival, float), "lc_gap": (q - rival).to_numpy(float), "lc_e": e.to_numpy(float),
            "lc_e_rank": e.groupby(rk).rank(ascending=True, method="min").to_numpy(float)}
    new = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)[FEATURES]
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

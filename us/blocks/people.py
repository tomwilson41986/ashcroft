"""The people block (pr_): jockeys and trainers rated on what their horses do against the horses' own ratings.

US review of 24 Dec 2026 (reports/us_model_tourney_review_1224.md, section 3, blocks 4 and 5). The connections block
measures a trainer or jockey by wins less the price's chance, which is noisy: most runners lose. This block uses every
runner. Each past run has a performance on the market-rating scale (us/blocks/rating.py) and the rating the horse took
into it; the difference is what the market saw that day beyond the horse's own record. Its decayed, shrunk mean over a
jockey's rides or a trainer's runners is the uplift.

  pr_jk_up, pr_tr_up    uplift of today's jockey, trainer: horses with a run held only (half-life 365 days, shrunk to 0
                        with the weight of UP_K runs)
  pr_jk_n, pr_tr_n      log(1 + the decayed runs behind each)
  pr_jk_c, pr_tr_c      each less the race mean
  pr_jk_gain            today's jockey's uplift less that of the jockey on the horse's last run: a rider switch, signed
  pr_jk_ae, pr_tr_ae    decayed, shrunk mean of (won - p) (weight of AE_K runs)
  pr_tr_debut           the trainer's uplift with first starters: the log share of the market they were given against an
                        equal share, over his runners with no run held (shrunk with DEBUT_K)

People are HRN's card names (hrn_jockey, hrn_trainer), held in the starter table from 23 Aug 2024. A runner with no name
on a card is NaN; a name with no run held takes the prior, 0, and its count says so. Every value is read from days
strictly before the race's own. Constants are fixed before any read against a price or a result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from us.blocks import rating as R

PREFIX = "pr_"
COLUMNS = ["pr_jk_up", "pr_tr_up", "pr_jk_n", "pr_tr_n", "pr_jk_c", "pr_tr_c", "pr_jk_gain", "pr_jk_ae", "pr_tr_ae",
           "pr_tr_debut"]
SOURCES: tuple = ()
KEYS = ["market_id", "selection_id"]
HALF = 365.0
UP_K, AE_K, DEBUT_K = 20.0, 60.0, 20.0
UP_CAP = 2.5                                   # one run's uplift is held inside this many logs


def _names(s: pd.Series) -> pd.Series:
    return s.astype("object").where(s.notna() & (s.astype(str).str.strip() != ""), None)


def _decayed(day, who, runs_day, runs_who, value) -> tuple[np.ndarray, np.ndarray]:
    """For each asked (day, who): the decayed sum and weight of ``value`` over who's runs dated before the day."""
    r = pd.DataFrame({"who": runs_who, "day": runs_day, "v": value}).dropna(subset=["who", "v"])
    if not len(r):
        return np.zeros(len(day)), np.zeros(len(day))
    lam = np.log(2.0) / HALF
    base = r["day"].min()
    r["g"] = np.exp(lam * (r["day"] - base))   # a running sum of growing weights, rescaled at each asked day
    r["gv"] = r["g"] * r["v"]
    e = r.groupby(["who", "day"], as_index=False)[["g", "gv"]].sum().sort_values("day", kind="mergesort")
    e[["g", "gv"]] = e.groupby("who")[["g", "gv"]].cumsum()
    left = pd.DataFrame({"i": np.arange(len(day)), "who": pd.Series(who, dtype=object), "at": np.asarray(day) - 1})
    have = left.dropna(subset=["who"]).sort_values("at", kind="mergesort")
    e["who"], have["who"] = e["who"].astype(object), have["who"].astype(object)
    m = pd.merge_asof(have, e.rename(columns={"day": "at"}), on="at", by="who", direction="backward")
    s, w = np.zeros(len(day)), np.zeros(len(day))
    scale = np.exp(-lam * (m["at"].to_numpy() + 1 - base))
    s[m["i"].to_numpy()] = np.nan_to_num(m["gv"].to_numpy(float)) * scale
    w[m["i"].to_numpy()] = np.nan_to_num(m["g"].to_numpy(float)) * scale
    return s, w


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    s = starters.reset_index(drop=True)
    h = ctx["history"]
    runs = R._runs(h).merge(h[KEYS + ["hrn_jockey", "hrn_trainer"]].drop_duplicates(KEYS), on=KEYS, how="left")
    runs = runs.sort_values(["day", "market_id", "selection_id"], kind="mergesort").reset_index(drop=True)
    d = R._day(s["meeting_date"])
    out = s[KEYS].copy()
    if not len(runs):
        return out.assign(**{c: np.nan for c in COLUMNS})
    codes = pd.factorize(runs["horse"].to_numpy(dtype=object))[0]
    lp = np.maximum(np.log(runs["p"].to_numpy()), -R.CAP)
    tau, half, _ = R.RATINGS["rt_rating"]
    _, _, (_, weight, resid) = R._walk(np.array([], dtype=np.int64), np.array([], dtype=np.int64), runs["day"].to_numpy(), codes,
                                  runs["market_id"].to_numpy(), lp, np.zeros(len(runs)), int(codes.max()) + 1, tau, half,
                                  residuals=True)
    known = weight > 0.01
    up = np.where(known, np.clip(resid, -UP_CAP, UP_CAP), np.nan)
    size = runs.groupby("market_id")["horse"].transform("size").to_numpy(float)
    debut = np.where(~known, np.clip(lp + np.log(size), -UP_CAP, UP_CAP), np.nan)
    ae = (runs["won"] - runs["p"]).to_numpy()
    rd = runs["day"].to_numpy()
    for short, col in (("jk", "hrn_jockey"), ("tr", "hrn_trainer")):
        who, his = _names(s[col]) if col in s else pd.Series(None, index=s.index, dtype=object), _names(runs[col])
        none = who.isna().to_numpy()
        a, w = _decayed(d, who, rd, his, up)
        out[f"pr_{short}_up"] = np.where(none, np.nan, a / (w + UP_K))
        out[f"pr_{short}_n"] = np.where(none, np.nan, np.log1p(w))
        a, w = _decayed(d, who, rd, his, ae)
        out[f"pr_{short}_ae"] = np.where(none, np.nan, a / (w + AE_K))
        out[f"pr_{short}_c"] = out[f"pr_{short}_up"] - out[f"pr_{short}_up"].groupby(s["market_id"]).transform("mean")
        if short == "tr":
            a, w = _decayed(d, who, rd, his, debut)
            out["pr_tr_debut"] = np.where(none, np.nan, a / (w + DEBUT_K))
        else:                                  # the jockey on the horse's last run held, at today's reading of him
            last = runs[["horse", "day", col]].drop_duplicates(["horse", "day"], keep="last").sort_values("day", kind="mergesort")
            left = pd.DataFrame({"i": np.arange(len(s)), "horse": s["horse_norm"].astype(object), "at": d - 1})
            last = last.rename(columns={"day": "at"}).assign(horse=lambda x: x["horse"].astype(object))
            m = pd.merge_asof(left.dropna(subset=["horse"]).sort_values("at", kind="mergesort"), last, on="at", by="horse",
                              direction="backward", tolerance=R.NEW_HORSE_DAYS)
            old = pd.Series(None, index=s.index, dtype=object)
            old.iloc[m["i"].to_numpy()] = _names(m[col]).to_numpy()
            a, w = _decayed(d, old, rd, his, up)
            out["pr_jk_gain"] = np.where(none | old.isna().to_numpy(), np.nan, out["pr_jk_up"].to_numpy() - a / (w + UP_K))
    return out[KEYS + COLUMNS].astype({c: float for c in COLUMNS})

"""The class block: where today's race sits against the horse's own recent races, by purse, claim price and race
type, its record at this level and above, and how strong the rivals have been.

US model plan of 7 Dec 2026 (reports/us_model_review_1207.md section 3: "Class number and class moves" and "FCS,
Race_avgOR" are PROXY from HRN class, claim price and purse; family_code in M0 has no direction). Batch 2 of the
owner's 8 Dec request.

TODAY (pre_off columns of the starter row only):
  purse   hrn_purse_usd, else drf_purse (the condition book)
  claim   hrn_claim_price_usd, else drf_claim_max (an optional claimer carries its price as printed)
  family  hrn_race_class, else us.config.race_family(drf_race_type), else Betfair's race_family; ranked on FAMILY_RANK

THE HORSE'S EARLIER RUNS, one row a (horse, day), every row dated STRICTLY BEFORE the meeting date:
  usdata       US_Data clean rows: purse, trusted win, p_norm
  hrn_history  HRN result rows: purse, claim price, class, win
  history      earlier starter rows: purse and claim (HRN header, else DRF), family (HRN, else DRF, else Betfair),
               Betfair's result and its BSP share (1/bsp over the market's runners with a BSP)
A field two sources both hold is taken in that order (claim price and family: HRN, then the starter row; the win and
its expected chance as a pair: US_Data, then Betfair; a win with no price from HRN counts for the win rate only).

IDENTITY. US_Data splits a name used by two horses by birth year. A US_Data run is keyed name|birth year; an HRN or
starter run takes the id of the latest US_Data row under its name dated on or before it (the same race, or an earlier
one), else name|na. The starter row is keyed by its usdata_horse_id (the latest US_Data row strictly before the
day), else name|na. A horse first seen in US_Data after an HRN or Betfair run loses that earlier run: counted, never
guessed.

THE COLUMNS (NaN where an input is missing; nothing is filled):
  cl_purse        log(today's purse)
  cl_purse_last   log(today's purse / the purse of the latest earlier run with one)
  cl_purse_med3   log(today's purse / the median purse of the latest three earlier runs with one; one or two if
                  that is all)
  cl_claim        log(today's claim price)
  cl_claim_last   log(today's claim price / the claim price of the latest earlier run with one)
  cl_claim_med3   as cl_purse_med3 on claim prices
  cl_family       FAMILY_RANK of today's race type ('other' and unknown are NaN)
  cl_family_move  cl_family minus the rank of the latest earlier run with a ranked family
  cl_ae_up        the horse's sum of (won - expected) over earlier runs whose purse is at least LEVEL x today's
                  purse, shrunk to 0 with the weight of AE_K runs (model.shrinkage.shrunk_mean); 0 when no earlier
                  run reached the level; NaN with no today's purse or no earlier run with a purse, a result and a price
  cl_field_wr     the mean over the market's other runners of each one's win rate over its earlier runs with a
                  result, shrunk to PRIOR_WIN with the weight of WR_K runs; a rival with no earlier run is left out;
                  NaN when no rival has one

Constants are fixed before any read. Nothing is fitted; no result of the day itself or later is read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.shrinkage import shrunk_mean
from us import config

PREFIX = "cl_"
COLUMNS = ["cl_purse", "cl_purse_last", "cl_purse_med3", "cl_claim", "cl_claim_last", "cl_claim_med3",
           "cl_family", "cl_family_move", "cl_ae_up", "cl_field_wr"]
SOURCES = ("usdata", "hrn_history")
KEYS = ["market_id", "selection_id"]

#: the race-type ladder, lowest first (us.config.race_family's words); 'other' is not ranked
FAMILY_RANK = {"maiden claiming": 1.0, "claiming": 2.0, "starter": 3.0, "maiden": 4.0, "allowance": 5.0,
               "handicap": 6.0, "stakes": 7.0}
#: an earlier run is "at today's level or above" when its purse is at least this share of today's
LEVEL = 0.9
#: the weight, in runs, that shrinks a horse's A-E to 0
AE_K = 5.0
#: a horse's win rate shrunk to PRIOR_WIN with the weight of WR_K runs
PRIOR_WIN = 0.125
WR_K = 5.0


# ---------------------------------------------------------------------------------------------------------- helpers

def _col(df: pd.DataFrame, name: str, dtype=float) -> pd.Series:
    """``df[name]`` (numeric when dtype is float), or an all-NaN column when the frame does not carry it."""
    if name not in df:
        return pd.Series(np.nan, index=df.index, dtype=float if dtype is float else "object")
    s = df[name]
    return pd.to_numeric(s, errors="coerce").astype(float) if dtype is float else s.astype("object")


def _money(s: pd.Series) -> pd.Series:
    """A purse or claim price: positive, else NaN (0 is how a missing figure is written)."""
    return s.where(s > 0)


def _rank(fam: pd.Series) -> pd.Series:
    return fam.map(lambda x: FAMILY_RANK.get(str(x).strip().lower(), np.nan) if isinstance(x, str) else np.nan)


def _drf_rank(t: pd.Series) -> pd.Series:
    return t.map(lambda x: FAMILY_RANK.get(config.race_family(x), np.nan) if isinstance(x, str) and x.strip()
                 else np.nan)


def _dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str[:10], format="%Y-%m-%d")


def _first(*series: pd.Series) -> pd.Series:
    out = series[0].copy()
    for s in series[1:]:
        out = out.combine_first(s)
    return out


def _by_key(name: pd.Series, birth_year: pd.Series) -> pd.Series:
    by = pd.to_numeric(birth_year, errors="coerce")
    return name.astype(str) + "|" + by.map(lambda v: "na" if pd.isna(v) else str(int(v)))


# ------------------------------------------------------------------------------------------------------ earlier runs

def _usdata_runs(u: pd.DataFrame) -> pd.DataFrame:
    u = u[u["horse_norm"].astype(str) != ""]
    won = _col(u, "won")
    p = _col(u, "p_norm")
    priced = won.notna() & p.notna()
    return pd.DataFrame({
        "key": _by_key(u["horse_norm"], u["birth_year"]).to_numpy(), "dt": _dt(u["date"]).to_numpy(),
        "src": 0, "purse": _money(_col(u, "purse_usd")).to_numpy(), "claim": np.nan, "fam": np.nan,
        "won": won.to_numpy(), "res_won": won.where(priced).to_numpy(), "res_p": p.where(priced).to_numpy()})


def _assign_ids(rows: pd.DataFrame, u: pd.DataFrame) -> pd.Series:
    """name -> the id of the latest US_Data row under the name dated on or before the row's day, else name|na."""
    ids = pd.DataFrame({"horse_norm": u["horse_norm"].astype(str).to_numpy(), "dt": _dt(u["date"]).to_numpy(),
                        "id": _by_key(u["horse_norm"], u["birth_year"]).to_numpy()})
    ids = ids.sort_values(["horse_norm", "dt", "id"], kind="mergesort").drop_duplicates(["horse_norm", "dt"],
                                                                                         keep="last")
    left = pd.DataFrame({"horse_norm": rows["horse_norm"].astype(str).to_numpy(), "dt": rows["dt"].to_numpy(),
                         "_i": np.arange(len(rows))}).sort_values("dt", kind="mergesort")
    m = pd.merge_asof(left, ids.sort_values("dt", kind="mergesort"), on="dt", by="horse_norm",
                      direction="backward", allow_exact_matches=True)
    m = m.set_index("_i").reindex(range(len(rows)))
    return m["id"].fillna(left.set_index("_i").reindex(range(len(rows)))["horse_norm"] + "|na").to_numpy()


def _hrn_runs(h: pd.DataFrame) -> pd.DataFrame:
    h = h[h["horse_norm"].astype(str) != ""]
    return pd.DataFrame({
        "horse_norm": h["horse_norm"].astype(str).to_numpy(), "dt": _dt(h["race_date"]).to_numpy(), "src": 1,
        "purse": _money(_col(h, "purse_usd")).to_numpy(), "claim": _money(_col(h, "claim_price_usd")).to_numpy(),
        "fam": _rank(_col(h, "race_class", object)).to_numpy(), "won": _col(h, "won").to_numpy(),
        "res_won": np.nan, "res_p": np.nan})


def _starter_runs(st: pd.DataFrame) -> pd.DataFrame:
    """Earlier starter rows as runs: post_off columns read here only for days before the row built for (the merge
    is strictly before)."""
    bsp = _col(st, "bsp")
    inv = (1.0 / bsp).where(bsp > 1)
    p = inv / inv.groupby(st["market_id"]).transform("sum")
    won = _col(st, "won")
    priced = won.notna() & p.notna()
    fam = _first(_rank(_col(st, "hrn_race_class", object)), _drf_rank(_col(st, "drf_race_type", object)),
                 _rank(_col(st, "race_family", object)))
    return pd.DataFrame({
        "horse_norm": st["horse_norm"].astype(str).to_numpy(), "dt": _dt(st["meeting_date"]).to_numpy(), "src": 2,
        "purse": _first(_money(_col(st, "hrn_purse_usd")), _money(_col(st, "drf_purse"))).to_numpy(),
        "claim": _first(_money(_col(st, "hrn_claim_price_usd")), _money(_col(st, "drf_claim_max"))).to_numpy(),
        "fam": fam.to_numpy(), "won": won.to_numpy(), "res_won": won.where(priced).to_numpy(),
        "res_p": p.where(priced).to_numpy()})


def runs(history: pd.DataFrame, usdata: pd.DataFrame, hrn_history: pd.DataFrame) -> pd.DataFrame:
    """One row a (key, day): each field from the first source that holds it (src order US_Data, HRN, starter;
    the priced result as a pair from US_Data, then the starter row)."""
    u = _usdata_runs(usdata)
    other = pd.concat([_hrn_runs(hrn_history), _starter_runs(history)], ignore_index=True)
    other = other[other["horse_norm"] != ""]
    other["key"] = _assign_ids(other, usdata[usdata["horse_norm"].astype(str) != ""])
    r = pd.concat([u, other.drop(columns=["horse_norm"])], ignore_index=True)
    r = r.sort_values(["key", "dt", "src"], kind="mergesort")
    g = r.groupby(["key", "dt"], sort=False)
    out = g[["purse", "claim", "fam", "won"]].first()           # first non-null in src order
    # the priced result as a pair: the first source with both
    pr = r[r["res_won"].notna() & r["res_p"].notna()].groupby(["key", "dt"], sort=False)[["res_won", "res_p"]].first()
    out = out.join(pr, how="left").reset_index()
    return out.sort_values(["key", "dt"], kind="mergesort").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------ build

def _asof(left: pd.DataFrame, right: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """For each left row (key, dt, _i): ``cols`` of the latest right row under the key dated STRICTLY before."""
    if not len(right):
        return pd.DataFrame(np.nan, index=range(len(left)), columns=cols)
    m = pd.merge_asof(left.sort_values("dt", kind="mergesort"),
                      right[["key", "dt", *cols]].sort_values("dt", kind="mergesort"),
                      on="dt", by="key", direction="backward", allow_exact_matches=False)
    return m.set_index("_i").reindex(range(len(left)))[cols]


def _lags(r: pd.DataFrame, col: str) -> pd.DataFrame:
    """The runs with ``col`` known, each with the latest three values up to and including itself."""
    k = r[r[col].notna()][["key", "dt", col]].copy()
    g = k.groupby("key", sort=False)[col]
    k["v1"], k["v2"], k["v3"] = k[col], g.shift(1), g.shift(2)
    return k


def _ratio(today: np.ndarray, past: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(today / past)


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    st = starters.reset_index(drop=True)
    n = len(st)
    r = runs(ctx["history"], ctx["sources"]["usdata"], ctx["sources"]["hrn_history"])

    key = _by_key(st["horse_norm"], _col(st, "usdata_birth_year"))
    left = pd.DataFrame({"key": key.to_numpy(), "dt": _dt(st["meeting_date"]).to_numpy(), "_i": np.arange(n)})
    purse = _first(_money(_col(st, "hrn_purse_usd")), _money(_col(st, "drf_purse"))).to_numpy()
    claim = _first(_money(_col(st, "hrn_claim_price_usd")), _money(_col(st, "drf_claim_max"))).to_numpy()
    fam = _first(_rank(_col(st, "hrn_race_class", object)), _drf_rank(_col(st, "drf_race_type", object)),
                 _rank(_col(st, "race_family", object))).to_numpy()

    out = pd.DataFrame({"market_id": st["market_id"].to_numpy(), "selection_id": st["selection_id"].to_numpy()})
    with np.errstate(invalid="ignore", divide="ignore"):
        out["cl_purse"] = np.log(purse)
    p = _asof(left, _lags(r, "purse"), ["v1", "v2", "v3"])
    out["cl_purse_last"] = _ratio(purse, p["v1"].to_numpy())
    out["cl_purse_med3"] = _ratio(purse, p[["v1", "v2", "v3"]].median(axis=1, skipna=True).to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        out["cl_claim"] = np.log(claim)
    c = _asof(left, _lags(r, "claim"), ["v1", "v2", "v3"])
    out["cl_claim_last"] = _ratio(claim, c["v1"].to_numpy())
    out["cl_claim_med3"] = _ratio(claim, c[["v1", "v2", "v3"]].median(axis=1, skipna=True).to_numpy())
    out["cl_family"] = fam
    f = _asof(left, _lags(r, "fam"), ["v1"])
    out["cl_family_move"] = fam - f["v1"].to_numpy()

    # A-E at today's level and above: earlier priced runs with a purse, pairwise for rows with today's purse
    pr = r[r["res_won"].notna() & r["res_p"].notna() & r["purse"].notna()][["key", "dt", "purse", "res_won", "res_p"]]
    want = left.assign(today=purse)[np.isfinite(purse)]
    pairs = want.merge(pr, on="key", how="inner", suffixes=("", "_r"))
    pairs = pairs[pairs["dt_r"] < pairs["dt"]]
    up = pairs["purse"] >= LEVEL * pairs["today"]
    agg = pd.DataFrame({"_i": pairs["_i"].to_numpy(), "n_all": 1.0, "n_up": up.astype(float).to_numpy(),
                        "res": ((pairs["res_won"] - pairs["res_p"]) * up).to_numpy()}).groupby("_i").sum()
    agg = agg.reindex(range(n))
    ae = shrunk_mean(agg["res"].to_numpy(), agg["n_up"].to_numpy(), 0.0, AE_K)
    out["cl_ae_up"] = np.where(agg["n_all"].to_numpy() > 0, ae, np.nan)

    # rivals' prior win rates
    w = r[r["won"].notna()][["key", "dt", "won"]].copy()
    gw = w.groupby("key", sort=False)["won"]
    w["wins"], w["n"] = gw.cumsum(), gw.cumcount() + 1.0
    s = _asof(left, w, ["wins", "n"])
    has = s["n"].to_numpy() > 0
    wr = np.where(has, shrunk_mean(s["wins"].to_numpy(), s["n"].to_numpy(), PRIOR_WIN, WR_K), np.nan)
    v = pd.Series(np.where(has, wr, 0.0))
    tot = v.groupby(out["market_id"]).transform("sum").to_numpy()
    cnt = pd.Series(has.astype(float)).groupby(out["market_id"]).transform("sum").to_numpy()
    riv_n = cnt - has
    with np.errstate(invalid="ignore", divide="ignore"):
        out["cl_field_wr"] = np.where(riv_n > 0, (tot - v.to_numpy()) / riv_n, np.nan)

    for col in COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    return out[KEYS + COLUMNS]


def coverage(out: pd.DataFrame, starters: pd.DataFrame) -> dict:
    """The share of rows with each column, overall and by year (for the run report)."""
    yr = starters["meeting_date"].astype(str).str[:4].to_numpy()
    o = out[COLUMNS].notna()
    return {"rows": int(len(out)), "share": {c: round(float(o[c].mean()), 4) for c in COLUMNS},
            "by_year": {str(y): {"rows": int(len(i)), **{c: round(float(o.loc[i, c].mean()), 4) for c in COLUMNS}}
                        for y, i in o.groupby(yr).groups.items()}}

"""The freshness and post block: how fresh the horse is against its own rhythm, where it is drawn, and HRN's post bias.

US model plan of 7 Dec 2026 (reports/us_model_review_1207.md section 3: DSLR and freshness_features DIRECT, post
bias (I21) folded in as an input); batch 2 of the owner's 8 Dec request.

THE RUNS. A horse's runs are the (day, normalised name) pairs of the full-card sources: US_Data (us/us_data.py's clean
table, 2014-12-31 to 2026-07-16 in the file of 8 Dec 2026) and DRF (drf_results.sqlite, 14 Jun to 14 Sep 2026). Both
list every runner of the races they hold; Betfair's own markets do not (a horse's runs off Betfair are missing there),
so the starter table is not a run source. The name is the key, as in us/blocks_usdata.py (DRF has no birth year).
Only runs dated strictly before the race day are read.

THE COVERED SPAN. A gap is only known where a full-card source was being collected. For race day X, a source is live
when its latest row dated before X is within LIVE_DAYS of X; the covered span runs back from X over the live source
and any source whose rows overlap it, to the earliest first day among them (T). Every date in this is a date strictly
before X, so nothing about X or later decides it. With no live source (before US_Data starts, after DRF ends) the
freshness columns are NaN: the runs since the sources stopped are not held, and a count of the runs we hold would be
wrong, not just thin. Runs older than STALE_DAYS (au/features.py NEW_HORSE_DAYS, a reused name) are not read.

THE COLUMNS:

  fp_days        days since the last run held, when that run is inside the covered span; NaN when no run is held
                 inside it (a debut, or a gap longer than the span: unknown, not filled)
  fp_gap_med     the median gap in days between the horse's last up to GAP_RUNS runs inside the span (2 runs or more)
  fp_days_vs_med log(fp_days / fp_gap_med): above 0, fresher than its own usual rhythm
  fp_runs60      runs held in the 60 days before X; NaN unless the span reaches back 60 days
  fp_runs120     the same over 120 days
  fp_post        post position: HRN's card (hrn_pp, 1 to MAX_POST; HRN's 98/99 "no post drawn" stays NaN); where
                 hrn_pp is empty, Betfair's saddlecloth (cloth), the program number, which is the post except
                 for coupled entries and also-eligibles
  fp_post_rel    the post's rank among the race's posts held, 0 (rail) to 1 (widest); NaN with fewer than 2 posts
  fp_field       runners listed in the Betfair market before the off (every starter row of the market, late
                 scratches included). M0's ``field`` counts the runners with a BSP, which is known only after the off
  fp_pb_win      HRN Post Position Bias win % for the track, distance, surface and post, from the latest report dated
                 strictly before X and within PB_MAX_AGE days (us/hrn_post_bias.py). Track: the HRN code of hrn_slug
                 (us/hrn_parse.py SLUG2CODE), else drf_code. Distance: hrn_distance_m, else Betfair's distance_m,
                 matched to 10 m. Surface: hrn_surface; with none, the report's line is used only where that report
                 prints one surface for the track, distance and post
  fp_pb_impact   the same report's impact % (win % against the post's fair share)

Nothing is imputed: a value not held is NaN.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PREFIX = "fp_"
COLUMNS = ["fp_days", "fp_gap_med", "fp_days_vs_med", "fp_runs60", "fp_runs120", "fp_post", "fp_post_rel",
           "fp_field", "fp_pb_win", "fp_pb_impact"]
SOURCES = ("usdata", "drf", "hrn_post_bias")
KEYS = ["market_id", "selection_id"]

#: the full-card run sources: name -> (date column, name column)
RUN_SOURCES = {"usdata": ("date", "horse_norm"), "drf": ("race_date", "horse_norm")}
LIVE_DAYS = 7
STALE_DAYS = 1500
GAP_RUNS = 6
WINDOWS = (60, 120)
PB_MAX_AGE = 60
#: the widest post read; HRN's 98 and 99 mark a runner listed without a post (seen on del-mar 2026-11-20 race 1)
MAX_POST = 20
_EPOCH = np.datetime64("1970-01-01", "D")


def _day(s: pd.Series) -> np.ndarray:
    """ISO dates (or datetimes) -> integer days since 1970-01-01; unreadable -> a very small number (never read)."""
    d = pd.to_datetime(s.astype(str).str[:10], errors="coerce").to_numpy("datetime64[D]")
    out = (d - _EPOCH).astype("int64")
    out[np.isnat(d)] = np.iinfo(np.int64).min // 4
    return out


# -------------------------------------------------------------------------------------------------------- the span

def spans(sources: dict[str, pd.DataFrame], days: np.ndarray) -> np.ndarray:
    """For each race day (int days), T: the first day of the covered span, or NaN with no live full-card source."""
    held = {}
    for name, (dc, _) in RUN_SOURCES.items():
        if name in sources and len(sources[name]):
            u = np.unique(_day(sources[name][dc]))
            held[name] = u[u > np.iinfo(np.int64).min // 8]
    out = np.full(len(days), np.nan)
    for i, x in enumerate(days):
        iv = []
        for u in held.values():
            k = np.searchsorted(u, x, "left")               # rows strictly before x
            if k:
                iv.append((int(u[0]), int(u[k - 1])))
        live = [v for v in iv if v[1] >= x - LIVE_DAYS]
        if not live:
            continue
        t = min(v[0] for v in live)
        grew = True
        while grew:                                          # take in any source that overlaps the span
            grew = False
            for lo, hi in iv:
                if lo < t and hi >= t - 1:
                    t, grew = lo, True
        out[i] = t
    return out


def runs(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row a (horse_norm, day) across the full-card sources."""
    parts = []
    for name, (dc, nc) in RUN_SOURCES.items():
        if name in sources and len(sources[name]):
            s = sources[name]
            parts.append(pd.DataFrame({"horse_norm": s[nc].astype(str).to_numpy(), "day": _day(s[dc])}))
    if not parts:
        return pd.DataFrame({"horse_norm": pd.Series(dtype=str), "day": pd.Series(dtype="int64")})
    r = pd.concat(parts, ignore_index=True)
    r = r[(r["horse_norm"] != "") & (r["horse_norm"] != "nan") & (r["day"] > np.iinfo(np.int64).min // 8)]
    return r.drop_duplicates().sort_values(["horse_norm", "day"]).reset_index(drop=True)


def freshness(starters: pd.DataFrame, sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    n = len(starters)
    out = pd.DataFrame(index=range(n), columns=COLUMNS[:5], dtype=float)
    x = _day(starters["meeting_date"])
    ux, inv = np.unique(x, return_inverse=True)
    t = spans(sources, ux)[inv]
    r = runs(sources)
    if not len(r):
        return out
    names = pd.Index(r["horse_norm"].unique())
    code_r = names.get_indexer(r["horse_norm"])
    code_s = names.get_indexer(starters["horse_norm"].astype(str))
    rd = r["day"].to_numpy()
    first = np.searchsorted(code_r, np.arange(len(names)), "left")  # r sorted by name: each name's first row
    has = code_s >= 0
    cs = np.where(has, code_s, 0)
    lo_name = first[cs]
    # the first run index at or after x within the name block: the runs before x are [lo_name, pos)
    key_r = code_r.astype(np.int64) * 10_000_000 + (rd - rd.min())
    base = rd.min()
    pos = np.searchsorted(key_r, cs.astype(np.int64) * 10_000_000 + (x - base), "left")
    # the runs a row may read: inside the span and not older than STALE_DAYS
    floor = np.where(np.isnan(t), np.inf, np.maximum(np.nan_to_num(t, nan=0), x - STALE_DAYS))
    live = has & ~np.isnan(t)
    last_i = pos - 1
    ok_last = live & (last_i >= lo_name)
    last_day = np.where(ok_last, rd[np.clip(last_i, 0, len(rd) - 1)], -1)
    ok_last &= last_day >= floor
    days_since = np.where(ok_last, x - last_day, np.nan).astype(float)
    out["fp_days"] = days_since
    # the median gap of the last GAP_RUNS runs inside the span
    lags = []
    for j in range(GAP_RUNS):
        i = pos - 1 - j
        ok = live & (i >= lo_name)
        dj = np.where(ok, rd[np.clip(i, 0, len(rd) - 1)], -1).astype(float)
        dj[~ok | (dj < floor)] = np.nan
        lags.append(dj)
    lag = np.vstack(lags)                                    # row 0 the last run, row 1 the one before, ...
    gaps = lag[:-1] - lag[1:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # a row with no gap: the all-NaN median is NaN
        gm = np.nanmedian(gaps, axis=0)
    out["fp_gap_med"] = gm
    with np.errstate(all="ignore"):
        out["fp_days_vs_med"] = np.where((gm > 0) & (days_since > 0), np.log(days_since / gm), np.nan)
    for w in WINDOWS:
        p0 = np.searchsorted(key_r, cs.astype(np.int64) * 10_000_000 + (x - w - base), "left")
        cnt = (pos - np.maximum(p0, lo_name)).astype(float)
        cnt = np.where(~has, 0.0, np.maximum(cnt, 0.0))
        out[f"fp_runs{w}"] = np.where(~np.isnan(t) & (np.nan_to_num(t, nan=np.inf) <= x - w), cnt, np.nan)
    return out


# -------------------------------------------------------------------------------------------------------- the post

def post(starters: pd.DataFrame) -> pd.DataFrame:
    s = starters.reset_index(drop=True)
    pp = pd.to_numeric(s.get("hrn_pp"), errors="coerce") if "hrn_pp" in s else pd.Series(np.nan, index=s.index)
    cloth = pd.to_numeric(s.get("cloth"), errors="coerce") if "cloth" in s else pd.Series(np.nan, index=s.index)
    # HRN prints 98 or 99 for a listed runner with no post drawn (no morning line either): no post, and the
    # saddlecloth is not used in its place, since the card says there is none
    p = pp.where((pp >= 1) & (pp <= MAX_POST))
    p = p.where(pp.notna(), cloth.where((cloth >= 1) & (cloth <= MAX_POST))).astype(float)
    out = pd.DataFrame(index=s.index)
    out["fp_post"] = p
    g = p.groupby(s["market_id"])
    rk = g.rank(method="average")
    k = g.transform("count")
    out["fp_post_rel"] = ((rk - 1) / (k - 1)).where(k >= 2)
    out["fp_field"] = s.groupby("market_id")["selection_id"].transform("size").astype(float)
    return out


def post_bias(starters: pd.DataFrame, pb: pd.DataFrame | None, post_pos: pd.Series) -> pd.DataFrame:
    from us.hrn_parse import SLUG2CODE
    s = starters.reset_index(drop=True)
    out = pd.DataFrame({"fp_pb_win": np.nan, "fp_pb_impact": np.nan}, index=s.index)
    if pb is None or not len(pb):
        return out
    slug = s["hrn_slug"] if "hrn_slug" in s else pd.Series(None, index=s.index, dtype=object)
    code = slug.map(lambda v: SLUG2CODE.get(v) if isinstance(v, str) else None)
    if "drf_code" in s:
        code = code.where(code.notna(), s["drf_code"])
    dist = pd.to_numeric(s["hrn_distance_m"], errors="coerce") if "hrn_distance_m" in s else pd.Series(np.nan, index=s.index)
    if "distance_m" in s:
        dist = dist.where(dist.notna(), pd.to_numeric(s["distance_m"], errors="coerce"))
    surf = s["hrn_surface"].astype("object") if "hrn_surface" in s else pd.Series(None, index=s.index, dtype=object)
    surf = surf.where(surf.isin(["dirt", "turf", "synthetic"]), None)
    left = pd.DataFrame({"i": s.index, "day": _day(s["meeting_date"]), "track": code.astype("object"),
                         "d10": np.round(dist / 10), "post": post_pos.to_numpy(), "surface": surf})
    left = left.dropna(subset=["track", "d10", "post"])
    if not len(left):
        return out
    b = pb.copy()
    b["day"] = _day(b["date"])
    b["d10"] = np.round(pd.to_numeric(b["distance_m"], errors="coerce") / 10)
    b["track"] = b["track"].astype(str)
    b["post"] = pd.to_numeric(b["post"], errors="coerce")
    b = b.dropna(subset=["d10", "post"])
    # a surface-free line: the report prints one surface for the (track, distance, post)
    one = b.groupby(["day", "track", "d10", "post"])["surface"].transform("nunique") == 1
    b_any = b[one].assign(surface="*")
    b = pd.concat([b, b_any], ignore_index=True)
    b = b[["day", "track", "d10", "post", "surface", "win_pct", "impact_pct"]]
    left["surface"] = left["surface"].fillna("*")
    left["day_m1"] = left["day"] - 1                          # strictly before: the report of X is not read on X
    by = ["track", "d10", "post", "surface"]
    for c in ("track", "surface"):
        left[c] = left[c].astype(str).astype(object)
        b[c] = b[c].astype(str).astype(object)
    for c in ("d10", "post"):
        left[c] = left[c].astype(float)
        b[c] = b[c].astype(float)
    m = pd.merge_asof(left.sort_values("day_m1"), b.sort_values("day").rename(columns={"day": "rday"}),
                      left_on="day_m1", right_on="rday", by=by, direction="backward")
    fresh = (m["day"] - m["rday"]) <= PB_MAX_AGE
    m = m[fresh]
    out.loc[m["i"].to_numpy(), "fp_pb_win"] = pd.to_numeric(m["win_pct"], errors="coerce").to_numpy(float)
    out.loc[m["i"].to_numpy(), "fp_pb_impact"] = pd.to_numeric(m["impact_pct"], errors="coerce").to_numpy(float)
    return out


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    s = starters.reset_index(drop=True)
    src = ctx.get("sources", {})
    f = freshness(s, src)
    p = post(s)
    b = post_bias(s, src.get("hrn_post_bias"), p["fp_post"])
    out = pd.concat([s[KEYS], f, p, b], axis=1)[KEYS + COLUMNS]
    for c in COLUMNS:
        out[c] = out[c].astype(float)
    return out


def coverage(out: pd.DataFrame, starters: pd.DataFrame) -> dict:
    """The share of rows with each column, overall and by year of the race day."""
    yr = starters["meeting_date"].astype(str).str[:4].to_numpy()
    o = out[COLUMNS].notna()
    by = o.groupby(yr).mean().round(4)
    return {"rows": int(len(out)), "share": o.mean().round(4).to_dict(),
            "rows_by_year": pd.Series(yr).value_counts().sort_index().to_dict(),
            "share_by_year": {y: by.loc[y].to_dict() for y in by.index}}

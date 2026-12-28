"""The late US book in Betfair's Historic BASIC bundle: is the last traded price before the off biased against the
BSP, and does a forecast carry weight beside it? (US review, 4 Dec 2026; ledger us-latebook-step1-1205 and
us-latebook-1205.)

What is held (us/census.py, reports/us_scorecard_1204.md): the owner's BASIC bundle, one tar in S3, and the tables
au/historic.py parsed from it, sources/betfair_historic/horse_racing_win_<year>.parquet: every WIN market's runners
with the LAST TRADED PRICE standing 60, 15 and 1 minute before the scheduled off, the BSP and the result. Nothing
else: no volume, no back or lay offer, and no time of the trade. The age of a price is not in the tables, so step 1
reads it from the bundle itself (the au/staleness.py pass, for US markets and all three marks): how many minutes
before the mark the price last changed. A BASIC file carries a price when it changes, so that age is the longest
the price can have stood since somebody traded at a different one.

One row a runner (build): the table's prices, the ages, the BSP, the result, and M0's stored out-of-sample chance
(sources/us/model_report_oos.parquet, us/model.py) joined on market and selection. Thoroughbreds only where a
figure says so: a market whose track or venue is marked "(Harness)" or "(Qh)", or whose name says Pace or Trot, is
set aside by name, and a market that is not in the M0 file has no track name and is set aside too (both counted).

  step 1  descriptive, no result read, no model fitted (--step1): coverage by month and track, the age of the price
          at each mark, the median last traded price over the BSP by BSP band, the share of races where every
          runner has a price at T-15 and at T-1, how late the races went off, and the size of the registered folds.
  step 2  the registered read, once (--read --tag us-latebook-1205): on races where every runner has a last traded
          price at the mark, p_ltp = (1 / ltp) normalised within the race.
            (a) the BSP forecast: the mean absolute error of log chance against the BSP of p_ltp against the blend
                p_ltp^a x p_m0^b, the exponents fitted on the fit fold and scored on the score fold;
            (b) the winner: the Benter second stage, log p_ltp alone against log p_ltp plus log p_m0 (us/benter.py).
  step 3  descriptive only, printed with the read: the move from the last traded price to the BSP by fifth of the
          disagreement between M0 and the price.

A LAST TRADED PRICE IS NOT A PRICE ANYONE COULD TAKE. It has no size, it may be minutes old, and it sits on
whichever side of the spread the last trade hit. A pass here licenses a paper test on the recorded stream, never a
bet. Read-only: S3 in, files out to --out; nothing is written to S3 and nothing reaches Betfair.

    python -m us.latebook --step1 --bundle s3 --out out/        # S3 in; out/us_latebook_step1.json and .md
    python -m us.latebook --read --tag us-latebook-1205 --bundle s3 --out out/
"""

from __future__ import annotations

import argparse
import bz2
import json
import logging
import re
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from us import config

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent / "reports" / "research_ledger.jsonl"
BUNDLE_KEY = "sources/betfair_historic/bundles/horse_racing_basic_2024.tar"       # the full key, as au/staleness.py
TABLE_RE = re.compile(r"betfair_historic/horse_racing_win_(\d{4})\.parquet")
OOS_KEY = "us/model_report_oos.parquet"
MODEL = "p_m0"
KEYS = ["market_id", "selection_id"]
#: the marks of the tables that sit inside the last hour, in minutes before the scheduled off
MARKS = {"t_60": 60, "t_15": 15, "t_1": 1}
#: the marks the registered read scores: the primary first
READ_MARKS = ("t_1", "t_15")
#: a track or venue Betfair marks as harness or quarter-horse racing in its name
BREED_RE = re.compile(r"\((?:harness|qh)\)", re.I)
THOROUGHBRED, OTHER_BREED, NO_MODEL = "thoroughbred", "harness or quarter horse (by name)", "not in the M0 file"
#: a market name that gives its distance in yards ("R3 350y Mdn"): quarter-horse sprints are written so
YARDS_RE = re.compile(r"\b\d{3}\s?y(?:ds?)?\b", re.I)
RAN = ("WINNER", "LOSER")
#: a price counts as fresh when it last changed within this many minutes of the mark (au/staleness.py's test)
FRESH_MIN = 5.0
AGE_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
AGE_CUTS = (1.0, 5.0, 15.0, 60.0)
WINDOWS = {"fit": ("2024-01-01", "2025-06-30"), "score": ("2025-07-01", "2026-09-30")}
#: the census's count of the same tables (reports/us_scorecard_1204.md, run 47327060550): a check, not an input
CENSUS = {"markets": 71212, "runner_rows": 620590, "runners_with_bsp": 513328}
WIN_RE = re.compile(rb'"marketType"\s*:\s*"WIN"')
US_RE = re.compile(rb'"countryCode"\s*:\s*"(?:US|USA)"')
BOOT_N, BOOT_SEED = 1000, 7                       # au.model._race_boot's own defaults, stated
NONE = "no data found"


# ------------------------------------------------------------------------------------------- the bundle: price ages

def marks_of_file(item: tuple[str, bytes]) -> list[dict] | None:
    """One stream file -> a row for each runner of each US WIN market in it: the last traded price standing before
    each mark, how many minutes before the mark it last changed, and how long after the scheduled off the market
    turned in play. A mark the market reached already in play has no price (betfair_historic.parse_market's rule)."""
    name, raw = item
    try:
        text = bz2.decompress(raw) if raw[:3] == b"BZh" else raw
        if not WIN_RE.search(text) or not US_RE.search(text):
            return []
        state: dict[str, dict] = {}
        for line in text.splitlines():
            if not line.strip():
                continue
            msg = json.loads(line)
            pt = msg.get("pt", 0) / 1000.0
            for mc in msg.get("mc") or []:
                mid = mc.get("id")
                if mid is None:
                    continue
                st = state.setdefault(mid, {"defn": {}, "hist": {}, "inplay": None})
                d = mc.get("marketDefinition")
                if d:
                    st["defn"] = d
                    if d.get("inPlay") and st["inplay"] is None:
                        st["inplay"] = pt
                for rc in mc.get("rc") or []:
                    if "ltp" in rc:
                        st["hist"].setdefault(int(rc["id"]), []).append((pt, float(rc["ltp"])))
        rows = []
        for mid, st in state.items():
            d = st["defn"]
            if d.get("marketType") != "WIN" or d.get("countryCode") not in config.COUNTRIES or not d.get("marketTime"):
                continue
            off = datetime.fromisoformat(d["marketTime"].replace("Z", "+00:00")).timestamp()
            lag = None if st["inplay"] is None else round((st["inplay"] - off) / 60.0, 2)
            for r in d.get("runners") or []:
                sid = int(r["id"])
                hist = st["hist"].get(sid, [])
                row = {"market_id": mid, "selection_id": sid, "off_lag_min": lag}
                for k, minutes in MARKS.items():
                    mark = off - minutes * 60
                    before = [(t, p) for t, p in hist if t < mark]
                    if not before or (st["inplay"] is not None and st["inplay"] < mark):
                        row[f"seen_{k}"], row[f"age_{k}_min"] = None, None
                    else:
                        t, p = before[-1]
                        row[f"seen_{k}"], row[f"age_{k}_min"] = p, round((mark - t) / 60.0, 2)
                rows.append(row)
        return rows
    except Exception:
        return None


def stream_bundle(path: str, chunk: int = 4000) -> tuple[pd.DataFrame, dict]:
    """Every US WIN runner's price ages, read from the bundle on disk (au/staleness.py's stream, three marks)."""
    rep = {"files": 0, "unreadable": 0, "rows": 0}
    frames, batch = [], []

    def members():
        try:
            with tarfile.open(path, mode="r|*") as t:
                for m in t:
                    if m.isfile() and m.name.endswith(".bz2") and "PaxHeaders" not in m.name:
                        yield m.name, t.extractfile(m).read()
        except (tarfile.ReadError, EOFError) as exc:          # the owner's copy ends inside a file: read to the cut
            rep["truncated"] = str(exc)

    with ProcessPoolExecutor() as pool:
        def flush():
            for rows in pool.map(marks_of_file, batch, chunksize=64):
                if rows is None:
                    rep["unreadable"] += 1
                elif rows:
                    frames.append(pd.DataFrame(rows))
                    rep["rows"] += len(rows)
        for item in members():
            batch.append(item)
            rep["files"] += 1
            if len(batch) >= chunk:
                flush()
                batch = []
        if batch:
            flush()
    cols = KEYS + ["off_lag_min"] + [f"{p}_{k}{s}" for k in MARKS for p, s in (("seen", ""), ("age", "_min"))]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    df = df.drop_duplicates(KEYS, keep="last")
    rep["runners"] = int(len(df))
    rep["markets"] = int(df["market_id"].nunique())
    return df, rep


# ---------------------------------------------------------------------------------------------------- one row a runner

def _market_int(s: pd.Series) -> pd.Series:
    """'1.234567' or 234567 -> 234567 (the price files' and the M0 file's market id)."""
    return pd.to_numeric(s.astype(str).str.replace(r"^1\.", "", regex=True), errors="coerce").astype("Int64")


def _named(s: pd.Series, pattern: re.Pattern) -> pd.Series:
    return s.map(lambda x: isinstance(x, str) and bool(pattern.search(x))).astype(bool)


def us_rows(table: pd.DataFrame) -> pd.DataFrame:
    """The US rows of one horse_racing_win table."""
    return table[table["country"].isin(config.COUNTRIES)].copy()


def build(hist: pd.DataFrame, oos: pd.DataFrame | None, ages: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """US WIN rows of the historic tables -> one row a runner that ran (status WINNER or LOSER, with a BSP), with
    M0's chance and the track name from the M0 file, the price ages from the bundle, and the market's kind. Every
    row set aside is counted; nothing is estimated."""
    h = hist.copy()
    rep: dict = {"rows_in": int(len(h)), "markets_in": int(h["market_id"].nunique()),
                 "duplicate_market_selection": int(h.duplicated(KEYS).sum())}
    h = h.drop_duplicates(KEYS, keep="last")
    for c in ["bsp", "won"] + [f"ltp_{k}" for k in MARKS]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    rep["rows_with_bsp"] = int((h["bsp"] > 1).sum())
    rep["census_check"] = {k: {"census": v, "here": rep[n], "agrees": rep[n] == v} for k, v, n in (
        ("markets", CENSUS["markets"], "markets_in"), ("runner_rows", CENSUS["runner_rows"], "rows_in"),
        ("runners_with_bsp", CENSUS["runners_with_bsp"], "rows_with_bsp"))}
    ran = h["runner_status"].isin(RAN)
    # Betfair writes a BSP of "Infinity" where nothing was matched at the SP: a price above 1 that is no price
    priced = (h["bsp"] > 1) & np.isfinite(h["bsp"])
    rep["rows_with_an_infinite_bsp"] = int(np.isinf(h["bsp"]).sum())
    rep["rows_dropped"] = {"not a runner (status not WINNER or LOSER)": int((~ran).sum()),
                           "ran without a usable BSP (none, or infinite)": int((ran & ~priced).sum())}
    unpriced = h.loc[ran & ~priced, "market_id"].unique()         # a race with a starter the BSP does not price
    #: a runner taken out after it had traded: its price was in the book the others' prices were struck against
    for k in MARKS:
        rep.setdefault("removed_runners_with_a_price", {})[k] = int((~ran & (h[f"ltp_{k}"] > 1)).sum())
    late = h.loc[~ran & (h["ltp_t_1"] > 1), "market_id"].unique()
    h = h[ran & priced].copy()
    h["removed_after_t_1"] = h["market_id"].isin(late)
    h["starter_without_bsp"] = h["market_id"].isin(unpriced)
    rep["markets_with_a_starter_without_a_usable_bsp"] = int(h.loc[h["starter_without_bsp"], "market_id"].nunique())
    rep["rows_out"] = int(len(h))
    rep["markets_out"] = int(h["market_id"].nunique())
    rep["rows_in_minus_out_equals_dropped"] = (rep["rows_in"] - rep["duplicate_market_selection"] - rep["rows_out"]
                                               == sum(rep["rows_dropped"].values()))
    h["market_key"] = h["market_id"].astype(str)
    h["market_id"] = _market_int(h["market_id"])
    h["selection_id"] = pd.to_numeric(h["selection_id"], errors="coerce").astype("Int64")
    off = pd.to_datetime(h["market_time"], errors="coerce", utc=True)
    h["date"] = off.dt.strftime("%Y-%m-%d")
    h["month"] = off.dt.strftime("%Y-%m")
    rep["dates"] = [str(h["date"].min()), str(h["date"].max())]
    rep["nulls"] = {c: int(h[c].isna().sum()) for c in ("market_id", "selection_id", "date", "bsp", "won")}

    if oos is not None and len(oos):
        o = oos[[c for c in KEYS + ["track", MODEL, "won", "bsp"] if c in oos]].copy()
        o["market_id"], o["selection_id"] = _market_int(o["market_id"]), o["selection_id"].astype("Int64")
        rep["oos_duplicate_market_selection"] = int(o.duplicated(KEYS).sum())
        o = o.drop_duplicates(KEYS, keep="first").rename(columns={"won": "won_m0_file", "bsp": "bsp_m0_file"})
        h = h.merge(o, on=KEYS, how="left", validate="one_to_one")
    for c in ("track", MODEL, "won_m0_file", "bsp_m0_file"):
        if c not in h:
            h[c] = np.nan
    h["has_m0"] = h[MODEL] > 0
    track = h.groupby("market_id")["track"].transform("first")              # the market's name in the M0 file
    in_file = h.groupby("market_id")["has_m0"].transform("any")
    named = _named(track, BREED_RE) | _named(h["venue"], BREED_RE) | _named(h["market_name"], config.HARNESS_RE)
    h["track"] = track
    h["kind"] = np.where(named, OTHER_BREED, np.where(in_file, THOROUGHBRED, NO_MODEL))
    rep["m0_join"] = {"runners": int(len(h)), "runners_with_m0": int(h["has_m0"].sum()),
                      "markets_with_m0_on_every_runner": int(h.groupby("market_id")["has_m0"].all().sum()),
                      "markets_with_m0_on_some_runner": int(h.groupby("market_id")["has_m0"].any().sum())}
    both = h["won_m0_file"].notna()
    rep["m0_join"]["result_agrees_with_m0_file"] = [int((h.loc[both, "won"] == h.loc[both, "won_m0_file"]).sum()),
                                                    int(both.sum())]
    rep["by_kind"] = {k: {"markets": int(g["market_id"].nunique()), "runners": int(len(g))}
                      for k, g in h.groupby("kind")}

    if ages is not None and len(ages):
        a = ages.copy()
        a["market_id"], a["selection_id"] = _market_int(a["market_id"]), a["selection_id"].astype("Int64")
        a = a.drop_duplicates(KEYS, keep="last").assign(in_bundle_pass=True)
        h = h.merge(a, on=KEYS, how="left", validate="one_to_one")
        rep["ages_join"] = {"runners": int(len(h)), "runners_found_in_the_bundle_pass": int(h["in_bundle_pass"].eq(True).sum())}
        h = h.drop(columns="in_bundle_pass")
        for k in MARKS:
            have = h[f"ltp_{k}"] > 1
            same = have & ((h[f"seen_{k}"] - h[f"ltp_{k}"]).abs() < 1e-9)
            rep["ages_join"][k] = {"table_prices": int(have.sum()), "bundle_pass_agrees": int(same.sum())}
            h.loc[~same, f"age_{k}_min"] = np.nan                     # the age is of the very price in the table
    else:
        h["off_lag_min"] = np.nan
        for k in MARKS:
            h[f"age_{k}_min"] = np.nan
    return h.reset_index(drop=True), rep


def full_book(rows: pd.DataFrame, mark: str) -> pd.Series:
    """True on every runner of a market where each runner that ran has a last traded price at the mark."""
    return (rows[f"ltp_{mark}"] > 1).groupby(rows["market_id"]).transform("all")


def fresh_book(rows: pd.DataFrame, mark: str, minutes: float = FRESH_MIN) -> pd.Series:
    """full_book, and every one of those prices last changed within ``minutes`` of the mark."""
    ok = (rows[f"ltp_{mark}"] > 1) & (rows[f"age_{mark}_min"] <= minutes)
    return ok.groupby(rows["market_id"]).transform("all")


# ------------------------------------------------------------------------------------------------------------ step 1

def _r(x, n: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _coverage(g: pd.DataFrame) -> dict:
    out = {"markets": int(g["market_id"].nunique()), "runners": int(len(g))}
    per = g.groupby("market_id")
    for k in MARKS:
        have = g[f"ltp_{k}"] > 1
        out[f"runners_with_ltp_{k}"] = int(have.sum())
        out[f"share_runners_{k}"] = _r(have.mean())
        full = have.groupby(g["market_id"]).all()
        out[f"markets_full_book_{k}"] = int(full.sum())
        out[f"share_markets_full_book_{k}"] = _r(full.mean())
    out["markets_with_m0_on_every_runner"] = int(per["has_m0"].all().sum())
    return out


def _ages(g: pd.DataFrame) -> dict:
    out = {}
    for k in MARKS:
        a = g.loc[(g[f"ltp_{k}"] > 1), f"age_{k}_min"]
        n, a = int(len(a)), a.dropna()
        if not len(a):
            out[k] = {"runners_with_a_price": n, "with_an_age": 0}
            continue
        out[k] = {"runners_with_a_price": n, "with_an_age": int(len(a)),
                  "age_min_quantiles": {str(q): _r(a.quantile(q), 2) for q in AGE_QUANTILES},
                  "share_changed_within_min": {str(int(c)): _r((a <= c).mean()) for c in AGE_CUTS}}
    return out


def _ratio_by_band(g: pd.DataFrame, fresh: bool = False) -> dict:
    """The last traded price over the BSP at each mark, by band of the BSP (us/lay_study.py BANDS)."""
    from us.lay_study import BANDS
    out = {}
    for k in MARKS:
        x = g[g[f"ltp_{k}"] > 1]
        if fresh:
            x = x[x[f"age_{k}_min"] <= FRESH_MIN]
        if x.empty:
            out[k] = NONE
            continue
        ratio = x[f"ltp_{k}"] / x["bsp"]
        band = pd.cut(x["bsp"], BANDS, right=False).astype(str)
        t = {"all": {"runners": int(len(x)), "median_ltp_over_bsp": _r(ratio.median()),
                     "mean_log_ltp_over_bsp": _r(np.log(ratio).mean()), "share_ltp_under_bsp": _r((ratio < 1).mean())}}
        groups = ratio.groupby(band).groups
        for b in [str(i) for i in pd.IntervalIndex.from_breaks(BANDS, closed="left")]:
            if b not in groups:
                continue
            r = ratio.loc[groups[b]]
            t[b] = {"runners": int(len(r)), "median_ltp_over_bsp": _r(r.median()),
                    "mean_log_ltp_over_bsp": _r(np.log(r).mean()), "share_ltp_under_bsp": _r((r < 1).mean())}
        out[k] = t
    return out


def fold_counts(rows: pd.DataFrame, windows: dict = WINDOWS) -> dict:
    """The races each registered fold would hold at each mark: thoroughbred, every runner with a last traded price
    and an M0 chance. Dates and prices only: no result is read."""
    t = rows[(rows["kind"] == THOROUGHBRED) & ~rows["starter_without_bsp"]]
    every_m0 = t.groupby("market_id")["has_m0"].transform("all")
    out = {}
    for k in READ_MARKS:
        s = t[full_book(t, k) & every_m0]
        f = t[fresh_book(t, k) & every_m0]
        out[k] = {"races": int(s["market_id"].nunique()), "runners": int(len(s)),
                  "races_with_a_runner_removed_after_t_1": int(s.loc[s["removed_after_t_1"], "market_id"].nunique()),
                  "races_every_price_fresh": int(f["market_id"].nunique())}
        for name, (lo, hi) in windows.items():
            w = s[(s["date"] >= lo) & (s["date"] <= hi)]
            wf = f[(f["date"] >= lo) & (f["date"] <= hi)]
            out[k][name] = {"dates": [lo, hi], "races": int(w["market_id"].nunique()), "runners": int(len(w)),
                            "races_every_price_fresh": int(wf["market_id"].nunique())}
    return out


def step1(rows: pd.DataFrame) -> dict:
    """The descriptive tables. Reads prices, ages, dates and names; never the result column."""
    t = rows[rows["kind"] == THOROUGHBRED]
    out: dict = {"all_us": _coverage(rows), "by_kind": {k: _coverage(g) for k, g in rows.groupby("kind")},
                 "thoroughbred_by_month": {m: _coverage(g) for m, g in sorted(t.groupby("month"))},
                 "thoroughbred_by_track": dict(sorted(((str(k), _coverage(g)) for k, g in t.groupby("track")),
                                                      key=lambda kv: -kv[1]["markets"])),
                 "set_aside_by_name": dict(sorted(
                     ((f"{tr} | {ve}", int(g["market_id"].nunique()))
                      for (tr, ve), g in rows[rows["kind"] == OTHER_BREED].groupby(
                          [rows["track"].fillna("-").astype(str), rows["venue"].fillna("-").astype(str)])), key=lambda kv: -kv[1])),
                 "venues_not_in_the_m0_file": dict(sorted(
                     ((str(v), int(g["market_id"].nunique()))
                      for v, g in rows[rows["kind"] == NO_MODEL].groupby(rows["venue"].fillna("-").astype(str))), key=lambda kv: -kv[1]))}
    # Betfair's market names, digits struck out, and the venues whose names give a distance in yards: the only sign
    # of a quarter-horse or mixed card the tables hold when the track name does not say so
    names = t.drop_duplicates("market_id")
    shape = names["market_name"].fillna("-").astype(str).str.replace(r"\d+", "#", regex=True)
    out["thoroughbred_market_name_shapes"] = {k: int(v) for k, v in shape.value_counts().head(40).items()}
    yards = names[_named(names["market_name"], YARDS_RE)]
    out["thoroughbred_markets_named_in_yards"] = {
        "markets": int(len(yards)), "of": int(len(names)),
        "by_track": {str(k): int(v) for k, v in yards["track"].value_counts().head(25).items()}}
    out["staleness_thoroughbred"] = _ages(t)
    out["ltp_over_bsp_thoroughbred"] = _ratio_by_band(t)
    out["ltp_over_bsp_thoroughbred_fresh_prices"] = _ratio_by_band(t, fresh=True)
    fb = {}
    n = int(t["market_id"].nunique())
    for k in MARKS:
        full, fresh = full_book(t, k), fresh_book(t, k)
        fb[k] = {"thoroughbred_markets": n, "every_runner_has_a_price": int(t.loc[full, "market_id"].nunique()),
                 "share": _r(t.loc[full, "market_id"].nunique() / max(n, 1)),
                 f"and_every_price_changed_within_{int(FRESH_MIN)}_min": int(t.loc[fresh, "market_id"].nunique()),
                 "share_fresh": _r(t.loc[fresh, "market_id"].nunique() / max(n, 1))}
    out["full_book_proxy"] = fb
    lag = t.groupby("market_id")["off_lag_min"].first()
    have = lag.dropna()
    out["off_lag_thoroughbred"] = {"markets": int(len(lag)), "markets_with_an_in_play_time": int(len(have))}
    if len(have):
        out["off_lag_thoroughbred"].update(
            minutes_after_scheduled_off_quantiles={str(q): _r(have.quantile(q), 2) for q in AGE_QUANTILES},
            share_off_before_the_scheduled_time=_r((have < 0).mean()),
            share_off_more_than_min_late={str(c): _r((have > c).mean()) for c in (1, 2, 5, 10)})
    out["registered_fold_sizes"] = fold_counts(rows)
    return out


def step1_markdown(rep: dict) -> str:
    s, b = rep["step1"], rep["build"]
    out = [f"US late book, step 1 (descriptive; built {rep['built_at']}).", "",
           f"US WIN rows in the tables: {b['rows_in']:,} in {b['markets_in']:,} markets; runners that ran with a BSP: "
           f"{b['rows_out']:,} in {b['markets_out']:,} markets ({b['dates'][0]} to {b['dates'][1]}).", ""]
    out += ["| kind | markets | runners | T-60 | T-15 | T-1 | full book T-15 | full book T-1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in s["by_kind"].items():
        out.append(f"| {k} | {v['markets']:,} | {v['runners']:,} | {v['share_runners_t_60']:.1%} | "
                   f"{v['share_runners_t_15']:.1%} | {v['share_runners_t_1']:.1%} | "
                   f"{v['share_markets_full_book_t_15']:.1%} | {v['share_markets_full_book_t_1']:.1%} |")
    out += ["", "Thoroughbred, by month (share of runners with a last traded price; share of markets with one on every runner):", "",
            "| month | markets | runners | T-60 | T-15 | T-1 | full book T-15 | full book T-1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, v in s["thoroughbred_by_month"].items():
        out.append(f"| {m} | {v['markets']:,} | {v['runners']:,} | {v['share_runners_t_60']:.1%} | "
                   f"{v['share_runners_t_15']:.1%} | {v['share_runners_t_1']:.1%} | "
                   f"{v['share_markets_full_book_t_15']:.1%} | {v['share_markets_full_book_t_1']:.1%} |")
    out += ["", "Age of the price at the mark, thoroughbred (minutes since it last changed):", "",
            "| mark | prices with an age | 10% | 25% | median | 75% | 90% | within 1 min | within 5 | within 15 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in s["staleness_thoroughbred"].items():
        if not v.get("with_an_age"):
            out.append(f"| {k} | 0 | - | - | - | - | - | - | - | - |")
            continue
        q, c = v["age_min_quantiles"], v["share_changed_within_min"]
        out.append(f"| {k} | {v['with_an_age']:,} | {q['0.1']} | {q['0.25']} | {q['0.5']} | {q['0.75']} | {q['0.9']} | "
                   f"{c['1']:.1%} | {c['5']:.1%} | {c['15']:.1%} |")
    out += ["", "Median last traded price over the BSP, thoroughbred, by BSP band:", ""]
    bands = [b_ for b_ in next((v for v in s["ltp_over_bsp_thoroughbred"].values() if isinstance(v, dict)), {})]
    out += ["| BSP band | " + " | ".join(f"{k} n | {k} median" for k in MARKS) + " |", "|---|" + "---:|---:|" * len(MARKS)]
    for band in bands:
        cells = []
        for k in MARKS:
            v = s["ltp_over_bsp_thoroughbred"][k]
            c = v.get(band) if isinstance(v, dict) else None
            cells += [f"{c['runners']:,}", f"{c['median_ltp_over_bsp']:.3f}"] if c else ["-", "-"]
        out.append(f"| {band} | " + " | ".join(cells) + " |")
    lag = s["off_lag_thoroughbred"]
    if "minutes_after_scheduled_off_quantiles" in lag:
        q = lag["minutes_after_scheduled_off_quantiles"]
        out += ["", f"Minutes from the scheduled off to in play, thoroughbred ({lag['markets_with_an_in_play_time']:,} markets): "
                    f"10% {q['0.1']}, 25% {q['0.25']}, median {q['0.5']}, 75% {q['0.75']}, 90% {q['0.9']}."]
    fb = s["full_book_proxy"]
    out += ["", "Markets with a price on every runner, and with every one of those prices changed within 5 minutes:", "",
            "| mark | thoroughbred markets | every runner priced | share | every price fresh | share |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in fb.items():
        out.append(f"| {k} | {v['thoroughbred_markets']:,} | {v['every_runner_has_a_price']:,} | {v['share']:.1%} | "
                   f"{v[f'and_every_price_changed_within_{int(FRESH_MIN)}_min']:,} | {v['share_fresh']:.1%} |")
    out += ["", "Registered fold sizes (no result read):", "", "```", json.dumps(s["registered_fold_sizes"], indent=1), "```", ""]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------------------ step 2

def sample(rows: pd.DataFrame, mark: str, fresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """The races of a read at one mark: thoroughbred, every runner that ran has a last traded price at the mark and
    an M0 chance. p_bsp, p_ltp and p_m0 are normalised within the race over those runners."""
    t = rows[rows["kind"] == THOROUGHBRED]
    n = int(t["market_id"].nunique())
    whole = ~t["starter_without_bsp"]
    full = full_book(t, mark)
    every_m0 = t.groupby("market_id")["has_m0"].transform("all")
    keep = whole & full & every_m0
    rep = {"thoroughbred_races": n,
           "dropped_races": {"a starter without a usable BSP": int(t.loc[~whole, "market_id"].nunique()),
                             "a runner without a last traded price at the mark":
                                 int(t.loc[whole & ~full, "market_id"].nunique()),
                             "a runner without an M0 chance": int(t.loc[whole & full & ~every_m0, "market_id"].nunique())}}
    if fresh:
        fr = fresh_book(t, mark)
        rep["dropped_races"][f"a price older than {int(FRESH_MIN)} minutes, or of unknown age"] = int(
            t.loc[keep & ~fr, "market_id"].nunique())
        keep = keep & fr
    d = t[keep].copy()
    for name, src in (("p_bsp", 1.0 / d["bsp"]), ("p_ltp", 1.0 / d[f"ltp_{mark}"]), ("p_m0", d[MODEL])):
        d[name] = src / src.groupby(d["market_id"]).transform("sum")
    if len(d) and not np.isfinite(np.log(d[["p_bsp", "p_ltp", "p_m0"]].to_numpy(dtype=float))).all():
        raise ValueError("a chance in the sample is not a finite number above zero")
    rep["races_out"] = int(d["market_id"].nunique())
    rep["runners_out"] = int(len(d))
    rep["races_in_minus_out_equals_dropped"] = n - rep["races_out"] == sum(rep["dropped_races"].values())
    rep["races_with_a_runner_removed_after_t_1"] = int(d.loc[d["removed_after_t_1"], "market_id"].nunique())
    return d, rep


def _fold(d: pd.DataFrame, r) -> pd.DataFrame:
    return d[(d["date"] >= r[0]) & (d["date"] <= r[1])]


def _blend_log(a: float, b: float, la: np.ndarray, lb: np.ndarray, g: np.ndarray, G: int) -> np.ndarray:
    """log of p ~ p_ltp^a x p_m0^b normalised within the race."""
    z = a * la + b * lb
    zmax = np.full(G, -np.inf)
    np.maximum.at(zmax, g, z)
    return z - zmax[g] - np.log(np.bincount(g, np.exp(z - zmax[g]), G))[g]


def fit_blend(d: pd.DataFrame, with_model: bool = True) -> tuple[float, float]:
    """The exponents (a, b) of p_ltp^a x p_m0^b that minimise the mean absolute error of log chance against the BSP
    (the scored measure itself). with_model False fixes b at zero: the price alone, rescaled."""
    from scipy.optimize import minimize
    g = pd.factorize(d["market_id"])[0]
    G = int(g.max()) + 1
    la, lb, y = np.log(d["p_ltp"].to_numpy()), np.log(d["p_m0"].to_numpy()), np.log(d["p_bsp"].to_numpy())
    if with_model:
        r = minimize(lambda th: float(np.abs(_blend_log(th[0], th[1], la, lb, g, G) - y).mean()), x0=[1.0, 0.0],
                     method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9})
        return float(r.x[0]), float(r.x[1])
    r = minimize(lambda th: float(np.abs(_blend_log(th[0], 0.0, la, lb, g, G) - y).mean()), x0=[1.0],
                 method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9})
    return float(r.x[0]), 0.0


def blend_error(d: pd.DataFrame, a: float, b: float) -> np.ndarray:
    """|log p_blend - log p_bsp| a runner."""
    g = pd.factorize(d["market_id"])[0]
    G = int(g.max()) + 1
    return np.abs(_blend_log(a, b, np.log(d["p_ltp"].to_numpy()), np.log(d["p_m0"].to_numpy()), g, G)
                  - np.log(d["p_bsp"].to_numpy()))


def forecast_test(d: pd.DataFrame, spec: dict) -> dict:
    """(a) The BSP forecast. Fitted on the fit fold, scored on the score fold: the blend against the price as it
    stands and against the price with its own fitted exponent. No result is read."""
    from au.model import _race_boot                          # import only: the 90% whole-race bootstrap
    f1, f2 = _fold(d, spec["fit"]), _fold(d, spec["score"])
    out = {"fit_fold": {"dates": spec["fit"], "races": int(f1["market_id"].nunique()), "runners": int(len(f1))},
           "score_fold": {"dates": spec["score"], "races": int(f2["market_id"].nunique()), "runners": int(len(f2))},
           "min_score_races": int(spec["min_score_races"])}
    if f1.empty or f2.empty:
        out["verdict"] = "no data found: a fold is empty"
        return out
    a0, _ = fit_blend(f1, with_model=False)
    a, b = fit_blend(f1)
    s = pd.DataFrame({"market_id": f2["market_id"].to_numpy(), "e_ltp": blend_error(f2, 1.0, 0.0),
                      "e_ltp_rescaled": blend_error(f2, a0, 0.0), "e_blend": blend_error(f2, a, b),
                      "e_m0": blend_error(f2, 0.0, 1.0), "e_uniform": blend_error(f2, 0.0, 0.0)})
    s["d_vs_ltp"] = s["e_blend"] - s["e_ltp"]
    s["d_vs_rescaled"] = s["e_blend"] - s["e_ltp_rescaled"]
    ci1 = _race_boot(s, "d_vs_ltp", n=BOOT_N, seed=BOOT_SEED)
    ci2 = _race_boot(s, "d_vs_rescaled", n=BOOT_N, seed=BOOT_SEED)
    out["exponents"] = {"price_alone_a0": round(a0, 4), "blend_a_price": round(a, 4), "blend_b_m0": round(b, 4)}
    out["fit_fold_mae"] = {"ltp_as_it_stands": _r(blend_error(f1, 1.0, 0.0).mean(), 5),
                           "ltp_rescaled": _r(blend_error(f1, a0, 0.0).mean(), 5),
                           "blend": _r(blend_error(f1, a, b).mean(), 5)}
    out["score_fold_mae"] = {"ltp_as_it_stands": _r(s["e_ltp"].mean(), 5), "ltp_rescaled": _r(s["e_ltp_rescaled"].mean(), 5),
                             "blend": _r(s["e_blend"].mean(), 5), "m0_alone": _r(s["e_m0"].mean(), 5),
                             "uniform": _r(s["e_uniform"].mean(), 5)}
    out["blend_minus_ltp"] = {"mae": _r(s["d_vs_ltp"].mean(), 6), "ci90": [_r(ci1[0], 6), _r(ci1[1], 6)]}
    out["blend_minus_ltp_rescaled"] = {"mae": _r(s["d_vs_rescaled"].mean(), 6), "ci90": [_r(ci2[0], 6), _r(ci2[1], 6)]}
    out["bootstrap"] = {"n": BOOT_N, "seed": BOOT_SEED, "unit": "whole races"}
    if out["score_fold"]["races"] < out["min_score_races"]:
        out["verdict"] = "underpowered"
    elif ci1[1] < 0 and ci2[1] < 0 and b > 0:
        out["verdict"] = "pass"
    else:
        out["verdict"] = "fail"
    return out


WHITELIST = ("p_ltp", "p_m0")


def winner_test(d: pd.DataFrame, spec: dict) -> dict:
    """(b) The winner: us/benter.py's conditional logit, stage A log p_ltp, stage B log p_ltp + log p_m0, fitted on
    the fit fold and scored on the score fold; races with exactly one winner."""
    from au.model import _race_boot                          # import only
    from us import benter
    winners = (d["won"] == 1).astype(int).groupby(d["market_id"]).transform("sum")
    out: dict = {"races_in": int(d["market_id"].nunique()),
                 "dropped_races": {"not exactly one winner": int(d.loc[winners != 1, "market_id"].nunique())}}
    d = d[winners == 1]
    f1, f2 = _fold(d, spec["fit"]), _fold(d, spec["score"])
    out.update(fit_fold={"dates": spec["fit"], "races": int(f1["market_id"].nunique()), "runners": int(len(f1))},
               score_fold={"dates": spec["score"], "races": int(f2["market_id"].nunique()), "runners": int(len(f2))},
               min_score_races=int(spec["min_score_races"]))
    if f1.empty or f2.empty:
        out["verdict"] = "no data found: a fold is empty"
        return out
    cols = ["p_ltp", "p_m0"]
    a = benter.fit(f1, cols[:1], WHITELIST)
    b = benter.fit(f1, cols, WHITELIST)
    la = benter.winner_logloss(f2, cols[:1], a["coef"], WHITELIST)
    lb = benter.winner_logloss(f2, cols, b["coef"], WHITELIST)
    s = la.merge(lb, on="market_id", suffixes=("_a", "_b"))
    s["d_ll"] = s["ll_b"] - s["ll_a"]
    lo, hi = _race_boot(s, "d_ll", n=BOOT_N, seed=BOOT_SEED)
    won = f2["won"] == 1
    out["stage_a"] = {"beta_ltp": round(a["coef"][0], 4), "se": round(a["se"][0], 4),
                      "fit_logloss": round(a["logloss"], 5), "score_logloss": round(float(s["ll_a"].mean()), 5)}
    out["stage_b"] = {"coef": {c: round(v, 4) for c, v in zip(cols, b["coef"])},
                      "se": {c: round(v, 4) for c, v in zip(cols, b["se"])},
                      "fit_logloss": round(b["logloss"], 5), "score_logloss": round(float(s["ll_b"].mean()), 5)}
    out["delta_logloss_per_race"] = round(float(s["d_ll"].mean()), 6)
    out["ci90"] = [round(lo, 6), round(hi, 6)]
    out["bootstrap"] = {"n": BOOT_N, "seed": BOOT_SEED, "unit": "whole races"}
    out["descriptive"] = {"score_logloss_ltp_as_it_stands": round(float(-np.log(f2.loc[won, "p_ltp"]).mean()), 5),
                          "score_logloss_bsp_as_it_stands": round(float(-np.log(f2.loc[won, "p_bsp"]).mean()), 5),
                          "score_logloss_m0_alone": round(float(-np.log(f2.loc[won, "p_m0"]).mean()), 5)}
    if out["score_fold"]["races"] < out["min_score_races"]:
        out["verdict"] = "underpowered"
    elif hi < 0 and b["coef"][1] > 0:
        out["verdict"] = "pass"
    else:
        out["verdict"] = "fail"
    return out


# ------------------------------------------------------------------------------------------------------------ step 3

def drift(d: pd.DataFrame, bins: int = 5) -> dict:
    """The move from the last traded price to the BSP by fifth of the disagreement between M0 and the price.
    disagreement = log(p_m0 / p_ltp) (above zero: M0 makes the horse likelier than the price does); move =
    log(p_bsp / p_ltp) (above zero: the horse shortened into the BSP). Descriptive: no result, no P&L."""
    if d.empty:
        return {"runners": 0}
    x = pd.DataFrame({"dis": np.log(d["p_m0"] / d["p_ltp"]).to_numpy(), "move": np.log(d["p_bsp"] / d["p_ltp"]).to_numpy()})
    x["q"] = pd.qcut(x["dis"].rank(method="first"), bins, labels=False) + 1
    slope = float(np.polyfit(x["dis"], x["move"], 1)[0])
    out = {"runners": int(len(x)), "races": int(d["market_id"].nunique()),
           "slope_of_move_on_disagreement": _r(slope), "by_fifth": {}}
    for q, g in x.groupby("q"):
        out["by_fifth"][str(int(q))] = {
            "runners": int(len(g)), "median_disagreement": _r(g["dis"].median()), "mean_move": _r(g["move"].mean()),
            "median_move": _r(g["move"].median()),
            "share_moved_toward_m0": _r((np.sign(g["move"]) == np.sign(g["dis"])).mean())}
    return out


DRIFT_CAVEAT = ("A last traded price sits on one side of the spread and may be minutes old, so it carries noise the "
                "BSP does not. Noise in the price moves the disagreement and the move the same way, whatever the "
                "forecast: a price printed too long looks 'under-rated by M0' and then 'shortens'. A slope above "
                "zero is therefore expected from the spread alone and is not evidence that a price could have been "
                "taken; the spread and the size on offer are not in the BASIC files. No P&L is claimed.")


def read(rows: pd.DataFrame, spec: dict) -> dict:
    """The registered read: (a) and (b) at the primary mark, then the secondary; the fresh-price rider and the
    drift table beside them, descriptive."""
    out: dict = {"marks": {}, "judged": {}}
    for i, mark in enumerate(READ_MARKS):
        d, rep = sample(rows, mark)
        res = {"role": "primary" if i == 0 else "secondary (reported, not judged)", "sample": rep,
               "a_bsp_forecast": forecast_test(d, spec), "b_winner": winner_test(d, spec)}
        out["marks"][mark] = res
        if i == 0:
            out["judged"] = {"a_bsp_forecast": res["a_bsp_forecast"]["verdict"], "b_winner": res["b_winner"]["verdict"]}
    return out


def riders(rows: pd.DataFrame, spec: dict) -> dict:
    """Descriptive, not judged: the same two measures on races where every price is fresh, and the drift table."""
    out: dict = {"fresh_prices": {}, "drift": {"caveat": DRIFT_CAVEAT}}
    for mark in READ_MARKS:
        d, _ = sample(rows, mark)
        out["drift"][mark] = {"all": drift(d), "score_fold": drift(_fold(d, spec["score"]))}
        f, rep = sample(rows, mark, fresh=True)
        out["drift"][mark]["every_price_fresh_score_fold"] = drift(_fold(f, spec["score"]))
        fa, fb = forecast_test(f, spec), winner_test(f, spec)
        for r in (fa, fb):
            r["verdict"] = f"descriptive (not judged); by the registered rule it would read: {r['verdict']}"
        out["fresh_prices"][mark] = {"sample": rep, "a_bsp_forecast": fa, "b_winner": fb}
    return out


# -------------------------------------------------------------------------------------------------------------- the CLI

def load(store, bundle: str | None, tmp: str) -> tuple[pd.DataFrame, dict]:
    """The tables, the M0 file and (bundle 's3' or a path) the price ages -> build()."""
    tables = sorted(k for k in store.listing("betfair_historic/") if TABLE_RE.fullmatch(k))
    if not tables:
        raise SystemExit(f"{NONE}: no horse_racing_win table in the store")
    hist = pd.concat([us_rows(store.get_parquet(k)) for k in tables], ignore_index=True)
    oos = store.get_parquet(OOS_KEY)
    src: dict = {"tables": tables, "m0_file": store.where(OOS_KEY) if oos is not None else NONE}
    if oos is not None:
        src["m0_file_rows"] = int(len(oos))
        src["m0_file_dates"] = [str(oos["meeting_date"].min()), str(oos["meeting_date"].max())]
    ages = None
    if bundle:
        path = bundle
        if bundle == "s3":
            path = str(Path(tmp) / "bundle.tar")
            store.s3.download_file(store.bucket, BUNDLE_KEY, path)
            src["bundle"] = f"s3://{store.bucket}/{BUNDLE_KEY}"
        ages, src["bundle_pass"] = stream_bundle(path)
        if bundle == "s3":
            Path(path).unlink(missing_ok=True)
    rows, rep = build(hist, oos, ages)
    rep["sources"] = src
    return rows, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--step1", action="store_true", help="the descriptive tables; no result is read")
    mode.add_argument("--read", action="store_true", help="the registered read (needs --tag), once")
    ap.add_argument("--tag", help="the ledger tag of the registered read")
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--bundle", help="'s3' or a local tar: read the price ages from the bundle (about 4.4 GB)")
    ap.add_argument("--store-root", help="a local folder in place of S3 (tests)")
    ap.add_argument("--tmp", default=".")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    spec = None
    if a.read:
        from us import benter
        if not a.tag:
            raise SystemExit("--read needs --tag")
        benter.read_guard()
        spec = benter.spec_for_read(a.tag, a.ledger)          # before anything is loaded
        rep.update(mode="read", tag=a.tag, spec=spec)
    from sources.common import Store
    rows, rep["build"] = load(Store(a.store_root) if a.store_root else Store(), a.bundle, a.tmp)
    if a.step1:
        rep.update(mode="step1", ledger_tag="us-latebook-step1-1205")
        rep["step1"] = step1(rows.drop(columns=["won", "won_m0_file"]))      # the tables cannot read a result
        (out / "us_latebook_step1.json").write_text(json.dumps(rep, indent=1, default=str))
        (out / "us_latebook_step1.md").write_text(step1_markdown(rep))
        print(json.dumps({k: v for k, v in rep["step1"].items() if k in ("by_kind", "full_book_proxy",
                                                                           "registered_fold_sizes")}, indent=1))
        return 0
    rep["read"] = read(rows, spec)
    (out / "us_latebook_read.json").write_text(json.dumps(rep, indent=1, default=str))     # the judged part, first
    try:
        rep["riders"] = riders(rows, spec)
    except Exception as exc:                                  # a rider cannot cost the registered result
        rep["riders"] = {"error": repr(exc)}
    (out / "us_latebook_read.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["read"], indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Our own price impact on the Betfair SP: the SP lay's runners against the runners it did not lay (read-only,
descriptive: 0 trials, nothing registered, nothing traded).

Since 21 Nov 2026 greyhound/sp_lay.py lays the forward test's lay_bottom10 picks at the SP (MARKET_ON_CLOSE, GBP50 of
liability each) in the WIN and PLACE markets, about ten minutes before the off. An SP lay joins the SP auction's lay
side; if the auction's SP lays outweigh its SP backs, the surplus is matched against the exchange's unmatched money,
so our own lay can move the SP itself. This asks how far the SP of a dog we laid moved from its price when we laid it,
against dogs we did not lay.

For each live day (the first, 21 Nov 2026, to the last day with books):

- **The runners**: every GB greyhound WIN and PLACE runner in the recorder's catalogue. Each race has a reference
  time: the time of our first lay in the race (the ledger, S3 sources/greyhound/sp_lay/live/<day>/ledger.csv), else
  the off less the median lead of the live lays (about ten minutes).
- **The prices**: the book at the reference time (the last pre-off poll at or before it, at most ``MAX_AGE`` seconds
  old: back, lay and their mid) and the last pre-off poll, from the recorder's books (betfair_recorder.py
  ``_read_day_csv(day, "books_greyhound.csv")``, the delayed key polled every minute near the off) and, with
  ``--books recorder,live``, also the live-key books (greyhound/book_record.py, ``books_greyhound_live.csv``); the
  SP (the books' ``sp_actual``, read after the off; else the stream's settled market definition).
- **The drift**: log(SP / mid at the reference time); beside it log(SP / last pre-off mid) and the move before the
  off, log(last mid / mid at the reference time).
- **The groups**: ``laid`` (a lay of ours sent, ledger PENDING or UNKNOWN), ``same_race`` (the same market, not laid),
  ``other_race`` (a race where we laid nothing in any market); the served picks never laid on live days; and the
  same model's picks on days before the first lay where the forward test has a served file (``served/``, else the
  rehearsal's ``served_dry/``): no data found where there is none.
- **The comparison**: the mean drift of the laid runners less the controls' mean, the controls weighted to the laid
  runners' mix of price bands (the mid at the reference time: a price fixed before our lay; the SP band is shown too,
  but it conditions on the outcome), each kind (win, place) apart; a 90% interval by bootstrap over days (days drawn
  together when both groups share them, apart when they do not).
- **The SP pool**: whether the books carry the SP money (``sp_back_taken``, ``sp_lay_taken``: the 21 Nov screen found
  them always 0 in the recorder's books) and, from the Exchange Stream (greyhound/stream_record.py, S3
  betfair_stream/greyhound/<day>/, field SP_TRADED: ``spb`` SP backs by stake, ``spl`` SP lays by liability, as
  research/greyhound/close_lab.py reads them), each runner's SP backs and lays 30 s before our lay, 60 s after it
  (our GBP50 should show in ``spl``) and at the last open book, and our lay's share of the SP lays.

Writes ``<out>/runners.csv``, ``report.json``, ``report.md``.

    python -m research.greyhound.sp_lay_impact --out out/study
    python -m research.greyhound.sp_lay_impact --from 2026-11-21 --to 2026-11-29 --books recorder,live --out out/study
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FIRST_LIVE_DAY = "2026-11-21"
LEDGER = "greyhound/sp_lay/live/{day}/ledger.csv"
SERVED = "greyhound/sp_offset/{folder}/{day}.csv"
RULE = "lay_bottom10"
BOOKS = {"recorder": ("books_greyhound.csv", "markets_greyhound.csv"),
         "live": ("books_greyhound_live.csv", "markets_greyhound_live.csv")}
MAX_AGE = 120.0                  # seconds: a poll older than this at the reference time is no price
MAX_SPREAD = 1.3                 # lay / back above this: no mid (a book too thin to read)
DEFAULT_LEAD = 600.0             # seconds before the off, when no lay gives the median lead (sp_lay place_from)
BANDS = {"win": (1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 1000.0), "place": (1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 1000.0)}
BEFORE, AFTER = 30.0, 60.0       # the stream's SP pool this long before and after the reference time
N_BOOT = 2000


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _utc(s) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


# --------------------------------------------------------------------------------------------------------------------
# The frames (pure)
# --------------------------------------------------------------------------------------------------------------------

def lays_frame(led: pd.DataFrame | None) -> pd.DataFrame:
    """The lays sent (ledger action ``lay``, status PENDING or UNKNOWN): kind, market, selection, when, liability."""
    cols = ["kind", "market_id", "selection_id", "t_lay", "liability"]
    if led is None or not len(led) or "action" not in led:
        return pd.DataFrame(columns=cols)
    x = led[(led.action.astype(str) == "lay") & led.status.astype(str).isin(["PENDING", "UNKNOWN"])].copy()
    if not len(x):
        return pd.DataFrame(columns=cols)
    kind = x["kind"] if "kind" in x else pd.Series("win", index=x.index)
    x["kind"] = kind.fillna("win").astype(str).replace({"": "win", "nan": "win"})
    x["market_id"] = x.market_id.astype(str)
    x["selection_id"] = _num(x.selection_id)
    x["t_lay"] = _utc(x.time_utc)
    x["liability"] = _num(x.liability)
    x = x.dropna(subset=["selection_id", "t_lay"])
    x["selection_id"] = x.selection_id.astype("int64")
    return x[cols].sort_values("t_lay").drop_duplicates(["market_id", "selection_id"]).reset_index(drop=True)


def catalogue(markets: pd.DataFrame | None, countries=("GB",)) -> pd.DataFrame:
    """One row a runner of the day's WIN and PLACE markets: kind, race (event and start), off, name."""
    cols = ["market_id", "selection_id", "kind", "race", "off", "runner_name"]
    if markets is None or not len(markets) or "market_type" not in markets:
        return pd.DataFrame(columns=cols)
    m = markets.assign(market_id=markets.market_id.astype(str), selection_id=_num(markets.selection_id))
    m = m[m.market_type.astype(str).isin(["WIN", "PLACE"])]
    if countries and "country" in m:
        m = m[m.country.astype(str).isin(countries)]
    m = m.dropna(subset=["selection_id"]).drop_duplicates(["market_id", "selection_id"], keep="last")
    m = m.assign(kind=m.market_type.astype(str).str.lower(),
                 race=m.event_id.astype(str) + "|" + m.market_start_utc.astype(str),
                 off=_utc(m.market_start_utc), selection_id=m.selection_id.astype("int64"))
    return m[cols].reset_index(drop=True)


def mid_price(back, lay, max_spread: float = MAX_SPREAD) -> np.ndarray:
    """The mid of the best back and lay, where both are there and the spread (lay / back) is at most ``max_spread``."""
    b, l = np.asarray(back, float), np.asarray(lay, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (b > 1) & (l > 1) & (l >= b) & (l / b <= max_spread)
    return np.where(ok, (b + l) / 2.0, np.nan)


def pre_off(books: pd.DataFrame | None, cat: pd.DataFrame, max_spread: float = MAX_SPREAD) -> pd.DataFrame:
    """The polls before the off: an OPEN market not in play, never the settled reads (``final``, ``bsp``)."""
    cols = ["market_id", "selection_id", "polled", "back1", "lay1", "mid", "runner_status"]
    if books is None or not len(books) or not len(cat):
        return pd.DataFrame(columns=cols)
    b = books.assign(market_id=books.market_id.astype(str), selection_id=_num(books.selection_id),
                     polled=_utc(books.polled_utc))
    src = b.source.astype(str) if "source" in b else pd.Series("", index=b.index)
    b = b[~src.isin(["final", "bsp"]) & (b.status.astype(str) == "OPEN")
          & b.inplay.astype(str).isin(["0", "False", "false", "0.0"])]
    b = b[b.market_id.isin(set(cat.market_id))].dropna(subset=["selection_id", "polled"])
    b = b.assign(selection_id=b.selection_id.astype("int64"), back1=_num(b.back1), lay1=_num(b.lay1))
    b["mid"] = mid_price(b.back1, b.lay1, max_spread)
    return b[cols].sort_values("polled").reset_index(drop=True)


def bsp_table(books: pd.DataFrame | None) -> pd.DataFrame:
    """Each runner's SP (the last ``sp_actual`` above 1 in any read) and whether it was removed."""
    cols = ["market_id", "selection_id", "bsp", "removed"]
    if books is None or not len(books):
        return pd.DataFrame(columns=cols)
    b = books.assign(market_id=books.market_id.astype(str), selection_id=_num(books.selection_id),
                     sp=_num(books.sp_actual) if "sp_actual" in books else np.nan)
    b = b.dropna(subset=["selection_id"]).assign(selection_id=lambda d: d.selection_id.astype("int64"))
    sp = b[b.sp > 1].groupby(["market_id", "selection_id"]).sp.last().rename("bsp")
    rm = (b.runner_status.astype(str) == "REMOVED").groupby([b.market_id, b.selection_id]).any().rename("removed")
    return pd.concat([sp, rm], axis=1).reset_index()[cols]


def ref_times(cat: pd.DataFrame, lays: pd.DataFrame, lead_s: float) -> pd.DataFrame:
    """Each race's reference time: our first lay in it (any market), else its off less ``lead_s``."""
    r = cat.groupby("race").off.min().rename("off").reset_index()
    r["t_ref"] = r.off - pd.Timedelta(seconds=lead_s)
    r["race_laid"] = False
    if len(lays):
        first = lays.merge(cat[["market_id", "race"]].drop_duplicates(), on="market_id", how="inner") \
            .groupby("race").t_lay.min()
        hit = r.race.isin(first.index)
        r.loc[hit, "t_ref"] = r.loc[hit, "race"].map(first).to_numpy()
        r.loc[hit, "race_laid"] = True
    return r[["race", "t_ref", "race_laid"]]


def price_at(polls: pd.DataFrame, refs: pd.DataFrame, max_age: float = MAX_AGE) -> pd.DataFrame:
    """Each runner's last poll at or before its market's reference time (``refs``: market_id, t_ref), no older than
    ``max_age`` seconds: back, lay, mid and the poll's age."""
    cols = ["market_id", "selection_id", "back_ref", "lay_ref", "mid_ref", "age_ref"]
    if not len(polls) or not len(refs):
        return pd.DataFrame(columns=cols)
    j = polls.merge(refs[["market_id", "t_ref"]], on="market_id", how="inner")
    j = j[(j.polled <= j.t_ref) & (j.polled >= j.t_ref - pd.Timedelta(seconds=max_age))]
    j = j.sort_values("polled").groupby(["market_id", "selection_id"]).last().reset_index()
    j["age_ref"] = (j.t_ref - j.polled).dt.total_seconds()
    return j.rename(columns={"back1": "back_ref", "lay1": "lay_ref", "mid": "mid_ref"})[cols]


def last_price(polls: pd.DataFrame) -> pd.DataFrame:
    """Each runner's last pre-off poll: its mid and when."""
    cols = ["market_id", "selection_id", "mid_last", "t_last"]
    if not len(polls):
        return pd.DataFrame(columns=cols)
    j = polls.sort_values("polled").groupby(["market_id", "selection_id"]).last().reset_index()
    return j.rename(columns={"mid": "mid_last", "polled": "t_last"})[cols]


def runner_table(day: str, cat: pd.DataFrame, polls: pd.DataFrame, bsp: pd.DataFrame, lays: pd.DataFrame,
                 picks: set, served_markets: set, lead_s: float, max_age: float = MAX_AGE) -> pd.DataFrame:
    """One row a runner (kind, group, prices at the reference time and the last poll, SP, drift)."""
    if not len(cat):
        return pd.DataFrame()
    refs = ref_times(cat, lays, lead_s)
    r = cat.merge(refs, on="race", how="left")
    laid = set(zip(lays.market_id, lays.selection_id))
    laid_mkts = set(lays.market_id)
    key = list(zip(r.market_id, r.selection_id))
    r["laid"] = [k in laid for k in key]
    r["market_laid"] = r.market_id.isin(laid_mkts)
    r["group"] = np.where(r.laid, "laid", np.where(r.market_laid, "same_race",
                                                    np.where(~r.race_laid, "other_race", "race_other_market")))
    r["pick"] = [k in picks for k in key]
    r["served"] = r.market_id.isin(served_markets)
    r = r.merge(price_at(polls, r[["market_id", "t_ref"]].drop_duplicates(), max_age),
                on=["market_id", "selection_id"], how="left")
    r = r.merge(last_price(polls), on=["market_id", "selection_id"], how="left")
    r = r.merge(bsp, on=["market_id", "selection_id"], how="left")
    r["removed"] = r.removed.astype("boolean").fillna(False).astype(bool)
    if len(lays):
        r = r.merge(lays[["market_id", "selection_id", "t_lay", "liability"]], on=["market_id", "selection_id"],
                    how="left")
    else:
        r = r.assign(t_lay=pd.NaT, liability=np.nan)
    r["day"] = day
    with np.errstate(invalid="ignore", divide="ignore"):
        r["drift"] = np.log(r.bsp / r.mid_ref)
        r["late"] = np.log(r.bsp / r.mid_last)
        r["pre_move"] = np.log(r.mid_last / r.mid_ref)
    r["lead_s"] = (r.off - r.t_ref).dt.total_seconds()
    return r


def band(price, edges) -> pd.Series:
    """The price band's index (0 for the first band); -1 where there is no price."""
    p = pd.to_numeric(pd.Series(price), errors="coerce")
    b = pd.cut(p, bins=list(edges), right=True, labels=False)
    return b.fillna(-1).astype(int)


# --------------------------------------------------------------------------------------------------------------------
# The comparison (pure)
# --------------------------------------------------------------------------------------------------------------------

def _cells(df: pd.DataFrame, col: str, band_col: str, days: list, n_bands: int) -> tuple[np.ndarray, np.ndarray]:
    """(sums, counts), days x bands."""
    S, N = np.zeros((len(days), n_bands)), np.zeros((len(days), n_bands))
    if not len(df):
        return S, N
    ix = {d: i for i, d in enumerate(days)}
    g = df.groupby(["day", band_col])[col].agg(["sum", "count"])
    for (d, b), v in g.iterrows():
        if d in ix and 0 <= int(b) < n_bands:
            S[ix[d], int(b)] += v["sum"]
            N[ix[d], int(b)] += v["count"]
    return S, N


def _diff(St, Nt, Sc, Nc) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of band sums and counts -> (treated mean, controls' mean weighted to the treated bands, difference),
    over the bands where both groups have runners."""
    use = (Nt > 0) & (Nc > 0)
    nt = np.where(use, Nt, 0.0)
    tot = nt.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mt = np.where(use, St, 0.0).sum(axis=-1) / tot
        mc = (nt * np.where(use, Sc / np.where(Nc > 0, Nc, 1.0), 0.0)).sum(axis=-1) / tot
    return mt, mc, mt - mc


def standardised(t: pd.DataFrame, c: pd.DataFrame, col: str = "drift", band_col: str = "band_ref",
                 n_boot: int = N_BOOT, seed: int = 7, alpha: float = 0.10) -> dict:
    """Mean ``col`` of ``t`` less ``c``'s, ``c`` weighted to ``t``'s bands; a (1 - alpha) interval from a bootstrap
    over days (drawn together when the groups share days, apart when they do not)."""
    t = t.dropna(subset=[col])
    c = c.dropna(subset=[col])
    t, c = t[t[band_col] >= 0], c[c[band_col] >= 0]
    n_bands = int(max(t[band_col].max() if len(t) else -1, c[band_col].max() if len(c) else -1)) + 1
    out = {"n_treated": int(len(t)), "n_control": int(len(c)), "days_treated": int(t.day.nunique()) if len(t) else 0,
           "days_control": int(c.day.nunique()) if len(c) else 0}
    if not len(t) or not len(c) or n_bands <= 0:
        return {**out, "note": "no data found"}
    td, cd = sorted(t.day.unique()), sorted(c.day.unique())
    joint = bool(set(td) & set(cd))
    days = sorted(set(td) | set(cd)) if joint else None
    St, Nt = _cells(t, col, band_col, days or td, n_bands)
    Sc, Nc = _cells(c, col, band_col, days or cd, n_bands)
    mt, mc, d = _diff(St.sum(0), Nt.sum(0), Sc.sum(0), Nc.sum(0))
    used = (Nt.sum(0) > 0) & (Nc.sum(0) > 0)
    if not used.any():
        return {**out, "note": "no data found: no price band in common"}
    out.update({"mean_treated": float(mt), "mean_control_weighted": float(mc), "diff": float(d),
                "treated_in_bands_used": int(Nt.sum(0)[used].sum()),
                "mean_control_raw": float(c[col].mean()), "joint_days": joint})
    rng = np.random.default_rng(seed)
    if joint:
        W = rng.multinomial(len(days), np.full(len(days), 1.0 / len(days)), size=n_boot)
        Wt = Wc = W
    else:
        Wt = rng.multinomial(len(td), np.full(len(td), 1.0 / len(td)), size=n_boot)
        Wc = rng.multinomial(len(cd), np.full(len(cd), 1.0 / len(cd)), size=n_boot)
    _, _, bd = _diff(Wt @ St, Wt @ Nt, Wc @ Sc, Wc @ Nc)
    bd = bd[np.isfinite(bd)]
    if len(bd):
        out["ci90"] = [float(np.quantile(bd, alpha / 2)), float(np.quantile(bd, 1 - alpha / 2))]
        out["boot_draws"] = int(len(bd))
    return out


def by_day(t: pd.DataFrame, c: pd.DataFrame, col: str = "drift", band_col: str = "band_ref") -> list[dict]:
    """Each day: the laid runners' mean, the controls' weighted to them, the difference."""
    rows = []
    for d in sorted(set(t.day) | set(c.day)):
        r = standardised(t[t.day == d], c[c.day == d], col, band_col, n_boot=0)
        rows.append({"day": d, "n_treated": r["n_treated"], "n_control": r["n_control"],
                     **{k: r.get(k) for k in ("mean_treated", "mean_control_weighted", "diff")}})
    return rows


def books_sp_money(books: pd.DataFrame | None) -> dict:
    """Whether a day's books carry the SP money before the off: the polls with a value, with a value above 0, and
    the median of those above 0."""
    if books is None or not len(books) or "sp_back_taken" not in books:
        return {"note": "no data found: no SP money columns"}
    src = books.source.astype(str) if "source" in books else pd.Series("", index=books.index)
    pre = books[~src.isin(["final", "bsp"]) & (books.status.astype(str) == "OPEN")]
    out = {"pre_off_rows": int(len(pre))}
    for c in ("sp_back_taken", "sp_lay_taken"):
        v = _num(pre[c])
        out[c] = {"with_value": int(v.notna().sum()), "above_zero": int((v > 0).sum()),
                  "median_above_zero": float(v[v > 0].median()) if (v > 0).any() else None}
    return out


# --------------------------------------------------------------------------------------------------------------------
# The Exchange Stream's SP pool (pure over a stream of (time, market change))
# --------------------------------------------------------------------------------------------------------------------

def stream_pool(events, targets: pd.DataFrame, before: float = BEFORE, after: float = AFTER) -> pd.DataFrame:
    """For each target runner (market_id, selection_id, t_ref): the SP backs (stake) and SP lays (liability) waiting
    ``before`` seconds before ``t_ref`` and ``after`` seconds after it, and at the market's last open book (not in
    play); the SP from the settled market definition. ``events``: (time, market change) in time order
    (research/greyhound/stream_replay.py ``events``)."""
    from research.greyhound import stream_replay as sr
    cols = ["market_id", "selection_id", "spb_before", "spl_before", "spb_after", "spl_after", "spb_close",
            "spl_close", "bsp_stream"]
    if targets is None or not len(targets):
        return pd.DataFrame(columns=cols)
    want = set(targets.market_id.astype(str))
    checks: dict = {}
    for r in targets.itertuples(index=False):
        t = pd.Timestamp(r.t_ref)
        if pd.isna(t):
            continue
        t = t.to_pydatetime()
        checks.setdefault(str(r.market_id), []).extend([(t - timedelta(seconds=before), int(r.selection_id), "before"),
                                                        (t + timedelta(seconds=after), int(r.selection_id), "after")])
    checks = {m: deque(sorted(v, key=lambda x: x[0])) for m, v in checks.items()}
    markets: dict = {}
    rec: dict = {}
    close: dict = {}

    def totals(m, sid):
        r = m.runners.get(sid) if m is not None else None
        return (float(sum(r.spb.values())), float(sum(r.spl.values()))) if r is not None else (np.nan, np.nan)

    for t, mc in events:
        mid = str(mc.get("id"))
        if mid not in want:
            continue
        q = checks.get(mid)
        while q and q[0][0] <= t:
            _, sid, lab = q.popleft()
            rec[(mid, sid, lab)] = totals(markets.get(mid), sid)
        _, changed = sr.apply(markets, mc)
        m = markets[mid]
        if not m.inplay and str(m.defn.get("status", "OPEN")) == "OPEN":
            for sid in (list(m.runners) if mc.get("img") else changed):
                close[(mid, sid)] = totals(m, sid)
    for mid, q in checks.items():                   # marks after the market's last change: the book as it stood
        for _, sid, lab in q:
            rec[(mid, sid, lab)] = totals(markets.get(mid), sid)
    rows = []
    for r in targets.itertuples(index=False):
        mid, sid = str(r.market_id), int(r.selection_id)
        b0, l0 = rec.get((mid, sid, "before"), (np.nan, np.nan))
        b1, l1 = rec.get((mid, sid, "after"), (np.nan, np.nan))
        bc, lc = close.get((mid, sid), (np.nan, np.nan))
        m = markets.get(mid)
        rows.append({"market_id": mid, "selection_id": sid, "spb_before": b0, "spl_before": l0, "spb_after": b1,
                     "spl_after": l1, "spb_close": bc, "spl_close": lc, "bsp_stream": m.bsp(sid) if m else None})
    return pd.DataFrame(rows, columns=cols)


def pool_summary(r: pd.DataFrame) -> list[dict]:
    """By kind and group: the share with SP backs and SP lays at the last open book, their medians, the SP lays'
    net of the SP backs' liability at the SP; for the laid runners, the jump in SP lays around our lay and our
    lay's share of the SP lays."""
    if "spl_close" not in r or not r.spl_close.notna().any():
        return []
    rows = []
    for (kind, grp), g in r[r.spl_close.notna()].groupby(["kind", "group"]):
        b, l = g.spb_close.fillna(0), g.spl_close.fillna(0)
        net = l - b * (g.bsp - 1)
        row = {"kind": kind, "group": grp, "runners": int(len(g)),
               "share_sp_backs": round(float((b > 0).mean()), 3),
               "median_sp_back_stake": round(float(b[b > 0].median()), 2) if (b > 0).any() else None,
               "share_sp_lays": round(float((l > 0).mean()), 3),
               "median_sp_lay_liability": round(float(l[l > 0].median()), 2) if (l > 0).any() else None,
               "median_lay_surplus_at_sp": round(float(net.median()), 2) if net.notna().any() else None}
        if grp == "laid":
            jump = g.spl_after - g.spl_before
            seen = jump >= 0.9 * g.liability
            share = g.liability / g.spl_close.where(g.spl_close > 0)
            row.update({"median_spl_jump_at_our_lay": round(float(jump.median()), 2) if jump.notna().any() else None,
                        "share_lay_seen_in_stream": round(float(seen[jump.notna()].mean()), 3)
                        if jump.notna().any() else None,
                        "median_our_share_of_sp_lays": round(float(share.median()), 3) if share.notna().any() else None})
        rows.append(row)
    return rows


def share_split(r: pd.DataFrame) -> list[dict]:
    """The laid runners' mean drift by our share of the SP lays at the last open book (at or under its median, above)."""
    x = r[(r.group == "laid") & r.drift.notna() & (r.spl_close > 0)] if "spl_close" in r else r.iloc[0:0]
    out = []
    for kind, g in x.groupby("kind"):
        share = g.liability / g.spl_close
        med = float(share.median())
        for name, h in (("at or under the median share", g[share <= med]), ("above the median share", g[share > med])):
            out.append({"kind": kind, "split": name, "median_share": round(med, 3), "runners": int(len(h)),
                        "mean_drift": round(float(h.drift.mean()), 4) if len(h) else None})
    return out


# --------------------------------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------------------------------

CONTROLS = (("other_race", "races where we laid nothing (same days)"),
            ("same_race", "the same markets, not laid (same days)"),
            ("picks_unlaid", "the served picks never laid (same days)"),
            ("picks_before", "the same model's picks before the first lay (other days)"))


def control_rows(r: pd.DataFrame, name: str) -> pd.DataFrame:
    live = r[r.period == "live"]
    if name == "picks_unlaid":
        return live[live.pick & ~live.laid & (live.group != "race_other_market")]
    if name == "picks_before":
        return r[(r.period == "before") & r.pick]
    return live[live.group == name]


def compare(r: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    out = {"comparisons": [], "by_day": {}}
    for kind in ("win", "place"):
        k = r[r.kind == kind]
        t = k[(k.period == "live") & (k.group == "laid")]
        for cname, _ in CONTROLS:
            c = control_rows(k, cname)
            for band_col in ("band_ref", "band_sp"):
                for col in (("drift", "late", "pre_move") if cname == "other_race" and band_col == "band_ref"
                            else ("drift",)):
                    out["comparisons"].append({"kind": kind, "control": cname, "band_on": band_col, "measure": col,
                                               **standardised(t, c, col, band_col, n_boot=n_boot)})
        out["by_day"][kind] = by_day(t, control_rows(k, "other_race"))
    return out


def _fmt(v, nd=4) -> str:
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:+.{nd}f}"


def markdown(res: dict) -> str:
    L = [f"## Our price impact on the SP (the SP lay, {res['first']} to {res['last']}; descriptive, 0 trials)", "",
         "The drift: log(SP / mid at the reference time: our first lay in the race, else the off less the live lays' "
         f"median lead of {res['lead_s']:.0f} s). The laid runners' mean less the controls' mean weighted to the laid "
         "runners' price bands; a 90% interval by bootstrap over days. A positive difference: the SP of a dog we laid "
         "drifted out more than the controls' (worse for a layer at the SP).", ""]
    for src, s in res["sources"].items():
        L += [f"### Books: {src} ({s['books_file']})", "",
              f"Days with books: {', '.join(s['days']) or 'none'}. Days without: {', '.join(s['days_without']) or 'none'}. "
              f"Pre-lay days with picks: {', '.join(s['days_before']) or 'no data found'}.", ""]
        cov = s.get("coverage", {})
        if cov:
            L += [f"Laid runners: {cov.get('laid')} sent; with a price at the lay and an SP: {cov.get('laid_priced')} "
                  f"(no book at the lay: {cov.get('laid_no_book')}; no SP: {cov.get('laid_no_sp')}).", ""]
        if not s.get("comparisons"):
            L += ["no data found", ""]
            continue
        L += ["| Kind | Control | Band on | Measure | Laid | Controls | Laid mean | Controls (weighted) | Difference | "
              "90% interval | Days |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in s["comparisons"]:
            ci = c.get("ci90")
            L.append(f"| {c['kind']} | {c['control']} | {c['band_on']} | {c['measure']} | {c['n_treated']} | "
                     f"{c['n_control']} | {_fmt(c.get('mean_treated'))} | {_fmt(c.get('mean_control_weighted'))} | "
                     f"{_fmt(c.get('diff'))} | {'[' + _fmt(ci[0]) + ', ' + _fmt(ci[1]) + ']' if ci else c.get('note', '-')}"
                     f" | {c['days_treated']}/{c['days_control']} |")
        for kind, rows in s.get("by_day", {}).items():
            L += ["", f"By day, {kind}, laid against other races (mid band):", "",
                  "| Day | Laid | Controls | Laid mean | Controls (weighted) | Difference |", "|---|---|---|---|---|---|"]
            L += [f"| {x['day']} | {x['n_treated']} | {x['n_control']} | {_fmt(x.get('mean_treated'))} | "
                  f"{_fmt(x.get('mean_control_weighted'))} | {_fmt(x.get('diff'))} |" for x in rows]
        L += ["", "The SP money in these books (pre-off polls; sp_back_taken, sp_lay_taken):", ""]
        for d, v in s.get("books_sp_money", {}).items():
            if "note" in v:
                L.append(f"- {d}: {v['note']}")
            else:
                L.append(f"- {d}: {v['pre_off_rows']} rows; SP backs with a value {v['sp_back_taken']['with_value']}, "
                         f"above 0 {v['sp_back_taken']['above_zero']}; SP lays with a value "
                         f"{v['sp_lay_taken']['with_value']}, above 0 {v['sp_lay_taken']['above_zero']}")
        L.append("")
    st = res.get("stream", {})
    L += ["### The SP pool in the Exchange Stream (betfair_stream/greyhound/<day>/, SP_TRADED)", "",
          f"Days read: {', '.join(st.get('days', [])) or 'no data found'}.", ""]
    if st.get("pool"):
        L += ["| Kind | Group | Runners | SP backs | Median SP back stake | SP lays | Median SP lay liability | "
              "Median SP lays less SP backs' liability | SP lays jump at our lay | Our lay seen | Our share of SP lays |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in st["pool"]:
            L.append(f"| {p['kind']} | {p['group']} | {p['runners']} | {p['share_sp_backs']:.0%} | "
                     f"{p['median_sp_back_stake']} | {p['share_sp_lays']:.0%} | {p['median_sp_lay_liability']} | "
                     f"{p['median_lay_surplus_at_sp']} | {p.get('median_spl_jump_at_our_lay', '-')} | "
                     f"{p.get('share_lay_seen_in_stream', '-')} | {p.get('median_our_share_of_sp_lays', '-')} |")
        if st.get("share_split"):
            L += ["", "The laid runners' mean drift by our share of the SP lays:", ""]
            L += [f"- {x['kind']}, {x['split']} ({x['median_share']}): {x['runners']} runners, mean drift "
                  f"{_fmt(x['mean_drift'])}" for x in st["share_split"]]
        if st.get("bsp_check"):
            b = st["bsp_check"]
            L += ["", f"SP check, the books against the stream's settled definition: {b['both']} runners with both, "
                      f"{b['differ']} differ by more than 1%."]
    else:
        L.append("no data found")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------------------------------------------------
# Reading S3
# --------------------------------------------------------------------------------------------------------------------

def stream_events(s3, bucket: str, day: str):
    """The day's recorded stream, part by part (one part in memory at a time), as (time, market change)."""
    from research.greyhound import stream_replay as sr
    keys, tok = [], None
    while True:
        r = s3.list_objects_v2(Bucket=bucket, Prefix=f"{sr.PREFIX}/{day}/", **({"ContinuationToken": tok} if tok else {}))
        keys += [o["Key"] for o in r.get("Contents", []) if o["Key"].endswith(".jsonl.gz")]
        if not r.get("IsTruncated"):
            break
        tok = r["NextContinuationToken"]
    for k in sorted(keys):
        raw = s3.get_object(Bucket=bucket, Key=k)["Body"].read()
        yield from sr.events(gzip.decompress(raw).decode("utf-8", "replace").splitlines())


def _csv(store, key: str, **kw) -> pd.DataFrame | None:
    raw = store.get(key)
    return pd.read_csv(io.BytesIO(raw), **kw) if raw else None


def day_runners(store, s3, day: str, period: str, books_file: str, markets_file: str, cut: float | None,
                lead_s: float) -> tuple[pd.DataFrame, dict]:
    from betfair_recorder import _read_day_csv
    from greyhound.sp_lay import picks as sp_picks, place_pairs
    d = date.fromisoformat(day)
    books = _read_day_csv(d, books_file, s3=s3)
    markets = _read_day_csv(d, markets_file, s3=s3)
    if markets is None or not len(markets):
        markets = _read_day_csv(d, "markets_greyhound.csv", s3=s3)
    info = {"books": books is not None and len(books) > 0, "sp_money": books_sp_money(books)}
    cat = catalogue(markets)
    if books is None or not len(books) or not len(cat):
        return pd.DataFrame(), info
    lays = lays_frame(_csv(store, LEDGER.format(day=day), dtype={"market_id": str})) if period == "live" \
        else lays_frame(None)
    served = None
    for folder in (("served",) if period == "live" else ("served", "served_dry")):
        served = _csv(store, SERVED.format(folder=folder, day=day), dtype={"market_id": str, "race_id": str})
        if served is not None and len(served):
            info["served_from"] = folder
            break
    pick_keys, served_mkts = set(), set()
    if served is not None and len(served) and cut is not None:
        p = sp_picks(served, cut)
        pick_keys = set(zip(p.market_id.astype(str), p.selection_id.astype("int64")))
        served_mkts = set(served.market_id.astype(str))
        pairs = place_pairs(markets)
        if len(pairs):
            pp = pairs.merge(p[["market_id", "selection_id"]], on=["market_id", "selection_id"], how="inner")
            pick_keys |= set(zip(pp.place_market_id.astype(str), pp.place_selection_id.astype("int64")))
            sp_ = pairs[pairs.market_id.isin(served_mkts)]
            served_mkts |= set(sp_.place_market_id.astype(str))
    if period == "before" and not pick_keys:
        return pd.DataFrame(), {**info, "note": "no data found: no served picks"}
    r = runner_table(day, cat, pre_off(books, cat), bsp_table(books), lays, pick_keys, served_mkts, lead_s)
    if len(r):
        r["period"] = period
    info["lays"] = int(len(lays))
    return r, info


def main(argv=None) -> int:
    from betfair_recorder import bucket, s3_client
    from research.greyhound import sp_offset_forward as fw
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="date_from", default=FIRST_LIVE_DAY)
    ap.add_argument("--to", dest="date_to", default=None, help="the last day (default yesterday, UK)")
    ap.add_argument("--before-days", type=int, default=14, help="days before the first lay to look for served picks")
    ap.add_argument("--books", default="recorder,live", help="recorder, live or both (comma separated)")
    ap.add_argument("--no-stream", action="store_true", help="leave out the Exchange Stream's SP pool")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--store", default=None)
    ap.add_argument("--out", default="out/sp_lay_impact")
    a = ap.parse_args(argv)
    store, s3, bk = Store(root=a.store), s3_client(), bucket()
    d0 = date.fromisoformat(a.date_from)
    if a.date_to:
        d1 = date.fromisoformat(a.date_to)
    else:
        from zoneinfo import ZoneInfo
        d1 = datetime.now(ZoneInfo("Europe/London")).date() - timedelta(days=1)
    live_days = [f"{d0 + timedelta(days=i)}" for i in range((d1 - d0).days + 1)]
    before_days = [f"{d0 - timedelta(days=i)}" for i in range(a.before_days, 0, -1)]
    meta = store.get(fw.META_KEY)
    cut = float(json.loads(meta)["cuts"][RULE]) if meta else None
    # the lead: the median time from our lays to their offs, over the live days' ledgers
    leads = []
    for day in live_days:
        led = lays_frame(_csv(store, LEDGER.format(day=day), dtype={"market_id": str}))
        if len(led):
            j = led.merge(catalogue(_read_markets(day, s3)), on=["market_id", "selection_id"], how="inner")
            leads += list((j.off - j.t_lay).dt.total_seconds().dropna())
    lead_s = float(np.median(leads)) if leads else DEFAULT_LEAD
    res = {"first": live_days[0], "last": live_days[-1], "cut": cut, "lead_s": lead_s, "lead_from_lays": len(leads),
           "max_age_s": MAX_AGE, "max_spread": MAX_SPREAD, "sources": {}, "trials": 0}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    first_frame = None
    for src in [s.strip() for s in a.books.split(",") if s.strip()]:
        books_file, markets_file = BOOKS[src]
        frames, s_info = [], {"books_file": books_file, "days": [], "days_without": [], "days_before": [],
                              "books_sp_money": {}}
        for period, days in (("before", before_days), ("live", live_days)):
            for day in days:
                r, info = day_runners(store, s3, day, period, books_file, markets_file, cut, lead_s)
                if period == "live":
                    s_info["books_sp_money"][day] = info["sp_money"]
                    (s_info["days"] if info["books"] else s_info["days_without"]).append(day)
                elif len(r):
                    s_info["days_before"].append(f"{day} ({info.get('served_from')})")
                if len(r):
                    frames.append(r)
                log.info("%s %s %s: %d runners", src, period, day, len(r))
        if not frames:
            res["sources"][src] = s_info
            continue
        r = pd.concat(frames, ignore_index=True)
        for kind, edges in BANDS.items():
            k = r.kind == kind
            r.loc[k, "band_ref"] = band(r.loc[k, "mid_ref"], edges).to_numpy()
            r.loc[k, "band_sp"] = band(r.loc[k, "bsp"], edges).to_numpy()
        r["band_ref"] = r.band_ref.fillna(-1).astype(int)
        r["band_sp"] = r.band_sp.fillna(-1).astype(int)
        laid = r[(r.period == "live") & (r.group == "laid")]
        s_info["coverage"] = {"laid": int(len(laid)), "laid_priced": int(laid.drift.notna().sum()),
                              "laid_no_book": int(laid.mid_ref.isna().sum()), "laid_no_sp": int(laid.bsp.isna().sum())}
        s_info.update(compare(r, a.n_boot))
        res["sources"][src] = s_info
        r.to_csv(out / f"runners_{src}.csv", index=False)
        if first_frame is None:
            first_frame = r
    # the SP pool from the stream: the live days' runners of the first books' frame
    st = {"days": []}
    if not a.no_stream and first_frame is not None:
        parts = []
        live = first_frame[first_frame.period == "live"]
        for day, g in live.groupby("day"):
            try:
                pool = stream_pool(stream_events(s3, bk, day), g[["market_id", "selection_id", "t_ref"]])
            except Exception as exc:
                log.warning("%s: the stream was not read (%s)", day, exc)
                continue
            if pool.spl_close.notna().any() or pool.bsp_stream.notna().any():
                st["days"].append(day)
                parts.append(g.merge(pool, on=["market_id", "selection_id"], how="left"))
            log.info("stream %s: %d runners with an SP pool", day, int(pool.spl_close.notna().sum()))
        if parts:
            sp = pd.concat(parts, ignore_index=True)
            st["pool"] = pool_summary(sp)
            st["share_split"] = share_split(sp)
            both = sp.bsp.notna() & _num(sp.bsp_stream).notna()
            st["bsp_check"] = {"both": int(both.sum()),
                               "differ": int((abs(_num(sp.bsp_stream[both]) / sp.bsp[both] - 1) > 0.01).sum())}
            sp.to_csv(out / "runners_stream.csv", index=False)
    res["stream"] = st
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    md = markdown(res)
    (out / "report.md").write_text(md)
    print(md)
    return 0


def _read_markets(day: str, s3) -> pd.DataFrame | None:
    from betfair_recorder import _read_day_csv
    return _read_day_csv(date.fromisoformat(day), "markets_greyhound.csv", s3=s3)


if __name__ == "__main__":
    raise SystemExit(main())

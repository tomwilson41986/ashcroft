"""The close lab's taker lays, confirmed on the live-key books (paper only; ledger tag
greyhound-close-trade-lay-confirm-1217, drafted beside this module, appended by the owner's session, never by it).

Why: the close lab's trade test (research/greyhound/close_lab.py ``trade_rules``, greyhound-close-lab.yml) lays at the
best lay price, GBP2 or more shown, when the gbm_all_small forecast SP is more than m above it, and closes at the SP.
After about 35 days all nine lay rules read positive, but those books are rebuilt from the Exchange Stream, the
intervals there are by race against a trade-mean point, and similar families died at real book prices. This reads
the same rules, independently, on the live-key polls greyhound/book_record.py keeps (paper-models.yml): every 5 s in
the last five minutes, ``betfair_live/<day>/books_greyhound_live.csv.gz`` with its catalogue
``markets_greyhound_live.csv.gz`` (betfair_recorder.BOOK_FIELDS, three levels a side, the runner's traded volume, the
projected SP near and far; each closed market written again as ``source="final"`` with the BSP read at the off).

The design (fixed before the first day; the draft ledger line says the same):

- Days from ``START`` (the first full day after the merge), one at a time, once that day's books are complete and the
  close lab has built its frames to the day before (greyhound-close-lab.yml, 23:05 UTC).
- The forecast: close_lab's ``gbm_all_small`` (close_specs.json), fitted by close_lab's own ``fit_predict`` on every
  close-lab frame (s3 close_lab/frames_v2/<day>.parquet, the stream rebuilt) of the days before the test day, read on
  the live polls built into close_lab's frame (``close_lab.frame``): each runner at each 10 s checkpoint of the last
  five minutes is its last open poll at or before off - c (carried at most ``CARRY`` seconds, so the 30 and 60 s flow
  features read the polls of 30 and 60 s before). One input is not in the live books: the money offered across the
  whole ladder (``atb_total``, ``atl_total``, read by the ``book`` family's ``depth_imb``); book_record asks for three
  levels a side. So ``depth_imb`` is measured on three levels a side on both sides of the fit (``depth3``): the
  training frames' totals are replaced by their own three levels before the fit. Nothing is filled in; the spec is
  otherwise the close lab's. ``depth_check`` reports, on the last stream day, how far that moves the forecast.
- Three rules: lay_60_0.1, lay_30_0.1, lay_10_0.1 (60, 30 and 10 s before the scheduled off, the forecast SP more
  than 10% above the lay price: 1 - l1 / forecast > 0.10).
- Arm ``checkpoint``: the book at the checkpoint is the last poll at or before it, no older than ``MAX_AGE`` seconds;
  a trade counts only if that book shows the lay price with at least ``MIN_SIZE`` (GBP2) at it or better.
- Arm ``next_poll`` (the latency arm): the same trades, the order at the same price, counted only if the runner's next
  poll (1 s later is not held: book_record polls every 5 s near the off) is within ``NEXT_WITHIN`` seconds, the market
  still open and not in play, and shows at least GBP2 at that price or better. Filled at the order's price.
- Settlement: closed at the win BSP (the live recorder's settled reads, else the delayed recorder's settled books,
  as greyhound/tradeout.py reads them): a lay of ``STAKE`` at P closed by a back of STAKE x P / BSP at the SP nets
  STAKE x (1 - P / BSP) whatever the result. Commission (greyhound/costs.py, 2%) on each market's net winnings, by
  rule and arm. Return per unit staked (the lay stakes) and per GBP matched (the lay stake and the closing back).
  The closing back at the SP would be under Betfair's GBP2 SP minimum: the stake is notional, the returns are ratios.
- The reading, once, at ``READ_DAYS`` (60) days held, on the first 60: each rule's return a unit staked, the point
  sum(net) / sum(stake) over the days, its 90% interval from a bootstrap over days (``N_BOOT`` 10,000, seed 0) of the
  same estimator; the deflated Sharpe of the daily returns at every greyhound rule the ledger counts
  (research/overfit.py, research/greyhound/trial_count.py). Until then the read says "running" and shows counts only.

Paper only: nothing here can place, change or cancel an order; it reads S3 and writes S3 under
``sources/greyhound/close_confirm/`` (a file a day and the cumulative ledger rebuilt from them, so a rerun is safe).

    python -m research.greyhound.close_confirm --start 2026-12-19 --out out/close_confirm   # greyhound-track.yml
    python -m research.greyhound.close_confirm --read-only
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import close_lab as cl

log = logging.getLogger(__name__)

TAG = "greyhound-close-trade-lay-confirm-1217"
PREFIX = "greyhound/close_confirm"            # under the Store's sources/: s3://<bucket>/sources/greyhound/close_confirm/
START = "2026-12-19"
SPEC = cl.TRADE_SPEC                          # gbm_all_small
RULES = {"lay_60_0.1": (60, 0.10), "lay_30_0.1": (30, 0.10), "lay_10_0.1": (10, 0.10)}
ARMS = ("checkpoint", "next_poll")
STAKE = 2.0
MIN_SIZE = 2.0
MAX_AGE = 10.0                                # seconds: the checkpoint's book is a poll no older than this
CARRY = 60.0                                  # seconds: a poll carried to a later checkpoint for the flow features
NEXT_WITHIN = 10.0                            # seconds: the latency arm's next poll
READ_DAYS = 60
N_BOOT = 10_000
SEED = 0
MIN_TRAIN_ROWS = 1000
BOOKS, MARKETS = "books_greyhound_live.csv", "markets_greyhound_live.csv"
RECORDER_BOOKS, RECORDER_MARKETS = "books_greyhound.csv", "markets_greyhound.csv"
DEPTH = "depth3"
#: the spec's inputs the live books do not hold, and what is read in their place (the module's note)
MISSING = {"depth_imb": "atb_total and atl_total, the money offered across the whole ladder (the stream's); "
                        "book_record holds three levels a side, so depth_imb is measured on three levels a side "
                        "in training and in the test alike"}
BOOK_COLS = ["back1", "back1_size", "back2", "back2_size", "back3", "back3_size", "lay1", "lay1_size", "lay2",
             "lay2_size", "lay3", "lay3_size", "last_traded", "runner_total_matched", "sp_near", "sp_far"]


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _inplay(x: pd.Series) -> pd.Series:
    t = x.astype(str).str.strip().str.lower()
    return t.isin(["true", "1", "1.0"])


# --------------------------------------------------------------------------------------------------------------------
# The live polls as the close lab's frame
# --------------------------------------------------------------------------------------------------------------------

def polls(books: pd.DataFrame | None, markets: pd.DataFrame | None) -> pd.DataFrame:
    """Every live poll of every runner (``source == "live"``), with its market's scheduled off, type, event, venue and
    the runner's trap; ``open`` where the market was open, not in play, and the runner active."""
    if books is None or markets is None or not len(books) or not len(markets):
        return pd.DataFrame()
    m = markets.copy()
    m["market_id"] = m.market_id.astype(str)
    m["selection_id"] = _num(m.selection_id)
    mk = m.drop_duplicates("market_id", keep="last").set_index("market_id")
    b = books[books.source.astype(str) == "live"].copy()
    b["market"] = b.market_id.astype(str)
    b["sid"] = _num(b.selection_id)
    b["polled"] = pd.to_datetime(b.polled_utc, utc=True, errors="coerce")
    b = b.dropna(subset=["polled", "sid"])
    b["sid"] = b.sid.astype(np.int64)
    b["off"] = pd.to_datetime(b.market.map(mk.market_start_utc), utc=True, errors="coerce")
    b["mtype"] = b.market.map(mk.market_type).astype(str)
    b["event"] = b.market.map(mk.event_id).astype(str)
    b["venue"] = b.market.map(mk.venue)
    tr = m.dropna(subset=["selection_id"]).drop_duplicates(["market_id", "selection_id"], keep="last")
    tr = tr.assign(sid=tr.selection_id.astype(np.int64), trap=_num(tr.sort_priority))[["market_id", "sid", "trap"]]
    b = b.merge(tr.rename(columns={"market_id": "market"}), on=["market", "sid"], how="left")
    b["open"] = ((b.status.astype(str) == "OPEN") & ~_inplay(b.inplay)
                 & (b.runner_status.fillna("ACTIVE").astype(str) == "ACTIVE"))
    for c in BOOK_COLS:
        b[c] = _num(b[c]) if c in b else np.nan
    b = b.dropna(subset=["off"]).sort_values("polled", kind="mergesort")
    return b.drop_duplicates(["market", "sid", "polled"], keep="last").reset_index(drop=True)


def book_columns(p: pd.DataFrame) -> pd.DataFrame:
    """A poll's book in close_lab.snapshots' columns, three levels a side (sizes 0 where a level is empty)."""
    out = pd.DataFrame({"ltp": p.last_traded, "spn": p.sp_near, "spf": p.sp_far, "tv": p.runner_total_matched},
                       index=p.index)
    for i in (1, 2, 3):
        out[f"b{i}"], out[f"bs{i}"] = p[f"back{i}"], p[f"back{i}_size"].fillna(0.0)
        out[f"l{i}"], out[f"ls{i}"] = p[f"lay{i}"], p[f"lay{i}_size"].fillna(0.0)
    out["atb_total"] = out.bs1 + out.bs2 + out.bs3
    out["atl_total"] = out.ls1 + out.ls2 + out.ls3
    for c in ("spb_total", "spl_total", "trd_v", "trd_pv"):        # not in the live books; no gbm_all_small input
        out[c] = np.nan
    b, l, bs, ls = out.b1, out.l1, out.bs1, out.ls1
    both = b.notna() & l.notna() & (l / b < 1.2)
    w = np.where(bs + ls > 0, (b * ls + l * bs) / (bs + ls).where(bs + ls > 0), (b + l) / 2)
    out["mid"] = np.where(both, w, np.where(b.notna(), b, l))      # close_lab._mid, row by row
    return out


def snapshots(p: pd.DataFrame, settle: pd.DataFrame | None = None, checks=cl.CHECKS,
              carry: float = CARRY) -> pd.DataFrame:
    """Each runner at each checkpoint (seconds before the scheduled off): its last poll at or before off - c, no older
    than ``carry`` seconds, kept only if that poll shows the market open (close_lab.snapshots skips a market that is
    not); ``polled`` and ``age`` (seconds) say which poll. ``settle`` (market, sid, bsp, status) adds the SP and the
    runner's settled status, as the stream's settled definition does."""
    if not len(p):
        return pd.DataFrame()
    keys = p.drop_duplicates(["market", "sid"])[["market", "sid", "off"]]
    grid = keys.merge(pd.DataFrame({"check": list(checks)}), how="cross")
    grid["t"] = grid["off"] - pd.to_timedelta(grid.check.astype(float), unit="s")
    grid = grid.sort_values("t", kind="mergesort").drop(columns="off")
    right = pd.concat([p[["market", "sid", "polled", "open", "off", "mtype", "event", "venue", "trap"]],
                       book_columns(p)], axis=1).sort_values("polled", kind="mergesort")
    s = pd.merge_asof(grid, right, left_on="t", right_on="polled", by=["market", "sid"], direction="backward",
                      tolerance=pd.Timedelta(seconds=carry))
    s = s[s.polled.notna() & s.open.fillna(False).astype(bool)].copy()
    s["age"] = (s.t - s.polled).dt.total_seconds()
    s["n_winners"], s["t_closed"] = np.nan, pd.NaT
    if settle is not None and len(settle):
        s = s.merge(settle[["market", "sid", "bsp", "status"]], on=["market", "sid"], how="left")
    else:
        s["bsp"], s["status"] = np.nan, np.nan
    s["status"] = s.status.astype(object).where(s.status.notna(), "ACTIVE")
    s["bsp"] = _num(s.bsp)
    return s.drop(columns=["open"]).reset_index(drop=True)


def depth3(f: pd.DataFrame) -> pd.DataFrame:
    """``depth_imb`` on three levels a side (the live books' depth): the totals replaced by the three best levels'
    money and the feature recomputed as close_lab.frame does."""
    f = f.copy()
    z = lambda c: pd.to_numeric(f[c], errors="coerce").fillna(0.0) if c in f else 0.0
    f["atb_total"] = z("bs1") + z("bs2") + z("bs3")
    f["atl_total"] = z("ls1") + z("ls2") + z("ls3")
    f["depth_imb"] = np.log1p(f.atb_total) - np.log1p(f.atl_total)
    return f


def settlement(books, markets, rec_books, rec_markets, day: date) -> pd.DataFrame:
    """Each runner's win BSP and settled status: the live recorder's settled reads first (``final`` rows, the BSP read
    at the off), the delayed recorder's settled books where those have none (greyhound/tradeout.py's source).
    Columns market, sid, bsp, status, bsp_source."""
    from betfair_recorder import marks
    parts = []
    for name, bk, mk in (("live", books, markets), ("recorder", rec_books, rec_markets)):
        if bk is None or mk is None or not len(bk) or not len(mk):
            continue
        f = marks(bk, mk, day)
        f = f[f["mark"] == "final"]
        if not len(f):
            continue
        parts.append(pd.DataFrame({"market": f.market_id.astype(str), "sid": _num(f.selection_id),
                                   "bsp": _num(f.bsp), "status": f.runner_status.astype(str), "bsp_source": name}))
    if not parts:
        return pd.DataFrame(columns=["market", "sid", "bsp", "status", "bsp_source"])
    s = pd.concat(parts, ignore_index=True).dropna(subset=["sid"])
    s["sid"] = s.sid.astype(np.int64)
    s = s[s.bsp > 1].drop_duplicates(["market", "sid"], keep="first")          # the live record first
    return s.reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------------
# The forecast, the rules, the latency arm, the settlement
# --------------------------------------------------------------------------------------------------------------------

def spec() -> dict:
    return next(s for s in cl.load_specs() if s["name"] == SPEC)


def forecast(train_days: dict, test: pd.DataFrame, sp: dict | None = None) -> np.ndarray:
    """The forecast SP of each test row: close_lab.fit_predict on the frames of ``train_days`` (every day before the
    test day), ``depth_imb`` on three levels a side on both sides."""
    train = pd.concat([depth3(train_days[d]) for d in sorted(train_days)], ignore_index=True)
    if len(train) <= MIN_TRAIN_ROWS:
        raise ValueError(f"{len(train)} training rows")
    return np.exp(cl.fit_predict(train, depth3(test), sp or spec()))


def available(row_prices: np.ndarray, row_sizes: np.ndarray, price: np.ndarray) -> np.ndarray:
    """The money offered to lay against at ``price`` or better (a lay price at or below it), over the three levels."""
    p = np.asarray(row_prices, float)
    s = np.nan_to_num(np.asarray(row_sizes, float))
    ok = np.isfinite(p) & (p > 1) & (p <= np.asarray(price, float)[:, None] + 1e-9)
    return (s * ok).sum(1)


def decide(test: pd.DataFrame, fc: np.ndarray, rules: dict = RULES) -> pd.DataFrame:
    """Every rule's signals: at its checkpoint, the forecast more than m above the best lay price. ``traded`` where the
    checkpoint's book is no older than MAX_AGE and shows at least MIN_SIZE at that price or better."""
    t = test.assign(fc=np.asarray(fc, float))
    out = []
    for rule, (c, m) in rules.items():
        x = t[(t.secs == c) & (t.l1 > 1) & np.isfinite(t.fc) & (1 - t.l1 / t.fc > m)]
        if not len(x):
            continue
        shown = available(x[["l1", "l2", "l3"]].to_numpy(), x[["ls1", "ls2", "ls3"]].to_numpy(), x.l1.to_numpy())
        out.append(pd.DataFrame({"market": x.market.to_numpy(), "sid": x.sid.to_numpy(), "rule": rule,
                                 "check": c, "price": x.l1.to_numpy(float), "fc": x.fc.to_numpy(float),
                                 "shown": shown, "polled": x.polled.to_numpy(), "age": x.age.to_numpy(float),
                                 "bsp": x.bsp.to_numpy(float),
                                 "traded": (shown >= MIN_SIZE) & (x.age.to_numpy(float) <= MAX_AGE)}))
    cols = ["market", "sid", "rule", "check", "price", "fc", "shown", "polled", "age", "bsp", "traded"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def next_poll(sig: pd.DataFrame, p: pd.DataFrame, within: float = NEXT_WITHIN) -> pd.DataFrame:
    """The latency arm: each signal's runner at its next poll after the checkpoint's (strictly later, within
    ``within`` seconds). ``next_traded`` where that poll shows the market open and at least MIN_SIZE at the order's
    price or better; ``next_lag`` its seconds after the checkpoint's poll."""
    s = sig.copy()
    if not len(s):
        return s.assign(next_lag=pd.Series(dtype=float), next_shown=pd.Series(dtype=float),
                        next_traded=pd.Series(dtype=bool))
    s["polled"] = pd.to_datetime(s.polled, utc=True)
    s["_i"] = np.arange(len(s))
    right = p[["market", "sid", "polled", "open", "lay1", "lay1_size", "lay2", "lay2_size", "lay3", "lay3_size"]] \
        .rename(columns={"polled": "next_polled"}).sort_values("next_polled", kind="mergesort")
    right["sid"] = right.sid.astype(s.sid.dtype)
    j = pd.merge_asof(s.sort_values("polled", kind="mergesort"), right, left_on="polled", right_on="next_polled",
                      by=["market", "sid"], direction="forward", allow_exact_matches=False,
                      tolerance=pd.Timedelta(seconds=within)).sort_values("_i")
    lag = (j.next_polled - j.polled).dt.total_seconds().to_numpy(float)
    shown = available(j[["lay1", "lay2", "lay3"]].to_numpy(), j[["lay1_size", "lay2_size", "lay3_size"]].to_numpy(),
                      j.price.to_numpy())
    ok = np.isfinite(lag) & j.open.fillna(False).astype(bool).to_numpy()
    s["next_lag"], s["next_shown"] = lag, np.where(ok, shown, 0.0)
    s["next_traded"] = s.traded.to_numpy(bool) & ok & (shown >= MIN_SIZE)
    return s.drop(columns="_i")


def settle_trades(sig: pd.DataFrame, day: str, comm: float, stake: float = STAKE) -> pd.DataFrame:
    """Each rule's and arm's trades by market: the lay of ``stake`` at its price closed at the BSP by a back of
    stake x price / BSP at the SP, netting stake x (1 - price / BSP); commission on the market's net winnings.
    Columns day, rule, arm, market, trades, stake, matched, gross, net."""
    rows = []
    for arm, flag in (("checkpoint", "traded"), ("next_poll", "next_traded")):
        if flag not in sig:
            continue
        x = sig[sig[flag].astype(bool) & (sig.bsp > 1)]
        if not len(x):
            continue
        r = x.price.to_numpy(float) / x.bsp.to_numpy(float)
        rows.append(pd.DataFrame({"rule": x.rule.to_numpy(), "arm": arm, "market": x.market.to_numpy(),
                                  "trades": 1, "stake": stake, "matched": stake * (1.0 + r),
                                  "gross": stake * (1.0 - r)}))
    cols = ["day", "rule", "arm", "market", "trades", "stake", "matched", "gross", "net"]
    if not rows:
        return pd.DataFrame(columns=cols)
    m = pd.concat(rows, ignore_index=True).groupby(["rule", "arm", "market"], as_index=False).sum()
    m["net"] = np.where(m.gross > 0, m.gross * (1.0 - comm), m.gross)
    m["day"] = day
    return m[cols]


def day_rows(markets_settled: pd.DataFrame, sig: pd.DataFrame, day: str) -> pd.DataFrame:
    """The day's ledger rows: one a rule and arm, zeros where nothing traded (a held day counts in the reading)."""
    out = []
    for rule in RULES:
        s = sig[sig.rule == rule] if len(sig) else sig
        for arm in ARMS:
            g = markets_settled[(markets_settled.rule == rule) & (markets_settled.arm == arm)]
            out.append({"day": day, "rule": rule, "arm": arm, "signals": int(len(s)),
                        "trades": int(g.trades.sum()), "markets": int(len(g)),
                        "stake": round(float(g.stake.sum()), 6), "matched": round(float(g.matched.sum()), 6),
                        "gross": round(float(g.gross.sum()), 6), "net": round(float(g.net.sum()), 6)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------------------------------------
# One day
# --------------------------------------------------------------------------------------------------------------------

def run_day(day: date, books, markets, rec_books, rec_markets, preds, train_days: dict, comm: float,
            forecaster=None) -> dict:
    """One test day: its frame from the live polls, the forecast, the three rules in both arms, the settlement.
    Returns {"status", "rows" (the ledger rows), "trades" (every signal), "meta"}. ``forecaster(train_days, test)``
    replaces the fit in tests."""
    d = f"{day:%Y-%m-%d}"
    p = polls(books, markets)
    meta = {"day": d, "tag": TAG, "spec": SPEC, "depth": DEPTH, "polls": int(len(p)),
            "markets": int(p.market.nunique()) if len(p) else 0}
    if not len(p):
        return {"status": "no_books", "rows": pd.DataFrame(), "trades": pd.DataFrame(), "meta": meta}
    st = settlement(books, markets, rec_books, rec_markets, day)
    meta["bsp_source"] = st.bsp_source.value_counts().to_dict() if len(st) else {}
    snap = snapshots(p, st)
    f = cl.frame(snap, preds) if len(snap) else pd.DataFrame()
    win_rows = snap[(snap.mtype == "WIN") & snap.check.isin([c for c, _ in RULES.values()])] if len(snap) else snap
    test = f[f.secs.isin([c for c, _ in RULES.values()])].reset_index(drop=True) if len(f) else f
    meta.update({"win_runner_checkpoints": int(len(win_rows)),
                 "with_bsp": int(len(test)), "dropped_no_bsp_or_mid": int(len(win_rows) - len(test)),
                 "p_model_share": round(float(test.p_model.notna().mean()), 4) if len(test) else None,
                 "train_days": len(train_days), "train_first": min(train_days) if train_days else None,
                 "train_last": max(train_days) if train_days else None})
    if not len(test):
        return {"status": "no_frame", "rows": pd.DataFrame(), "trades": pd.DataFrame(), "meta": meta}
    try:
        fc = (forecaster or forecast)(train_days, test)
    except ValueError as exc:
        meta["note"] = str(exc)
        return {"status": "no_forecast", "rows": pd.DataFrame(), "trades": pd.DataFrame(), "meta": meta}
    sig = next_poll(decide(test, fc), p)
    sig["day"] = d
    ms = settle_trades(sig, d, comm)
    rows = day_rows(ms, sig, d)
    meta["next_lag_s"] = ({q: round(float(v), 2) for q, v in
                           zip(("p50", "p90", "max"), np.nanpercentile(sig.next_lag, [50, 90, 100]))}
                          if len(sig) and np.isfinite(sig.next_lag).any() else None)
    return {"status": "done", "rows": rows, "trades": sig, "meta": meta}


def depth_check(train_days: dict, sp: dict | None = None) -> dict:
    """How far ``depth3`` moves the forecast, on the last stream day held: gbm_all_small fitted on the days before it
    with the stream's whole-ladder depth and with three levels, each scored on that day's trade checkpoints (RMSE of
    log SP) and the share of each rule's signals the two forecasts agree on."""
    days = sorted(train_days)
    if len(days) < 3:
        return {"note": "fewer than three stream days"}
    last, before = days[-1], {d: train_days[d] for d in days[:-1]}
    test = train_days[last]
    test = test[test.secs.isin([c for c, _ in RULES.values()])].reset_index(drop=True)
    sp = sp or spec()
    full_train = pd.concat([before[d] for d in sorted(before)], ignore_index=True)
    full = cl.fit_predict(full_train, test, sp)
    d3 = np.log(forecast(before, test, sp))
    rmse = lambda f: round(float(np.sqrt(np.nanmean((test.y.to_numpy() - f) ** 2))), 5)
    agree = {}
    for rule, (c, m) in RULES.items():
        a = ((test.secs == c) & (test.l1 > 1) & (1 - test.l1 / np.exp(full) > m)).to_numpy()
        b = ((test.secs == c) & (test.l1 > 1) & (1 - test.l1 / np.exp(d3) > m)).to_numpy()
        agree[rule] = {"full": int(a.sum()), "depth3": int(b.sum()), "both": int((a & b).sum())}
    return {"day": last, "rows": int(len(test)), "rmse_full_depth": rmse(full), "rmse_depth3": rmse(d3),
            "rmse_mid": rmse(test.l_mid.to_numpy()), "signals": agree}


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def day_boot(day, num, den, n: int = N_BOOT, seed: int = SEED) -> dict:
    """sum(num) / sum(den) over days and its 90% interval from a bootstrap over days of the same estimator."""
    d = pd.DataFrame({"d": np.asarray(day), "n": np.asarray(num, float), "e": np.asarray(den, float)}) \
        .groupby("d")[["n", "e"]].sum()
    if not len(d) or d.e.sum() <= 0:
        return {"days": int(len(d)), "point": None, "lo": None, "hi": None}
    point = float(d.n.sum() / d.e.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    nn, ee = d.n.to_numpy()[idx].sum(1), d.e.to_numpy()[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rep = np.where(ee > 0, nn / ee, np.nan)
    lo, hi = np.nanpercentile(rep, [5, 95])
    return {"days": int(len(d)), "point": point, "lo": float(lo), "hi": float(hi)}


def reading(ledger: pd.DataFrame, n_trials: int, held: list[str]) -> dict:
    """Each rule and arm over the ``held`` days: trades, the return a unit staked and a GBP matched with their day
    bootstrap intervals, the deflated Sharpe of the daily returns (days with a trade). The verdict per rule:
    ``confirmed`` if the checkpoint arm's 90% lower bound a unit staked is above zero, its deflated Sharpe is at least
    0.95 and the latency arm's point is above zero; ``refuted`` if the checkpoint arm's 90% upper bound is below zero;
    otherwise ``not_confirmed``."""
    from research.overfit import dsr_check
    pc = lambda v: None if v is None else round(100 * v, 3)
    x = ledger[ledger.day.isin(held)]
    out = {}
    for rule in RULES:
        r = {}
        for arm in ARMS:
            g = x[(x.rule == rule) & (x.arm == arm)]
            g = pd.concat([g, pd.DataFrame({"day": sorted(set(held) - set(g.day)), "stake": 0.0, "matched": 0.0,
                                            "net": 0.0, "trades": 0})], ignore_index=True)
            u, mt = day_boot(g.day, g.net, g.stake), day_boot(g.day, g.net, g.matched)
            dd = g.groupby("day")[["net", "stake"]].sum()
            dd = dd[dd.stake > 0]
            dsr = dsr_check((dd.net / dd.stake).to_numpy(), n_trials)
            r[arm] = {"days": len(held), "days_with_trades": int(len(dd)), "trades": int(g.trades.sum()),
                      "staked": round(float(g.stake.sum()), 2), "net": round(float(g.net.sum()), 4),
                      "per_stake_%": pc(u["point"]), "per_stake_90%": [pc(u["lo"]), pc(u["hi"])],
                      "per_matched_%": pc(mt["point"]), "per_matched_90%": [pc(mt["lo"]), pc(mt["hi"])],
                      "dsr": dsr.get("dsr"), "dsr_passed": bool(dsr.get("passed")), "dsr_note": dsr.get("reason"),
                      "n_trials": int(n_trials)}
        c, nx = r["checkpoint"], r["next_poll"]
        lo, hi = c["per_stake_90%"]
        if lo is not None and lo > 0 and c["dsr_passed"] and (nx["per_stake_%"] or 0) > 0:
            r["verdict"] = "confirmed"
        elif hi is not None and hi < 0:
            r["verdict"] = "refuted"
        else:
            r["verdict"] = "not_confirmed"
        out[rule] = r
    return out


# --------------------------------------------------------------------------------------------------------------------
# The ledger in S3
# --------------------------------------------------------------------------------------------------------------------

def day_status(store, day: str) -> dict | None:
    raw = store.get(f"{PREFIX}/days/{day}.json")
    return json.loads(raw) if raw else None


def held_days(store, start: str = START) -> list[str]:
    """The days done (books read, a forecast, the rules applied), from ``start``, in order."""
    out = []
    for k in sorted(store.listing(f"{PREFIX}/days/")):
        d = Path(k).stem
        if d >= start and k.endswith(".json"):
            s = day_status(store, d)
            if s and s.get("status") == "done":
                out.append(d)
    return out


def write_day(store, res: dict) -> None:
    d = res["meta"]["day"]
    if len(res["trades"]):
        t = res["trades"].copy()
        t["polled"] = pd.to_datetime(t.polled, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        store.put(f"{PREFIX}/trades/{d}.csv", t.to_csv(index=False).encode())
    if len(res["rows"]):
        store.put(f"{PREFIX}/rows/{d}.csv", res["rows"].to_csv(index=False).encode())
    store.put(f"{PREFIX}/days/{d}.json", json.dumps({"status": res["status"], **res["meta"]}, default=str,
                                                     indent=1).encode())


def rebuild_ledger(store, start: str = START) -> pd.DataFrame:
    """The cumulative ledger (one row a day, rule and arm, with running totals), rebuilt from the day files."""
    parts = []
    for d in held_days(store, start):
        raw = store.get(f"{PREFIX}/rows/{d}.csv")
        if raw:
            parts.append(pd.read_csv(io.BytesIO(raw), dtype={"day": str}))
    if not parts:
        return pd.DataFrame()
    led = pd.concat(parts, ignore_index=True).sort_values(["rule", "arm", "day"]).reset_index(drop=True)
    for c in ("trades", "stake", "matched", "net"):
        led[f"cum_{c}"] = led.groupby(["rule", "arm"])[c].cumsum()
    led["cum_per_stake"] = (led.cum_net / led.cum_stake.where(led.cum_stake > 0)).round(6)
    store.put(f"{PREFIX}/ledger.csv", led.to_csv(index=False).encode())
    return led


def read(store, start: str = START, n_trials: int | None = None, read_days: int = READ_DAYS) -> dict:
    """``running`` (counts only) until ``read_days`` days are held; then the verdict on the first ``read_days``,
    written once to verdict.json and returned from it ever after."""
    raw = store.get(f"{PREFIX}/verdict.json")
    if raw:
        return json.loads(raw)
    held = held_days(store, start)
    raw_l = store.get(f"{PREFIX}/ledger.csv")
    led = pd.read_csv(io.BytesIO(raw_l), dtype={"day": str}) if raw_l else pd.DataFrame()
    if len(held) < read_days:
        counts = {}
        if len(led):
            g = led[led.day.isin(held)].groupby(["rule", "arm"])[["signals", "trades"]].sum()
            counts = {f"{r}/{a}": {"signals": int(v.signals), "trades": int(v.trades)} for (r, a), v in g.iterrows()}
        return {"tag": TAG, "status": "running", "start": start, "days_held": len(held), "read_at": read_days,
                "first_day": held[0] if held else None, "last_day": held[-1] if held else None, "counts": counts,
                "note": "returns are withheld until the registered reading"}
    if n_trials is None:
        from research.greyhound.trial_count import greyhound_trials
        n_trials = greyhound_trials(len(RULES))
    use = held[:read_days]
    v = {"tag": TAG, "status": "read", "start": start, "days": use, "first_day": use[0], "last_day": use[-1],
         "read_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "commit": os.getenv("GITHUB_SHA") or "", "rules": reading(led, n_trials, use)}
    store.put(f"{PREFIX}/verdict.json", json.dumps(v, indent=1, default=str).encode())
    return v


def markdown(r: dict) -> str:
    md = [f"## Greyhound close-lab lays confirmed on the live-key books ({TAG})", "",
          "Paper only. gbm_all_small (depth_imb on three levels a side), lay at the best lay price with GBP2 or more "
          "at it when the forecast SP is more than 10% above it, closed at the BSP, 2% on each market's net; "
          "latency arm: the same order checked against the next poll.", ""]
    if r.get("status") == "running":
        md += [f"Running: {r['days_held']} of {r['read_at']} days held ({r.get('first_day')} to {r.get('last_day')}). "
               "Returns are withheld until the reading.", "", "| Rule / arm | Signals | Trades |", "|---|---|---|"]
        md += [f"| {k} | {v['signals']} | {v['trades']} |" for k, v in sorted(r.get("counts", {}).items())]
        return "\n".join(md)
    md += [f"Read once over {len(r['days'])} days, {r['first_day']} to {r['last_day']}.", "",
           "| Rule | Arm | Trades | Days with trades | % a unit staked | 90% (by day) | % a GBP matched | 90% | DSR | "
           "Verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    for rule, v in r["rules"].items():
        for arm in ARMS:
            a = v[arm]
            md.append(f"| {rule} | {arm} | {a['trades']} | {a['days_with_trades']} | {a['per_stake_%']} | "
                      f"{a['per_stake_90%']} | {a['per_matched_%']} | {a['per_matched_90%']} | {a['dsr']} "
                      f"(n {a['n_trials']}) | {v['verdict'] if arm == 'checkpoint' else ''} |")
    return "\n".join(md)


# --------------------------------------------------------------------------------------------------------------------
# The night's run
# --------------------------------------------------------------------------------------------------------------------

def frames_held(s3, bk) -> list[str]:
    """The days the close lab has built frames for (s3 close_lab/frames_v2/<day>.parquet)."""
    out, tok = [], None
    while True:
        r = s3.list_objects_v2(Bucket=bk, Prefix=f"{cl.PREFIX}/{cl.FRAMES}/",
                               **({"ContinuationToken": tok} if tok else {}))
        out += [Path(o["Key"]).stem for o in r.get("Contents", []) if o["Key"].endswith(".parquet")]
        if not r.get("IsTruncated"):
            return sorted(out)
        tok = r["NextContinuationToken"]


def attempted_days(store, start: str = START) -> set:
    """Every day with a status file (done, or found without books, a frame or a forecast): never run again unasked."""
    return {Path(k).stem for k in store.listing(f"{PREFIX}/days/") if k.endswith(".json") and Path(k).stem >= start}


def due_days(start: str, today: date, attempted: set, n_done: int, frames: list[str],
             read_days: int = READ_DAYS) -> list[str]:
    """The days to run: from ``start`` to yesterday, not yet attempted, whose day before the close lab has framed (so
    every training day the close lab will build before it is held), until ``read_days`` are held."""
    if not frames:
        return []
    out, d = [], date.fromisoformat(start)
    while d < today and n_done + len(out) < read_days:
        k = f"{d:%Y-%m-%d}"
        if k not in attempted and max(frames) >= f"{d - timedelta(days=1):%Y-%m-%d}":
            out.append(k)
        d += timedelta(days=1)
    return out


def main(argv=None) -> int:
    from betfair_recorder import _read_day_csv, bucket, s3_client, uk_today
    from greyhound.costs import commission
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default=START, help="the first test day (the first full day after the merge)")
    ap.add_argument("--date", default=None, help="run this one day (again, with --redo)")
    ap.add_argument("--redo", action="store_true", help="run a day already done again (before the reading only)")
    ap.add_argument("--read-only", action="store_true", help="read the ledger; run no day")
    ap.add_argument("--no-depth-check", action="store_true")
    ap.add_argument("--out", default="out/close_confirm")
    a = ap.parse_args(argv)
    store, s3, bk = Store(), s3_client(), bucket()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    verdict_held = store.get(f"{PREFIX}/verdict.json") is not None
    if not a.read_only and not verdict_held:
        frames = frames_held(s3, bk)
        today = uk_today()
        if a.date:
            st = day_status(store, a.date)
            todo = [] if (st and st.get("status") == "done" and not a.redo) else [a.date]
            todo = [d for d in todo if d >= a.start and d < f"{today:%Y-%m-%d}"]
        else:
            todo = due_days(a.start, today, attempted_days(store, a.start), len(held_days(store, a.start)), frames)
        cache: dict = {}
        sp = spec()
        cols = None
        for d in todo:
            day = date.fromisoformat(d)
            books = _read_day_csv(day, BOOKS, s3=s3)
            if books is None and day > today - timedelta(days=2):
                log.info("%s: no live books yet; left for the next run", d)
                continue
            for fd in (x for x in frames if x < d and x not in cache):
                raw = s3.get_object(Bucket=bk, Key=f"{cl.PREFIX}/{cl.FRAMES}/{fd}.parquet")["Body"].read()
                f = pd.read_parquet(io.BytesIO(raw))
                if cols is None:
                    feats = [c for fam in sp["features"] for c in cl.FEATURES[fam]]
                    cols = sorted(set(feats) | {"market", "sid", "check", "secs", "y", "l_mid", "l1", "bs1", "bs2",
                                                "bs3", "ls1", "ls2", "ls3"})
                cache[fd] = f[[c for c in cols if c in f]]
            train = {x: cache[x] for x in frames if x < d}
            pr = store.get(f"greyhound/live/predictions/{d}.csv")
            preds = pd.read_csv(io.BytesIO(pr), dtype={"market_id": str}) if pr else None
            res = run_day(day, books, _read_day_csv(day, MARKETS, s3=s3), _read_day_csv(day, RECORDER_BOOKS, s3=s3),
                          _read_day_csv(day, RECORDER_MARKETS, s3=s3), preds, train, commission())
            if res["status"] == "done" and not a.no_depth_check:
                try:
                    res["meta"]["depth_check"] = depth_check(train, sp)
                except Exception as exc:                         # a diagnostic never stops the day
                    res["meta"]["depth_check"] = {"note": str(exc)[:300]}
            res["meta"].update({"commit": os.getenv("GITHUB_SHA") or "", "spec_hash": sp.get("hash"),
                                "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
            log.info("%s: %s %s", d, res["status"], json.dumps(res["meta"], default=str)[:600])
            write_day(store, res)
        rebuild_ledger(store, a.start)
    r = read(store, a.start)
    (out / "close_confirm.json").write_text(json.dumps(r, indent=1, default=str))
    (out / "close_confirm.md").write_text(markdown(r) + "\n")
    print(markdown(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

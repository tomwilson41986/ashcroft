"""A past US racing day replayed through the Tom paper rules (the owner, 11 Dec 2026: "merge 642 and replay 10 Dec").

A REPLAY IS NOT A PAPER BET. It applies the rules to the RECORDED book of a night that has already been raced (the
stream review's runner table), not to a live decision taken before the off, so nothing it writes can count as a
paper bet of us-tom-paper-1210 or us-tom-paper-2-1210. It is descriptive only: it adds no line to the research ledger
and no trial, every record carries ``replay: true`` and ``paper: false``, and it is written under its own prefix
(s3 sources/us/tom_paper/replay/), which the registered reads never list (us/tom_paper._settled_and_nights also drops
any row marked replay, wherever it lies).

No Betfair at all: no login, no catalogue read from Betfair, no book read, no order route. S3 in, S3 and files out.

THE STEPS, for the day D:

  1. The forecasts, by the forecast job's own code (us/tom_paper.run_forecast): the us-stream recorder's catalogue
     (s3 betfair_stream/us/<D>/catalogue.json), us/data.build_targets, us/starters.build, the frozen fit's
     us/tom_model.predict. Every source is cut to rows dated before D first (``cut_before_day``): the targets, the
     US_Data clean table, each block source, and the HRN database (D's cards kept only from morning pages fetched by
     the forecast job's 13:53 UTC start; D's results and later days dropped). ``leak_guard`` refuses to go on if a
     row dated on or after D survives.
  2. The night's book: s3 sources/us/review/<D>_runners.parquet (us/review_day.py), best back, best lay and last
     traded price at T-60, T-30, T-15, T-10, T-5 and T-2, the BSP and the result. Its offer SIZES: the best back's
     size (``bbsize_t<k>``) is there; the best lay's size is NOT, only the money on the top three lay levels
     (``layd3_t<k>``). So a lay's fill feasibility is "no data found"; no size is made up. A missing table is rebuilt
     from the tape with us/review_day.scan (read-only; written only to the replay prefix), else the replay stops.
  3. Each rule at its mark with the live takeable rules (us/tom_paper.Watch.decide): ACTIVE at the mark, a forecast,
     a last traded price in 1.01-1000 that changed no more than 5 minutes before the mark, the threshold test on that
     price, a race skipped when a non-runner traded at the mark or the market was in play or not OPEN, a market with
     no book within 60 seconds of its mark missed. The price's age, the market's status and the runners' status at
     the mark come from the tape (``tape_marks``); without the tape those tests fall back to the runner table (its
     final status, its turn time) and the age is "no data found" (each bet says ``fresh_checked: false``).
     Priced two ways: the lay at the T-60 best lay offer and at the LTP; the back at the T-15 best back offer and at
     the LTP.
  4. Settled at the runner table's BSP and result (us/tom_paper.settle_day; a bet in a race where a runner trading
     at the mark did not run is void), commission us.config.COMMISSION_US on each market's net (us/settle.py), both
     stakings: level GBP1 and the descriptive one (to win GBP2 on a back, GBP2 liability on a lay).
  5. Written to s3 sources/us/tom_paper/replay/<D>.jsonl (every record) and <D>.json (the summary): bets per rule,
     CLV against the BSP, P&L at each mark and staking, the winners, the join counts and the runners dropped with
     their reasons.

AS LIVE (``--as-live``, off by default: without it a replay is as it was). The US review of 17 Dec 2026 found the
nightly forecast and its replay up to 0.14 apart in p_tom_blind for the same runner (replays of 12-14 Dec against
forecasts/<D>.parquet). Two inputs differ, both read from the two jobs' own reports:

  - the day's HRN cards. us/hrn_feed.py fetches the morning pages at 12:47 UTC and again at 16:11 UTC, and a second
    fetch replaces the page row and its fetch time (hrn_feed.store). ``cut_hrn_db`` drops a morning page fetched
    after 13:53 UTC, so on a day whose cards were fetched again it drops every card the forecast job held
    (hrn_on_card_tonight: 919 live against 0 in the replay on 12 Dec, 591 against 0 on 13 Dec).
  - the targets. The forecast job of D held the price files to D-2 (history to 2026-12-10 on 12 Dec); the replay,
    run days later, holds D-1 too (to 2026-12-11).
With ``--as-live`` the replay reads the forecast job's own report (s3 sources/us/tom_paper/forecasts/<D>.json), cuts
the targets to the last day that job held, cuts the HRN database at that job's build time and KEEPS the day's
morning cards whatever their fetch time, counting those fetched again later (such a card may carry a scratch the
forecast job did not see: said in the report, not hidden). It writes under replay/as_live/, never over a replay
already stored.

    python -m us.tom_paper --replay --date 2026-12-10 --catalogue s3 --tape s3 --out out/
    python -m us.tom_paper --replay --as-live --date 2026-12-12 --catalogue s3 --tape s3 --out out/
"""

from __future__ import annotations

import gzip
import heapq
import io
import json
import logging
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from us import tom_paper as P

log = logging.getLogger(__name__)

REPLAY_PREFIX = f"{P.PREFIX}/replay"
AS_LIVE_PREFIX = f"{REPLAY_PREFIX}/as_live"                 # --as-live: its own prefix, never over a stored replay
RUNNERS_KEY = "us/review/{day}_runners.parquet"            # us/review_day.py OUT_PREFIX
TAPE_PREFIX = "betfair_stream/us/{day}/"                   # bucket root, us/stream_record.py
#: the forecast job's start (us-tom-paper.yml cron '53 13 * * *', UTC): an HRN page fetched later was not there
FORECAST_AT_UTC = "13:53:00"
SEEN_LATE_SECONDS = 60.0                                    # us/review_day.py: a mark first seen later is not read
NOTE = ("a replay of the recorded book, not a live decision: descriptive only, never a paper bet, no ledger line, "
        "no trial; the registered reads ignore it")
LAY_SIZE_NOTE = (f"{P.NONE}: the runner table holds no best lay size (layd3 is the money on the top three lay "
                 "levels, not the best offer's)")


# --------------------------------------------------------------------------------------------- the leak guard (1)

def cut_frame(df: pd.DataFrame | None, col: str, day: str) -> pd.DataFrame | None:
    """Only the rows dated strictly before ``day``."""
    if df is None or col not in df:
        return df
    return df[pd.to_datetime(df[col], errors="coerce") < pd.Timestamp(day)].copy()


def leak_guard(day: str, frames: dict) -> dict:
    """Each (frame, date column) must hold no row dated on or after ``day``: raises if one does. Returns the counts
    and the latest date of each frame."""
    out = {}
    for name, (df, col) in frames.items():
        if df is None or col not in df or not len(df):
            out[name] = {"rows": 0 if df is None else int(len(df)), "latest": None}
            continue
        d = pd.to_datetime(df[col], errors="coerce")
        late = int((d >= pd.Timestamp(day)).sum())
        if late:
            raise ValueError(f"leak: {name} holds {late} rows dated on or after {day}")
        out[name] = {"rows": int(len(df)), "latest": str(d.max())[:10] if d.notna().any() else None}
    return out


def cut_hrn_db(src: str, dst: str, day: str, at_utc: str | None = None, keep_day_morning: bool = False) -> dict:
    """A copy of the HRN database as the forecast job would have read it on ``day``: later days dropped, ``day``'s
    results dropped, ``day``'s cards kept only from morning pages fetched by ``at_utc`` (default the forecast job's
    13:53 UTC start). The source file is not touched.

    ``keep_day_morning`` (--as-live): a morning page of ``day`` is kept whatever its fetch time. us/hrn_feed.store
    replaces a page and its fetch time when the card is fetched again (16:11 UTC), so the time held is the LAST
    fetch, not the first, and the default cut drops a card the forecast job did hold. The pages kept past the cut
    are counted (``day_morning_pages_kept_past_the_cut``): each may carry a scratch marked after the forecast."""
    at = pd.Timestamp(f"{day}T{at_utc or FORECAST_AT_UTC}Z")
    shutil.copyfile(src, dst)
    con = sqlite3.connect(dst)
    rep: dict = {"cut_at_utc": at.strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        late: list = []
        if "pages" in tables:
            kept_past = 0
            for slug, rd, kind, fetched in con.execute(
                    "select slug, race_date, kind, fetched_at_utc from pages where race_date = ?", (day,)):
                t = pd.to_datetime(fetched, errors="coerce", utc=True)
                if keep_day_morning and kind == "morning":
                    kept_past += int(pd.isna(t) or t > at)
                    continue
                if kind != "morning" or pd.isna(t) or t > at:
                    late.append((slug, rd, kind))
            if keep_day_morning:
                rep["day_morning_pages_kept_past_the_cut"] = kept_past
            rep["pages_dropped"] = con.execute("delete from pages where race_date > ?", (day,)).rowcount
            for k in late:
                rep["pages_dropped"] += con.execute("delete from pages where slug=? and race_date=? and kind=?",
                                                    k).rowcount
        if "entries" in tables:
            n = con.execute("delete from entries where race_date > ?", (day,)).rowcount
            n += con.execute("delete from entries where race_date = ? and kind != 'morning'", (day,)).rowcount
            for k in late:
                n += con.execute("delete from entries where slug=? and race_date=? and kind=?", k).rowcount
            rep["entries_dropped"] = n
        if "results" in tables:
            rep["results_dropped"] = con.execute("delete from results where race_date >= ?", (day,)).rowcount
        con.commit()
    finally:
        con.close()
    return rep


# ------------------------------------------------------------------------------------------------- the tape (2, 3)

def tape_parts(day: str, tape: str):
    """A function giving the tape's parts one at a time as lists of lines: from S3 (``tape='s3'``, read-only, the
    bucket root's betfair_stream/us/<day>/), or from a local folder of .jsonl.gz parts. None if there are none."""
    from us.review_day import salvage
    if tape == "s3":
        from betfair_recorder import bucket, s3_client
        s3, b = s3_client(), bucket()
        keys, tok = [], None
        while True:
            r = s3.list_objects_v2(Bucket=b, Prefix=TAPE_PREFIX.format(day=day), **({"ContinuationToken": tok} if tok else {}))
            keys += [o["Key"] for o in r.get("Contents", [])]
            if not r.get("IsTruncated"):
                break
            tok = r["NextContinuationToken"]
        parts = sorted(k for k in keys if k.endswith(".jsonl.gz"))
        read = lambda k: s3.get_object(Bucket=b, Key=k)["Body"].read()
    else:
        parts = sorted(str(p) for p in Path(tape).glob("*.jsonl.gz"))
        read = lambda k: Path(k).read_bytes()
    if not parts:
        return None

    def gen():
        for k in parts:
            raw = read(k)
            try:
                yield gzip.decompress(raw).decode("utf-8", "replace").splitlines()
            except Exception:                         # a part cut short: its whole lines (us/review_day.salvage)
                yield salvage(raw)
    gen.parts = len(parts)
    return gen


def tape_marks(lines_by_part, marks: dict) -> dict:
    """The book at each mark, from the tape: ``marks`` is {market id: [(minutes, mark time UTC), ...]}. Returns
    {(market id, minutes): {...}} with the time of the first line at or after the mark, whether it came too late
    (more than 60 seconds after the mark, or after a silence that long: us/review_day.py's rule), the market's status
    and in-play flag, and each runner's status, last traded price and its age at the mark in minutes. A change is
    dated when it reached the tape; one carried by the first market message after a break (or an image) is dated at
    the line before the break, so an age is never under the true age (the live watch's rule). A price seen first in
    an image has no known change time (age None: not takeable, as live)."""
    from research.greyhound.stream_replay import apply
    from us.review_day import CATCH_UP, GAP_SECONDS, _lines
    markets: dict = {}
    last: dict = {}
    due = [(t, mid, k) for mid, xs in marks.items() for k, t in xs]
    heapq.heapify(due)
    out: dict = {}
    prev = None
    catch_up = False
    for lines in lines_by_part:
        for t, msg in _lines(lines):
            quiet = (t - prev).total_seconds() if prev is not None else 0.0
            if msg.get("op") == "connection" or quiet > GAP_SECONDS:
                catch_up = True
            while due and due[0][0] <= t:
                c, mid, k = heapq.heappop(due)
                m = markets.get(mid)
                late = quiet > SEEN_LATE_SECONDS or (t - c).total_seconds() > SEEN_LATE_SECONDS or m is None
                rec = {"seen_utc": P._z(t), "late": bool(late)}
                if m is not None and not late:
                    st = {int(r.get("id")): str(r.get("status")) for r in m.defn.get("runners", []) or []}
                    rec.update(status=str(m.defn.get("status")), inplay=bool(m.inplay), runners={
                        sid: {"status": st.get(sid), "ltp": r.ltp,
                              "age_min": (None if (last.get(mid, {}).get(sid) or (None, None))[1] is None
                                          else round((c - last[mid][sid][1]).total_seconds() / 60.0, 3))}
                        for sid, r in m.runners.items()})
                out[(mid, k)] = rec
            before = prev
            prev = t
            if msg.get("op") != "mcm":
                continue
            caught = catch_up or msg.get("ct") in CATCH_UP
            if (msg.get("mc") or msg.get("ct") in CATCH_UP) and msg.get("segmentType") in (None, "SEG_END"):
                catch_up = False
            for mc in msg.get("mc") or []:
                if str(mc.get("id")) not in marks:
                    continue
                mid, _ = apply(markets, mc)
                m, st = markets[mid], last.setdefault(mid, {})
                img = bool(mc.get("img"))
                for rc in mc.get("rc") or []:
                    sid = int(rc["id"])
                    p = m.runners[sid].ltp
                    old = st.get(sid)
                    if old is None:
                        st[sid] = (p, None if (img or caught or p is None) else t)
                    elif p != old[0]:
                        st[sid] = (p, before if (caught or img) and before is not None else t)
    for _, mid, k in due:                                  # marks the tape never reached
        out.setdefault((mid, k), {"seen_utc": None, "late": True})
    return out


# ----------------------------------------------------------------------------------------- the rules on the book (3)

def _ts(x):
    t = pd.to_datetime(x, errors="coerce", utc=True)
    return None if pd.isna(t) else t.to_pydatetime()


def _f(x):
    return P._num(x)


def apply_rule(day: str, fc: pd.DataFrame, run: pd.DataFrame, rule: dict, marks: dict | None = None) -> dict:
    """One rule over the night's runner table at its mark, with the live takeable rules (us/tom_paper.Watch.decide).
    ``marks`` is tape_marks' output (the price's age and the status at the mark); without it the age is unknown
    (bets marked ``fresh_checked: false``) and the status falls back to the table's final status and turn time.
    Returns the bets (replay records), the mark lines and the counts."""
    side, k = rule["side"], int(rule["mark_min"])
    lab = f"t{k}"
    f = fc[pd.to_numeric(fc["forecast_bsp"], errors="coerce") > 1].copy()
    fmap = {(str(r.bf_market_id), int(r.selection_id)): r for r in f.itertuples(index=False)}
    off = {str(m): o for m, o in zip(f["bf_market_id"], f["off_utc"]) if isinstance(o, str) and o}
    priced = f.groupby("bf_market_id")["selection_id"].size().to_dict()
    by_m = {m: g for m, g in run.groupby(run["market_id"].astype(str))} if len(run) else {}
    bets, lines = [], []
    for mid in sorted(off):
        o = P._utc(off[mid])
        mark = o - timedelta(minutes=k)
        line = {"rule": rule["id"], "market_id": mid, "off_utc": P._z(o), "mark_utc": P._z(mark),
                "runners_priced": int(priced.get(mid, 0)), "bets": 0}
        g = by_m.get(mid)
        if g is None:
            lines.append({**line, "skipped": "market not in the runner table"})
            continue
        tm = (marks or {}).get((mid, k)) if marks is not None else None
        seen = g[f"seen_{lab}"].dropna()
        late_tbl = bool(g[f"late_{lab}"].fillna(False).astype(bool).any())
        if marks is not None and (tm is None or tm.get("late")):
            lines.append({**line, "skipped": "no book within 60 seconds of the mark (tape)"})
            continue
        if marks is None and (seen.empty or late_tbl):
            lines.append({**line, "skipped": "no book within 60 seconds of the mark (runner table)"})
            continue
        line["read_utc"] = tm["seen_utc"] if tm else _iso(seen.iloc[0])
        if tm is not None:
            if tm.get("inplay") or str(tm.get("status")) != "OPEN":
                lines.append({**line, "skipped": f"market {tm.get('status')}{' in play' if tm.get('inplay') else ''} "
                                                 "at the mark"})
                continue
        else:
            turn = _ts(g["turn"].iloc[0]) if "turn" in g else None
            if turn is not None and turn <= mark:
                lines.append({**line, "skipped": "market in play at the mark (runner table turn)"})
                continue
        rows = {int(r.selection_id): r for r in g.itertuples(index=False)}
        tr = (tm or {}).get("runners") or {}
        status = {s: (tr.get(s, {}).get("status") if tm is not None else str(getattr(r, "status", None)))
                  for s, r in rows.items()}
        removed = [s for s, st in status.items() if st == "REMOVED"]
        traded_at_mark = sorted(s for s, r in rows.items() if _f(getattr(r, f"ltp_{lab}")) is not None)
        line["runners_active"] = int(sum(1 for st in status.values() if st not in ("REMOVED",)))
        traded_nr = [s for s in removed if s in traded_at_mark]
        if traded_nr:
            why = "a non-runner trading at the mark" if tm is not None else \
                "a non-runner trading at the mark (runner table final status: skipped or void live)"
            lines.append({**line, "skipped": why, "non_runners_traded": traded_nr})
            continue
        line["traded_at_mark"] = traded_at_mark
        why: dict[str, int] = {}
        for sid, r in rows.items():
            if status[sid] == "REMOVED":
                why["removed (a non-runner)"] = why.get("removed (a non-runner)", 0) + 1
                continue
            if tm is not None and status[sid] not in ("ACTIVE",):
                why[f"not ACTIVE at the mark ({status[sid]})"] = why.get(f"not ACTIVE at the mark ({status[sid]})", 0) + 1
                continue
            fr = fmap.get((mid, sid))
            if fr is None:
                why["runner without a forecast"] = why.get("runner without a forecast", 0) + 1
                continue
            ltp = _f(getattr(r, f"ltp_{lab}"))
            if ltp is None:
                why["no price at the mark"] = why.get("no price at the mark", 0) + 1
                continue
            if not P.PRICE_MIN <= ltp <= P.PRICE_MAX:
                why["price outside the range"] = why.get("price outside the range", 0) + 1
                continue
            age = (tr.get(sid) or {}).get("age_min") if tm is not None else None
            if tm is not None and (age is None or age > P.FRESH_MIN):
                why["price older than 5 min or of unknown age"] = why.get("price older than 5 min or of unknown age", 0) + 1
                continue
            lim = rule["factor"] * float(fr.forecast_bsp)
            if not (ltp > lim if side == "back" else ltp < lim):
                continue
            bets.append(record(day, rule, mid, sid, fr, r, lab, ltp, age, tm is not None, o, mark,
                               line["read_utc"], traded_at_mark, int(priced.get(mid, 0)),
                               tape_ltp=(tr.get(sid) or {}).get("ltp") if tm is not None else None))
            line["bets"] += 1
        in_fc = {s for (m_, s) in fmap if m_ == mid}
        miss = len(in_fc - set(rows))
        if miss:
            line["forecast_runners_not_in_the_table"] = miss
        line["not_takeable"] = why
        lines.append(line)
    return {"bets": bets, "marks": lines}


def _iso(x):
    t = _ts(x)
    return P._z(t) if t else None


def record(day, rule, mid, sid, fr, r, lab, ltp, age, fresh_checked, off, mark, read_utc, traded_at_mark, priced,
           tape_ltp=None) -> dict:
    """One replay record, in the live record's shape (us/tom_paper.Watch.record), marked replay and never paper."""
    side = rule["side"]
    best_p = _f(getattr(r, f"bb_{lab}" if side == "back" else f"bl_{lab}"))
    fb = float(fr.forecast_bsp)
    lim = rule["factor"] * fb
    rec = {"replay": True, "paper": False, "replay_of": rule["tag"], "note": NOTE, "rule": rule["id"], "side": side,
           "day": day, "market_id": mid, "selection_id": int(sid), "horse": getattr(fr, "horse", None),
           "track": getattr(fr, "track", None), "race_no": P._num(getattr(fr, "race_no", None)),
           "off_utc": P._z(off), "mark_utc": P._z(mark), "read_utc": read_utc,
           "ltp": ltp, "ltp_age_min": age, "fresh_checked": bool(fresh_checked),
           f"best_{side}_price": best_p,
           f"{side}_depth3": _f(getattr(r, f"backd3_{lab}" if side == "back" else f"layd3_{lab}")),
           "p_tom_blind": float(fr.p_tom_blind), "forecast_bsp": round(fb, 4), "threshold_price": round(lim, 4),
           "test": f"ltp {ltp} {'>' if side == 'back' else '<'} {rule['factor']} x forecast {round(fb, 4)}",
           "best_offer_passes_test": bool(best_p is not None and (best_p > lim if side == "back" else best_p < lim)),
           "backer_stake": P.BACKER_STAKE, "staking_variable": rule["variable"],
           "stake_variable_ltp": round(P.stake_variable(side, ltp), 4) if ltp > 1 else None,
           "stake_variable_best_offer": round(P.stake_variable(side, best_p), 4) if best_p and best_p > 1 else None,
           "runners_priced": priced, "traded_at_mark": traded_at_mark,
           "book_from": f"s3 sources/{RUNNERS_KEY.format(day=day)} ({lab})"}
    if side == "back":
        rec["best_back_size"] = _f(getattr(r, f"bbsize_{lab}"))
    else:
        rec["best_lay_size"] = None                       # never invented: the table has no best lay size
        rec["best_lay_size_note"] = LAY_SIZE_NOTE
        rec["liability_ltp"] = round(P.BACKER_STAKE * (ltp - 1), 2)
        rec["liability_best_offer"] = round(P.BACKER_STAKE * (best_p - 1), 2) if best_p else None
    if tape_ltp is not None and abs(float(tape_ltp) - ltp) > 1e-9:
        rec["tape_ltp_differs"] = float(tape_ltp)
    return rec


# ----------------------------------------------------------------------------------------------- settle, report (4-6)

def settle(bets: list[dict], run: pd.DataFrame) -> tuple[list[dict], dict]:
    """The bets at the runner table's BSP and result (us/tom_paper.settle_day, its void rule)."""
    t = run[["market_id", "selection_id", "bsp", "won"]].copy() if len(run) else None
    return P.settle_day(bets, t, [])


def rule_summary(rule: dict, res: dict, settled: list[dict], srep: dict) -> dict:
    side = rule["side"]
    s = pd.DataFrame(settled)
    marks = res["marks"]
    why: dict = {}
    for m in marks:
        for k_, v in (m.get("not_takeable") or {}).items():
            why[k_] = why.get(k_, 0) + v
    out = {"rule": rule["id"], "replay_of": rule["tag"], "side": side, "mark_minutes": rule["mark_min"],
           "markets_forecast": len(marks), "markets_with_a_decision": sum(1 for m in marks if "skipped" not in m),
           "markets_skipped": P._count(m["skipped"] for m in marks if m.get("skipped")),
           "runners_not_takeable": why, "bets": len(settled),
           "bets_fresh_checked": int(sum(1 for b in settled if b.get("fresh_checked"))),
           "bets_best_offer_passes_test": int(sum(1 for b in settled if b.get("best_offer_passes_test"))),
           "settle": srep}
    if not len(s):
        out["measures"] = P.NONE
        out["winners"] = []
        out["fill"] = P.NONE
        return out
    m = P.measure(s.drop(columns=["best_lay_size"], errors="ignore"))
    if side == "lay":
        m.pop("fill", None)
        out["fill"] = f"{P.NONE}: the runner table has no best lay size"
    else:
        base = s[s["void"] != True]                     # noqa: E712
        size = pd.to_numeric(base.get("best_back_size"), errors="coerce")
        out["fill"] = {"bets": int(len(base)), "with_a_size": int(size.notna().sum()),
                       "best_offer_size_at_least_gbp2": int((size >= P.FILL_STAKE_GBP).sum()),
                       "share_of_those_with_a_size": (P._r(float((size[size.notna()] >= P.FILL_STAKE_GBP).mean()), 4)
                                                      if size.notna().any() else None),
                       "size_unit": "the stream's size, as recorded (assumed GBP, the account's currency)"}
        m.pop("fill", None)
    out["measures"] = m
    ok = s[(s["void"] != True) & (s["won"] == 1)]          # noqa: E712
    out["winners"] = [{k_: x.get(k_) for k_ in ("market_id", "selection_id", "horse", "track", "race_no", "ltp",
                                               f"best_{side}_price", "bsp")} for x in ok.to_dict("records")]
    out["winners_n"] = int(len(ok))
    return out


def joins(fc: pd.DataFrame, run: pd.DataFrame) -> dict:
    """The forecast joined to the runner table on (market, selection): the counts and the runners dropped, with why."""
    f = fc.assign(m=fc["bf_market_id"].astype(str), s=fc["selection_id"].astype(int))
    keep = [c for c in ("market_id", "selection_id", "status") if c in run]
    r = run[keep].assign(m=run["market_id"].astype(str), s=run["selection_id"].astype(int)) if len(run) else \
        pd.DataFrame(columns=["m", "s", "status"])
    fk, rk = set(zip(f["m"], f["s"])), set(zip(r["m"], r["s"]))
    fm, rm = set(f["m"]), set(r["m"])
    no_fc = f[~(pd.to_numeric(f["forecast_bsp"], errors="coerce") > 1)]
    return {"forecast_runners": int(len(f)), "forecast_markets": len(fm),
            "forecast_runners_without_a_forecast_price": int(len(no_fc)),
            "table_runners": int(len(r)), "table_markets": len(rm),
            "joined_runners": len(fk & rk), "joined_markets": len(fm & rm),
            "dropped": {
                "forecast runner, market not in the runner table": int(sum(1 for m, _ in fk if m not in rm)),
                "forecast runner, market in the table but not the selection": int(sum(1 for m, s in fk
                                                                                        if m in rm and (m, s) not in rk)),
                "table runner in a forecast market with no forecast": int(sum(1 for m, s in rk
                                                                              if m in fm and (m, s) not in fk)),
                "table runner in a market not forecast": int(sum(1 for m, _ in rk if m not in fm))},
            "table_status_in_forecast_markets": (r[r["m"].isin(fm)]["status"].astype(str).value_counts().to_dict()
                                                 if "status" in r else P.NONE)}


def columns_report(run: pd.DataFrame) -> dict:
    cols = list(run.columns)
    return {"columns": cols, "n_columns": len(cols),
            "best_back_size_present": [c for c in cols if c.startswith("bbsize_")],
            "best_lay_size_present": [c for c in cols if c.startswith(("blsize_", "best_lay_size"))] or P.NONE,
            "lay_depth3_present": [c for c in cols if c.startswith("layd3_")],
            "back_depth3_present": [c for c in cols if c.startswith("backd3_")]}


def replay(day: str, fc: pd.DataFrame, run: pd.DataFrame, marks: dict | None) -> tuple[list[dict], dict]:
    """Both rules over the night: the records (every one replay: true) and the summary."""
    rows, rules = [], {}
    for rule in P.RULES.values():
        res = apply_rule(day, fc, run, rule, marks)
        settled, srep = settle(res["bets"], run)
        rows += settled
        rules[rule["id"]] = rule_summary(rule, res, settled, srep)
        rules[rule["id"]]["marks"] = res["marks"]
    assert all(r.get("replay") is True and r.get("paper") is False for r in rows)
    rep = {"day": day, "replay": True, "note": NOTE, "commission": P.COMMISSION, "joins": joins(fc, run),
           "runner_table": columns_report(run), "freshness": ("tape" if marks is not None else
                                                              f"{P.NONE}: no tape, the price's age is not known"),
           "rules": rules}
    return rows, rep


# ------------------------------------------------------------------------------------------------------- the run

def live_inputs(store, day: str) -> dict | None:
    """What the forecast job of ``day`` held, from its own report (s3 sources/us/tom_paper/forecasts/<day>.json):
    when it was built, the last day of its targets and how many of the night's runners were on an HRN card. None
    when the report is not there or carries no build time."""
    raw = store.get(f"{P.PREFIX}/forecasts/{day}.json")
    if not raw:
        return None
    try:
        doc = json.loads(raw)
    except ValueError:
        return None
    built = str(doc.get("built_utc") or "")
    if len(built) < 19 or built[:10] != day:
        return None
    dates = (doc.get("targets") or {}).get("history_dates") or [None, None]
    return {"report": store.where(f"{P.PREFIX}/forecasts/{day}.json"), "built_utc": built,
            "at_utc": built[11:19], "targets_last": str(dates[1])[:10] if dates[1] else None,
            "targets_history_rows": (doc.get("targets") or {}).get("history_rows"),
            "hrn_on_card_tonight": (doc.get("starters") or {}).get("hrn_on_card_tonight")}


def run(day: str, cat: list[dict], store, tmp: Path, out: Path, sources: dict, drf: str | None,
        tape: str = "s3", as_live: bool = False) -> dict:
    """The replay of ``day`` end to end. Never reaches Betfair. ``as_live``: the sources cut to what the forecast
    job of the day held (``live_inputs``), written under AS_LIVE_PREFIX; off, the replay is as it always was."""
    rep: dict = {"day": day, "replay": True, "note": NOTE, "built_utc": P._z(datetime.now(timezone.utc))}
    pre, kw = REPLAY_PREFIX, {}
    if as_live:
        li = live_inputs(store, day)
        if li is None:
            raise SystemExit(f"{P.NONE}: {store.where(f'{P.PREFIX}/forecasts/{day}.json')}: no forecast report "
                             "of the day, so --as-live has nothing to cut to")
        pre, kw, rep["as_live"] = AS_LIVE_PREFIX, {"as_live": li}, li
    fc, rep["forecast"] = P.run_forecast(day, cat, store, tmp, sources, drf, cut_before_day=True, **kw)
    fc.to_parquet(out / f"replay_forecast_{day}.parquet", index=False)
    store.put_parquet(f"{pre}/forecasts/{day}.parquet", fc)
    key = RUNNERS_KEY.format(day=day)
    runners = store.get_parquet(key)
    parts = tape_parts(day, tape) if tape and tape != "none" else None
    rep["tape"] = {"source": tape, "parts": getattr(parts, "parts", 0)} if parts else f"{P.NONE} ({tape})"
    if runners is None:
        if parts is None:
            raise SystemExit(f"{P.NONE}: {store.where(key)} and no tape for {day}: nothing to replay")
        from us.review_day import scan
        win = {str(m["market_id"]) for m in cat if m.get("type") == "WIN"} or None
        runners = scan(parts(), win).astype({"off": str, "turn": str})
        store.put_parquet(f"{pre}/runners/{day}.parquet", runners)
        rep["runner_table_from"] = "rebuilt from the tape by us/review_day.scan (the review's table was missing)"
    else:
        rep["runner_table_from"] = store.where(key)
    marks = None
    if parts is not None:
        want: dict = {}
        for m, o in zip(fc["bf_market_id"].astype(str), fc["off_utc"]):
            if isinstance(o, str) and o:
                want[m] = [(r["mark_min"], P._utc(o) - timedelta(minutes=r["mark_min"])) for r in P.RULES.values()]
        marks = tape_marks(parts(), want)
    rows, body = replay(day, fc, runners, marks)
    rep.update(body)
    text = "".join(json.dumps(x, default=str) + "\n" for x in rows).encode()
    store.put(f"{pre}/{day}.jsonl", text)
    (out / f"replay_{day}.jsonl").write_bytes(text)
    summ = json.dumps(rep, indent=1, default=str)
    store.put(f"{pre}/{day}.json", summ.encode())
    (out / f"replay_{day}.json").write_text(summ)
    return rep


def brief(rep: dict) -> dict:
    """The headline of a replay summary: bets, CLV and P&L at each mark and staking, winners, joins."""
    out = {"day": rep["day"], "replay": True, "joins": rep.get("joins"), "freshness": rep.get("freshness")}
    for rid, r in (rep.get("rules") or {}).items():
        m = r.get("measures")
        line = {"bets": r["bets"], "winners": r.get("winners_n", 0), "fill": r.get("fill"),
                "markets_skipped": r.get("markets_skipped"), "runners_not_takeable": r.get("runners_not_takeable")}
        if isinstance(m, dict):
            for mk in P.MARKS:
                x = m.get(mk) or {}
                v = x.get("variable") or {}
                line[mk] = {"bets": x.get("bets"), "mean_clv": x.get("mean_clv"), "level_net": x.get("net"),
                            "level_roi": x.get("roi_on_stake"), f"{v.get('staking')}_net": v.get("net"),
                            f"{v.get('staking')}_stake": v.get("stake")}
        out[rid] = line
    return out

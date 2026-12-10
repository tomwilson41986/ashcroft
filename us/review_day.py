"""A US racing day read back from the Exchange Stream: when our bets went on, how the prices moved to the off, and
what a back-to-lay would have done (the owner, 4 Dec 2026: "did we place bets at the correct time? How did prices
evolve? Any back to lay strategy?").

Read-only: S3 in (the stream parts and catalogue of s3://$CAPTURE_BUCKET/betfair_stream/us/<day>/, recorded by
us/stream_record.py), a runner table and a JSON report out (sources/us/review/<day>_runners.parquet and .json). No
Betfair login, no order.

Each WIN market's book is rebuilt message by message (research/greyhound/stream_replay.apply, unchanged). For every
runner:
  - the best back, best lay and last traded price at 60, 30, 15, 10, 5 and 2 minutes before the scheduled off, and
    at the turn in play (the book just before the market went in play: US races often go late);
  - the BSP and the result from the settled market definition;
  - in running: the lowest and highest price traded (a price whose traded volume rose after the turn).

The review of 4 Dec 2026, items 11 and 12:
  - a checkpoint is read at the first line of any kind at or after its time (the stream sends a heartbeat every 5
    seconds), and the time of that line is kept (``seen_t30`` and so on). A checkpoint first seen more than 60 seconds
    late, or after a silence that long, is left empty and marked ``late_t30``: before, a market that reached the tape
    12 minutes out had its 60, 30 and 15 minute prices all filled from that one late book;
  - the in-running window starts one message after the turn, so whatever traded volume the turn message itself
    carries (matched before the off, or at the BSP reconciliation) is not read as in-running. ``ip_min_incl_turn``
    and ``ip_max_incl_turn`` keep the old window beside it, and ``turn_msg_vol`` is the volume that message added.
A turn is clean only when the book held just before it is whole: not on an image, not after a silence of 60 seconds,
and not in the first market message after a new connection or a quiet of more than 20 seconds (the recorder remakes
a connection after 20 seconds, and a resumed connection answers with a delta, not an image, so the image test alone
misses it). A turn that is not clean has no turn book and no ``ip_min`` or ``ip_max``: what traded in running during
the gap cannot be told from what traded before the off. ``ip_min_incl_turn`` is kept as it was, and the back-to-lay
leaves those runners out and counts them (``turn_not_clean_left_out``).
The report gains ``completeness`` (the share of the day's markets, WIN and PLACE, whose last definition is CLOSED with
a BSP and a winner, and the gaps in the tape) and ``tape_quality``; every older key is as it was.

Our bets (a CSV: time_utc, track, race, program, horse, price) are joined to their runner on the venue, race number
and cloth number. Back-to-lay, per GBP1 backed: back at P (the best back 30 minutes out, or the BSP), a lay resting in
running at L = 1 + (P - 1) f for f in 0.3, 0.5, 0.7, matched if the runner traded at L or lower in running; matched, the
lay is sized to green up (P / L - 1 either way); unmatched, the back runs to the result. "Matched" assumes our lay
was first in the queue at L: an upper bound. Commission on each bet's winnings at us.config.COMMISSIONS_SHOWN (the
working 2%, confirmed 10 Dec 2026, and the earlier unconfirmed 5%). Our own bets' P&L (``gbp<stake>_back_at``, at --stake, default us/bettor.py STAKE) is settled as Betfair settles it: commission
at us.config.COMMISSION_US on each market's net winnings (us/settle.py), since two of our picks often share a race.

    python -m us.review_day --date 2026-12-03 --bets us/review/bets_2026-12-03.csv
"""

from __future__ import annotations

import argparse
import gzip
import heapq
import io
import json
import logging
import re
import sys
import zlib
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from us import config, settle
from us.bettor import STAKE as _bettor_stake

log = logging.getLogger(__name__)

PREFIX = "betfair_stream/us"
OUT_PREFIX = "us/review"
CHECKPOINTS = (60, 30, 15, 10, 5, 2)          # minutes before the scheduled off
#: minutes before the REAL off, the turn in play (the owner, 8 Dec 2026: "how about the real off time"; "measure it").
#: US races go off minutes after their scheduled time, so these are read back from the book as it stood at turn - k,
#: kept only for a clean turn and only when no break in the tape fell between that book and turn - k
REAL_OFF = (5, 2, 1)
HIST_MINUTES = max(REAL_OFF) + 1              # how much of each market's book history is held before the turn
FRACTIONS = (0.3, 0.5, 0.7)
COMMISSIONS = config.COMMISSIONS_SHOWN
BAND_COMMISSION = config.COMMISSION_US_EARLIER  # the by-band back-to-lay table's rate (its key says c2; the working rate)
#: GBP a bet: us/bettor.py STAKE, imported (until 7 Dec 2026 a literal 5.0 here while the bettor bet GBP2 from 5 Dec;
#: US review 7 Dec 2026, section 6 row 1). A day bet at another stake (GBP5 on 3-4 Dec) is read with --stake 5
OUR_STAKE = _bettor_stake
MAX_PRICE = 31.0                              # the bettor's ceiling (us/bettor.py MAX_EARLY_PRICE)
SEEN_LATE_SECONDS = 60.0                      # a checkpoint first seen later than this after its time is left empty
GAP_SECONDS = 20.0                            # the recorder remakes a connection silent this long (READ_TIMEOUT)
CATCH_UP = ("SUB_IMAGE", "RESUB_DELTA")       # what the stream answers a subscription with: the book after a gap
SNAP_FIELDS = ("bb", "bl", "ltp", "bbsize", "backd3", "layd3", "rmatched", "mmatched")
LABELS = [f"t{k}" for k in CHECKPOINTS] + [f"r{k}" for k in REAL_OFF] + ["turn"]
NUMERIC = ["bsp", "won", "pre_vol", "ip_min", "ip_max", "ip_min_incl_turn", "ip_max_incl_turn", "turn_msg_vol"]


def salvage(raw: bytes) -> list[str]:
    """What a damaged gzip part holds up to the damage: its complete lines only."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = b""
    for i in range(0, len(raw), 65536):
        try:
            out += d.decompress(raw[i:i + 65536])
        except zlib.error:
            break
    return out.decode("utf-8", "replace").splitlines()[:-1]


def _lines(lines):
    """(time, message) for every recorded line, heartbeats and connection messages included: the stream's publish
    time (``pt``) where the message carries one, else the recorder's receive time."""
    for ln in lines:
        try:
            row = json.loads(ln) if isinstance(ln, str) else ln
            msg = json.loads(row["m"])
            if not isinstance(msg, dict):
                continue
            if msg.get("pt"):
                t = datetime.fromtimestamp(msg["pt"] / 1000.0, tz=timezone.utc)
            else:
                t = datetime.fromisoformat(row["rt"].replace("Z", "+00:00"))
                t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        yield t, msg


def _off(m) -> datetime | None:
    off = m.off
    return off if off is None or off.tzinfo else off.replace(tzinfo=timezone.utc)


def _iso(t) -> str | None:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ") if t is not None else None


def scan(lines_by_part, win_ids: set | None = None, tape: dict | None = None) -> pd.DataFrame:
    """Every WIN market's runners: prices at the checkpoints and the turn, BSP, result, in-running low and high.

    A checkpoint is read at the first line of any kind (a heartbeat counts) at or after its time, and that line's
    time is kept (``seen_<label>``). It is left empty when that line came more than ``SEEN_LATE_SECONDS`` after the
    checkpoint (the market reached the tape late) or after a silence that long (the book held is from before a gap).
    The in-running window starts one message after the turn; ``ip_min_incl_turn`` keeps the window that started with
    the turn message itself. A turn carried by an image, or by the first market message after a new connection or a
    quiet of more than ``GAP_SECONDS``, is not clean: no turn book, no ``ip_min`` or ``ip_max``. ``tape``, if given, is filled with every market's last definition and the gaps."""
    from research.greyhound.stream_replay import apply
    from us.stream_record import HOLD_MINUTES, market_state
    markets: dict = {}
    st: dict = {}                                     # market id -> state
    due: list = []                                    # heap of (checkpoint time, market id, minutes before the off)
    gaps: list = []
    prev = first = None
    n_lines = connections = 0
    catch_up = False                                  # a break in the tape whose first market message is still to come

    breaks: list = []                                 # (from, to) of every break in the tape: no book is known inside

    def book(m) -> dict:
        mkt = round(sum(sum(r.trd.values()) for r in m.runners.values()), 2)
        out = {}
        for sid, r in m.runners.items():
            (bb, bbs), (bl, bls) = r.best_back(), r.best_lay()
            b3 = round(sum(v for _, v in sorted(r.atb.items(), reverse=True)[:3]), 2)
            l3 = round(sum(v for _, v in sorted(r.atl.items())[:3]), 2)
            out[sid] = (bb, bl, r.ltp, bbs, b3, l3, round(sum(r.trd.values()), 2), mkt)
        return out

    def snap(m, label):
        st[m.id]["snaps"].setdefault(label, {}).update(book(m))

    def real_off(s, turn):
        """The book at turn - k for each k in REAL_OFF: the last book held at or before it, if no break came between."""
        hist = s["hist"]
        for k in REAL_OFF:
            target = turn - timedelta(minutes=k)
            held = [h for h in hist if h[0] <= target]
            if not held:
                continue
            at, bk = held[-1]
            if any(b0 < target and b1 > at for b0, b1 in breaks):
                continue
            s["snaps"][f"r{k}"] = bk
            s["seen"][f"r{k}"] = at

    def widen(span: dict, sid, p):
        lo, hi = span.get(sid, (None, None))
        span[sid] = (p if lo is None else min(lo, p), p if hi is None else max(hi, p))

    for lines in lines_by_part:
        for t, msg in _lines(lines):
            n_lines += 1
            first = first or t
            quiet = (t - prev).total_seconds() if prev is not None else 0.0
            silent = quiet > SEEN_LATE_SECONDS
            new_conn = msg.get("op") == "connection"
            connections += int(new_conn)
            if new_conn or quiet > GAP_SECONDS:
                catch_up = True
                if prev is not None:
                    breaks.append((prev, t))
            if prev is not None and (new_conn or quiet > GAP_SECONDS):
                lo = prev - timedelta(minutes=HOLD_MINUTES)
                gaps.append({"from_utc": prev.strftime("%Y-%m-%dT%H:%M:%SZ"), "to_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "seconds": round(quiet, 1), "reconnect": new_conn,
                             "markets_open": sum(1 for x in markets.values() if x.defn.get("status") != "CLOSED"
                                                 and (_off(x) or prev) >= lo)})
            while due and due[0][0] <= t:             # the checkpoints this line is the first to reach
                c, mid, k = heapq.heappop(due)
                m, s, lab = markets[mid], st[mid], f"t{k}"
                if s["turn"] is not None or lab in s["seen"]:
                    continue
                off = _off(m)
                if off is not None and off - timedelta(minutes=k) != c:      # the scheduled off was moved
                    c = off - timedelta(minutes=k)
                    if c > t:
                        heapq.heappush(due, (c, mid, k))
                        continue
                s["seen"][lab] = t
                if silent or (t - c).total_seconds() > SEEN_LATE_SECONDS:
                    s["late"].add(lab)
                else:
                    snap(m, lab)
            prev = t
            if msg.get("op") != "mcm":
                continue
            # the first market message after a break brings the book up to date: what it carries happened in the gap
            caught = catch_up or msg.get("ct") in CATCH_UP
            if (msg.get("mc") or msg.get("ct") in CATCH_UP) and msg.get("segmentType") in (None, "SEG_END"):
                catch_up = False
            for mc in msg.get("mc") or []:
                mid = str(mc["id"])
                m = markets.get(mid)
                d = mc.get("marketDefinition") or {}
                turning = bool(m is not None and mid in st and st[mid]["turn"] is None and m.off is not None
                               and d.get("inPlay") and not m.inplay)      # this change turns the market in play
                if turning:
                    s = st[mid]
                    s["turn"] = t
                    s["pre_trd"] = {sid: dict(r.trd) for sid, r in m.runners.items()}
                    s["turn_clean"] = not (silent or caught or mc.get("img"))    # else the book held is from before a gap
                    if s["turn_clean"]:
                        snap(m, "turn")
                        real_off(s, t)
                mid, changed = apply(markets, mc)
                m = markets[mid]
                if mid not in st:
                    mt = m.defn.get("marketType")
                    if (win_ids is not None and mid not in win_ids) or (win_ids is None and mt not in (None, "WIN")):
                        continue
                    st[mid] = {"snaps": {}, "turn": None, "pre_trd": {}, "ip": {}, "ip_incl": {}, "seen": {},
                               "late": set(), "first": t, "turn_clean": None, "base_trd": {}, "hist": []}
                    off = _off(m)
                    for k in CHECKPOINTS if off is not None else ():
                        heapq.heappush(due, (off - timedelta(minutes=k), mid, k))
                s = st[mid]
                if s["turn"] is None and not m.inplay:    # the book as it now stands, before the off (after a catch-up too)
                    hist = s["hist"]
                    hist.append((t, book(m)))
                    while len(hist) >= 2 and hist[1][0] <= t - timedelta(minutes=HIST_MINUTES):
                        hist.pop(0)
                if turning:                           # the window opens after this message: what it carries is not in
                    s["base_trd"] = {sid: dict(r.trd) for sid, r in m.runners.items()}
                if s["turn"] is not None and m.inplay:
                    for sid in changed:
                        r = m.runners[sid]
                        pre, base = s["pre_trd"].get(sid, {}), s["base_trd"].get(sid, {})
                        for p, v in r.trd.items():
                            if v > pre.get(p, 0.0) + 1e-9:
                                widen(s["ip_incl"], sid, p)
                            if not turning and s["turn_clean"] and v > base.get(p, 0.0) + 1e-9:
                                widen(s["ip"], sid, p)
    if tape is not None:
        tape.update({"lines": n_lines, "connections": connections, "first_line_utc": _iso(first),
                     "last_line_utc": _iso(prev), "gaps": gaps,
                     "states": {mid: market_state(m.defn) for mid, m in markets.items()}})
    labels = LABELS
    rows = []
    for mid, s in st.items():
        m = markets[mid]
        for rd in m.defn.get("runners", []) or []:
            sid = int(rd.get("id"))
            pre_vol = round(sum((s["pre_trd"].get(sid) or {}).values()), 2)
            row = {"market_id": mid, "selection_id": sid, "off": m.off, "turn": s["turn"],
                   "status": rd.get("status"), "bsp": m.bsp(sid), "won": m.won(sid), "pre_vol": pre_vol,
                   "ip_min": (s["ip"].get(sid) or (None, None))[0], "ip_max": (s["ip"].get(sid) or (None, None))[1],
                   "ip_min_incl_turn": (s["ip_incl"].get(sid) or (None, None))[0],
                   "ip_max_incl_turn": (s["ip_incl"].get(sid) or (None, None))[1],
                   "turn_msg_vol": (round(sum((s["base_trd"].get(sid) or {}).values()) - pre_vol, 2)
                                    if s["turn"] is not None else None),
                   "turn_clean": s["turn_clean"], "first_seen": _iso(s["first"])}
            for lab in labels:
                v = (s["snaps"].get(lab) or {}).get(sid, (None,) * 8)
                for i, name in enumerate(SNAP_FIELDS):
                    row[f"{name}_{lab}"] = v[i]
                row[f"seen_{lab}"] = _iso(s["turn"] if lab == "turn" else s["seen"].get(lab))
                if lab == "turn":
                    row[f"late_{lab}"] = s["turn_clean"] is False
                elif lab.startswith("r"):                 # no book at turn - k: an unclean turn or a break before it
                    row[f"late_{lab}"] = s["turn"] is not None and lab not in s["snaps"]
                else:
                    row[f"late_{lab}"] = lab in s["late"]
            rows.append(row)
    df = pd.DataFrame(rows)
    for c in NUMERIC + [f"{name}_{lab}" for lab in labels for name in SNAP_FIELDS]:
        if c in df:                                   # a column with no figure at all stays numeric
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def tape_quality(run: pd.DataFrame) -> dict:
    """How much of the runner table the tape supports: per checkpoint, the runners with a snapshot, those left
    empty because it was first seen late, and those the tape never reached; and what the turn message carried."""
    if not len(run):
        return {}
    out = {"checkpoints": {}}
    for lab in LABELS:
        late, seen = run[f"late_{lab}"].fillna(False).astype(bool), run[f"seen_{lab}"].notna()
        out["checkpoints"][lab] = {"runners": int(len(run)), "with_snapshot": int((seen & ~late).sum()),
                                   "seen_late": int((seen & late).sum()), "not_reached": int((~seen).sum())}
    t = run[run["turn"].notna()]
    a, b = t["ip_min"], t["ip_min_incl_turn"]
    out["in_running_window"] = {
        "runners_turned": int(len(t)),
        "markets_turn_not_clean": int(t.loc[t["turn_clean"] == False, "market_id"].nunique()),   # noqa: E712
        "runners_with_volume_in_turn_message": int((t["turn_msg_vol"] > 0).sum()),
        "volume_in_turn_message": round(float(t["turn_msg_vol"].clip(lower=0).sum()), 2),
        "volume_before_turn": round(float(t["pre_vol"].sum()), 2),
        "runners_with_ip_min": int(a.notna().sum()), "runners_with_ip_min_incl_turn": int(b.notna().sum()),
        "ip_min_differs": int(((a != b) & ~(a.isna() & b.isna())).sum())}
    return out


def join_bets(bets: pd.DataFrame, cat: list[dict], runners: pd.DataFrame) -> pd.DataFrame:
    from us.bettor import RACE_RE, TRACK_WORD
    out = []
    for b in bets.itertuples(index=False):
        word = TRACK_WORD.get(str(b.track), "^$")
        mk = [m for m in cat if (m.get("type") in (None, "WIN"))
              and word in (str(m.get("venue") or "") + " " + str(m.get("event_name") or "")).lower()
              and (RACE_RE.match(str(m.get("market_name") or "")) or [None, None])[1] == str(int(b.race))]
        hit = [(m["market_id"], r["selection_id"]) for m in mk for r in m.get("runners") or []
               if str(r.get("cloth") or "").lstrip("0") == str(b.program).lstrip("0")]
        mid, sid = hit[0] if len(hit) == 1 else (None, None)
        out.append({**b._asdict(), "market_id": mid, "selection_id": sid})
    j = pd.DataFrame(out)
    return j.merge(runners, on=["market_id", "selection_id"], how="left")


def our_pl(res: pd.DataFrame, price_col: str, stake: float = OUR_STAKE, rate: float | None = None) -> dict:
    """Our settled bets backed for ``stake`` each at ``price_col``: ``pl`` is net of commission on each MARKET's net
    winnings (us/settle.py; the rate is us.config.COMMISSION_US unless given). Until 4 Dec 2026 ``pl`` was 2% taken
    off every winning bet; ``net_if_charged_per_bet`` is that way of charging at the rate used here."""
    x = res[(res[price_col] > 1) & res["won"].isin([0, 1])]
    s = settle.summary(settle.backs(x, price_col, stake), rate)
    return {"n": s["bets"], "pl": s["net"], "markets": s["markets"],
            "markets_with_two_or_more_bets": s["markets_with_two_or_more_bets"], "gross": s["gross"],
            "commission": s["commission"], "commission_rate": s["commission_rate"], "charged_on": s["charged_on"],
            "net_if_charged_per_bet": s["net_if_charged_per_bet"]}


def b2l(df: pd.DataFrame, price_col: str, c: float) -> dict:
    """Back GBP1 at ``price_col``, lay in running at L = 1 + (P - 1) f: per-f bets, matched share, P&L and ROI,
    beside the back alone."""
    d = df[(df[price_col] > 1) & df["won"].notna()].copy()
    dirty = int((d["turn_clean"] == False).sum()) if "turn_clean" in d else 0      # noqa: E712
    if dirty:                                         # no in-running low to score a lay against: left out, counted
        d = d[d["turn_clean"] != False]               # noqa: E712
    if d.empty:
        return {"bets": 0, "turn_not_clean_left_out": dirty}
    P, w = d[price_col], d["won"] == 1
    back = np.where(w, (P - 1) * (1 - c), -1.0)
    out = {"bets": int(len(d)), "turn_not_clean_left_out": dirty, "winners": int(w.sum()),
           "with_inplay_trades": int(d["ip_min"].notna().sum()),
           "back_only": {"pl": round(float(back.sum()), 2), "roi": round(float(back.mean()), 4)}}
    for f in FRACTIONS:
        L = 1 + (P - 1) * f
        hit = d["ip_min"].notna() & (d["ip_min"] <= L)
        g = P / L - 1
        v = np.where(hit, g * (1 - c), back)
        out[f"b2l_{f}"] = {"matched": int(hit.sum()), "matched_share": round(float(hit.mean()), 4),
                           "pl": round(float(v.sum()), 2), "roi": round(float(v.mean()), 4),
                           "losers_saved": int((hit & ~w).sum()), "winners_capped": int((hit & w).sum())}
    return out


STAKES = (5, 20, 50, 100, 250)


def liquidity(df: pd.DataFrame) -> dict:
    """The money on the book at each checkpoint (the owner, 4 Dec 2026: "track liquidity and depth so we can make
    decisions on stake size later"): the median and quartiles of the money on the best back, on the top three back
    and lay levels and matched on the market so far, and the share of runners whose best back (or top three levels)
    would take each stake whole."""
    out = {}
    for lab in LABELS:
        x = df[df.get(f"bb_{lab}", pd.Series(dtype=float)) > 1] if f"bb_{lab}" in df else df.iloc[:0]
        if x.empty:
            continue
        q = lambda c: {k: round(float(v), 2) for k, v in x[c].quantile([.25, .5, .75]).rename({.25: "p25", .5: "median", .75: "p75"}).items()}
        out[lab] = {"n": int(len(x)), "best_back_size": q(f"bbsize_{lab}"), "back_depth3": q(f"backd3_{lab}"),
                    "lay_depth3": q(f"layd3_{lab}"), "market_matched": q(f"mmatched_{lab}"),
                    "takes_whole_at_best_back": {str(k): round(float((x[f"bbsize_{lab}"] >= k).mean()), 3) for k in STAKES},
                    "takes_whole_in_top3": {str(k): round(float((x[f"backd3_{lab}"] >= k).mean()), 3) for k in STAKES}}
    return out


def drift(df: pd.DataFrame) -> dict:
    """How the price moved to the off: the median of each checkpoint's best back over the BSP, the share shorter at
    the BSP than at 30 minutes, and the chance-weighted mean CLV of a back at each checkpoint."""
    d = df[(df["bsp"] > 1)]
    out = {"runners": int(len(d))}
    for lab in LABELS:
        x = d[d[f"bb_{lab}"] > 1]
        if len(x):
            ratio = x[f"bb_{lab}"] / x["bsp"]
            out[lab] = {"n": int(len(x)), "median_price_over_bsp": round(float(ratio.median()), 4),
                        "mean_clv_pct": round(100 * float((ratio - 1).mean()), 2),
                        "share_longer_than_bsp": round(float((ratio > 1).mean()), 4)}
    x = d[d["bb_t30"] > 1]
    if len(x):
        out["shortened_t30_to_bsp"] = round(float((x["bsp"] < x["bb_t30"]).mean()), 4)
    return out


def main(argv=None) -> int:
    from betfair_recorder import bucket, s3_client
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", required=True)
    ap.add_argument("--bets", help="our bets: time_utc, track, race, program, horse, price (BSP or a price)")
    ap.add_argument("--out", help="also write the joined bets here (CSV)")
    ap.add_argument("--stake", type=float, default=OUR_STAKE,
                    help="GBP a bet on the day read (default us/bettor.py STAKE; GBP5 on 3-4 Dec 2026)")
    ap.add_argument("--no-store", action="store_true",
                    help="print the report only: leave the stored report and runner table as they are")
    a = ap.parse_args(argv)
    day = date.fromisoformat(a.date)
    s3, b = s3_client(), bucket()
    pre = f"{PREFIX}/{day:%Y-%m-%d}/"
    keys, tok = [], None
    while True:
        kw = {"Bucket": b, "Prefix": pre, **({"ContinuationToken": tok} if tok else {})}
        r = s3.list_objects_v2(**kw)
        keys += [o["Key"] for o in r.get("Contents", [])]
        if not r.get("IsTruncated"):
            break
        tok = r["NextContinuationToken"]
    parts = sorted(k for k in keys if k.endswith(".jsonl.gz"))
    rep: dict = {"built_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "day": str(day),
                 "stream_parts": len(parts), "part_names": [k.rsplit("/", 1)[-1] for k in parts][:400]}
    if not parts:
        rep["error"] = f"no data found under s3://{b}/{pre}"
        print(json.dumps(rep, indent=1))
        return 0
    cat = json.loads(s3.get_object(Bucket=b, Key=pre + "catalogue.json")["Body"].read()) if pre + "catalogue.json" in keys else []
    win_ids = {m["market_id"] for m in cat if m.get("type") == "WIN"} or None
    rep["catalogue_markets"] = {t: sum(1 for m in cat if m.get("type") == t) for t in {m.get("type") for m in cat}}

    bad: list = []

    def lines():
        for k in parts:
            raw = s3.get_object(Bucket=b, Key=k)["Body"].read()
            try:
                yield gzip.decompress(raw).decode("utf-8", "replace").splitlines()
            except Exception as exc:                  # a part cut short (a run stopped mid-write): its whole lines
                bad.append(f"{k.rsplit('/', 1)[-1]}: {exc}")
                yield salvage(raw)

    from us.stream_record import completeness
    tape: dict = {}
    run = scan(lines(), win_ids, tape)
    rep["parts_damaged"] = bad
    rep["tape"] = {k: tape.get(k) for k in ("lines", "connections", "first_line_utc", "last_line_utc")}
    rep["completeness"] = completeness(tape.get("states") or {}, tape.get("gaps") or [],
                                       catalogue_ids=[m["market_id"] for m in cat] if cat else None)
    rep["tape_quality"] = tape_quality(run)
    rep["runners"] = int(len(run))
    rep["markets"] = int(run["market_id"].nunique()) if len(run) else 0
    rep["markets_turned_in_play"] = int(run.drop_duplicates("market_id")["turn"].notna().sum()) if len(run) else 0
    rep["runners_with_bsp"] = int((run["bsp"] > 1).sum()) if len(run) else 0
    if len(run):
        late = run.drop_duplicates("market_id").dropna(subset=["turn", "off"])
        late = (pd.to_datetime(late["turn"], utc=True) - pd.to_datetime(late["off"], utc=True)).dt.total_seconds() / 60
        rep["turn_minus_scheduled_off_min"] = {"median": round(float(late.median()), 1), "p10": round(float(late.quantile(.1)), 1),
                                               "p90": round(float(late.quantile(.9)), 1)}
    act = run[run["status"].isin(["WINNER", "LOSER"])].copy()
    rep["all_runners"] = {"drift": drift(act), "liquidity": liquidity(act)}
    for c in COMMISSIONS:
        rep["all_runners"][f"b2l_t30_c{int(round(c * 100))}"] = b2l(act[act["bb_t30"] <= MAX_PRICE], "bb_t30", c)
        rep["all_runners"][f"b2l_bsp_c{int(round(c * 100))}"] = b2l(act[act["bsp"] <= MAX_PRICE], "bsp", c)
    act["band"] = pd.cut(act["bsp"], [1, 3, 6, 11, 21, 1001], labels=["<3", "3-6", "6-11", "11-21", "21+"])
    rep["all_runners"][f"b2l_bsp_c{int(round(BAND_COMMISSION * 100))}_by_band"] = {
        str(k): b2l(g, "bsp", BAND_COMMISSION) for k, g in act.groupby("band", observed=True)}
    if a.bets:
        bets = pd.read_csv(a.bets, dtype={"program": str})
        j = join_bets(bets, cat, run)
        rep["our_bets"] = {"rows": int(len(j)), "joined": int(j["market_id"].notna().sum())}
        j["price_num"] = pd.to_numeric(j["price"], errors="coerce")
        j["t"] = pd.to_datetime(j["time_utc"], utc=True)
        j["mins_before_off"] = (pd.to_datetime(j["off"], utc=True) - j["t"]).dt.total_seconds() / 60
        j["mins_before_turn"] = (pd.to_datetime(j["turn"], utc=True) - j["t"]).dt.total_seconds() / 60
        q = lambda s: {k: round(float(v), 1) for k, v in s.describe()[["count", "min", "25%", "50%", "75%", "max"]].items()}
        rep["our_bets"]["timing_by_batch"] = {("before 30 min rule" if x else "30 min rule"): {
            "mins_before_scheduled_off": q(g["mins_before_off"].dropna()), "mins_before_turn": q(g["mins_before_turn"].dropna())}
            for x, g in j.groupby(j["mins_before_off"] > 31)}
        j["clv_taken"] = j["price_num"] / j["bsp"] - 1
        k = j[(j["price_num"] > 1) & (j["bsp"] > 1)]
        rep["our_bets"]["taken_vs_bsp"] = {"n": int(len(k)), "mean_clv_pct": round(100 * float(k["clv_taken"].mean()), 2),
                                           "median_price_over_bsp": round(float((k["price_num"] / k["bsp"]).median()), 4),
                                           "share_beat_bsp": round(float((k["clv_taken"] > 0).mean()), 4)}
        rep["our_bets"]["drift"] = drift(j)
        rep["our_bets"]["liquidity"] = liquidity(j)
        j["taken"] = j["price_num"].where(j["price_num"] > 1, j["bsp"])
        for c in COMMISSIONS:
            rep["our_bets"][f"b2l_taken_c{int(round(c * 100))}"] = b2l(j, "taken", c)
            rep["our_bets"][f"b2l_bsp_c{int(round(c * 100))}"] = b2l(j, "bsp", c)
        res = j[(j["taken"] > 1) & j["won"].notna()]
        # the key names the stake read: gbp5_back_at at GBP5 (the key of the 3 Dec report), gbp2_back_at at GBP2
        rep["our_bets"]["stake_gbp"] = a.stake
        for lab in ["taken", "bsp"] + [f"bb_{x}" for x in LABELS]:
            rep["our_bets"].setdefault(f"gbp{a.stake:g}_back_at", {})[lab] = our_pl(res, lab, stake=a.stake)
        if a.out:
            j.to_csv(a.out, index=False)
    if not a.no_store:
        store = Store()
        store.put_parquet(f"{OUT_PREFIX}/{day:%Y-%m-%d}_runners.parquet", run.astype({"off": str, "turn": str}))
        store.put(f"{OUT_PREFIX}/{day:%Y-%m-%d}.json", json.dumps(rep, indent=1, default=str).encode())
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

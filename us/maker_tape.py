"""A maker test on the recorded US stream tape: a GBP2 back resting at the best lay from 5 minutes before the
scheduled off to the turn in play (US review, 17 Dec 2026, action 8 and section 5 test 1; the owner, 17 Dec 2026:
"work all improvements"). Ledger us-maker-tape-1217.

NOTHING HERE PLACES AN ORDER. It replays the tape us/stream_record.py wrote (s3 betfair_stream/us/<day>/): no Betfair
login, no order route, S3 and files only.

WHAT THE TAPE HOLDS (read from the recorder's code, us/stream_record.py and greyhound/stream_record.py FIELDS): the
whole ladder both sides (EX_ALL_OFFERS: ``atb``/``atl`` as [price, size]), the money traded at each price
(EX_TRADED: ``trd``, cumulative), the last traded price, the market definition and the SP projections
(SP_PROJECTED: ``spn``/``spf``), every change as Betfair sends it (conflateMs 0). So the best lay's SIZE is on the
tape; it is only the review's runner table (us/review_day.py) that leaves it out. What the tape does not hold: our
own position in the queue (no order was placed), other people's cancellations as such (a size that falls is a trade
or a cancellation; ``trd`` tells which only by price), and anything during a break in the connection.

THE RULE, fixed in the ledger before any forward day is read:

  - each US WIN market, once, at the first line of the tape (a heartbeat counts) at or after 5 minutes before its
    scheduled off. No quote if that line comes more than 60 seconds late, after a break in the tape (a new connection
    or a quiet of more than 20 seconds), or with the market in play or not OPEN: counted, never filled in;
  - every ACTIVE runner whose reference price is between 2 and 15: Betfair's near SP projection where the tape
    carries one, else the last traded price;
  - one BACK of GBP2 at the best lay price then on the book, joining behind the money already offered there. No
    quote where there is no lay offer or the book is crossed. The order is never moved;
  - cancelled when the market turns in play or is no longer OPEN. A break in the tape between the quote and the
    turn leaves the whole market out, counted. A market with a runner removed at or after the quote is void.

THE FILL, written so it cannot be kinder than the book (research/horse_maker/fill.RestingBack, by import, and
stricter): only money traded AT our price AFTER we joined counts, at half the printed volume (Betfair prints both
sides; the greyhound calibration's setting, ledger greyhound-queue-calibration-1120). It first clears the queue
shown ahead of us at the join plus 10%; only what is left fills us. Money traded at any other price never fills us
(the horse fill's capped trade-through is switched off: the order is handed the traded ladder at its own price
only). Nobody ahead is ever assumed to cancel. A change stamped at or before the join, and whatever the turn message
itself carries, is not credited. A quote counts as filled only when the whole GBP2 is matched; a part fill is
settled at the stake matched.

THE ARMS: A, the matched back left to run to the result; B, the same back hedged by a lay at the BSP (backer stake
matched x price / BSP: the same gain or loss whoever wins). Commission us.config.COMMISSION_US on each market's net
(us/settle.py). The picks runners (s3 sources/us/picks/<day>.csv) are reported as a named subset, never judged.

    python -m us.maker_tape --day 2026-12-15 --tape s3 --out out/      # a day before the forward window, descriptive
    python -m us.maker_tape --store --from 2026-12-18 --to 2027-01-31  # forward days kept once their tape is
                                                                       # closed, counts only printed
    python -m us.maker_tape --read --ledger ledger_tip.jsonl --out out/ # once, when 30 racing days are held
"""

from __future__ import annotations

import argparse
import heapq
import io
import json
import logging
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from research.horse_maker import stream as hs
from research.horse_maker.fill import EPS, RestingBack
from us import config, settle
from us.gate import DSR_PASS
from us.review_day import GAP_SECONDS, SEEN_LATE_SECONDS, _lines

log = logging.getLogger(__name__)

TAG = "us-maker-tape-1217"
LEDGER = Path(__file__).resolve().parents[1] / "reports" / "research_ledger.jsonl"
PREFIX = "us/maker_tape"                       # under sources/ in the capture bucket
QUOTES_KEY = PREFIX + "/quotes/{day}.parquet"
DAY_KEY = PREFIX + "/quotes/{day}.json"
PICKS_KEY = "us/picks/{day}.csv"               # us/power_picks.py's download, sources/us/picks/<day>.csv
CATALOGUE_KEY = "betfair_stream/us/{day}/catalogue.json"       # bucket root, us/stream_record.py
#: the first US racing day of the forward window: the day after the registration
START_DAY = "2026-12-18"
READ_DAYS = 30
#: a day's tape is kept only once it is closed: 07:00 UTC the morning after. The recorder names the day by the UK
#: date it starts on and writes parts until 06:00 UK the next morning at the latest (us/stream_record.py WINDOW_TO,
#: UNTIL), so a day replayed sooner would be held with its late races missing and never replayed again
TAPE_CLOSED_HOURS = 31.0
LEAD_MIN = 5.0                                 # the quote goes in this long before the scheduled off
STAKE = 2.0
BAND = (2.0, 15.0)                             # the reference price, both ends in
VOL_FACTOR = 0.5                               # printed traded volume counts both sides
QUEUE_HAIRCUT = 0.10                           # the queue ahead is read 10% longer than shown
MIN_FILL_SHARE = 0.30
COMMISSION = config.COMMISSION_US
NONE = "no data found"
FOREVER = datetime.max.replace(tzinfo=timezone.utc)
ARMS = {"A": "the matched back left to run to the result",
        "B": "the matched back hedged by a lay at the BSP (backer stake matched x price / BSP)"}
_Z = "%Y-%m-%dT%H:%M:%S.%fZ"

SPEC = {
    "tape": "s3 betfair_stream/us/<day>/ (us/stream_record.py), US WIN markets",
    "window": {"first_day": START_DAY, "racing_days": READ_DAYS,
               "racing_day": "a day with at least one evaluable quote"},
    "quote": {"at": "the first tape line at or after 5 minutes before the scheduled off", "lead_minutes": LEAD_MIN,
              "late_seconds": SEEN_LATE_SECONDS, "break_seconds": GAP_SECONDS, "side": "back", "stake_gbp": STAKE,
              "price": "the best lay price at the quote, never moved",
              "runners": "ACTIVE, reference price in the band",
              "reference": "Betfair's near SP projection (spn) if the tape carries one, else the last traded price",
              "band": list(BAND), "cancel": "the market in play or not OPEN"},
    "fill": {"model": "research/horse_maker/fill.RestingBack, strict, traded money at our price only",
             "vol_factor": VOL_FACTOR, "queue_haircut": QUEUE_HAIRCUT, "trade_through": "never credited",
             "filled": "the whole stake matched; a part fill is settled at the stake matched"},
    "left_out": ["a market with a break in the tape between the quote and the turn", "a runner removed at or after the quote (void)",
                 "no BSP or no result"],
    "arms": ARMS,
    "commission": COMMISSION,
    "pass": {"each_arm": ["CLV 90% interval above zero", "ROI after commission 90% interval above zero",
                          "deflated Sharpe at or above us.gate.DSR_PASS on the daily net, every US trial counted",
                          "filled quotes at least 30% of evaluable quotes"],
             "min_fill_share": MIN_FILL_SHARE},
    "bootstrap": {"n": 1000, "seed": 7, "unit": "markets", "ci": 0.9},
    "subset_reported_never_judged": "the picks runners (sources/us/picks/<day>.csv)",
}


# ------------------------------------------------------------------------------------------------------- the replay

def _finite(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def reference(r) -> tuple[float | None, str | None]:
    """The runner's reference price: the near SP projection where it is a real price, else the last traded."""
    spn = _finite(getattr(r, "spn", None))
    if spn is not None and spn > 1:
        return spn, "spn"
    ltp = _finite(getattr(r, "ltp", None))
    if ltp is not None and ltp > 1:
        return ltp, "ltp"
    return None, None


def at_price(trd: dict, price: float) -> dict:
    """The traded ladder at one price only: what the order is shown, so money traded elsewhere can never fill it."""
    return {price: sum(float(v) for p, v in trd.items() if abs(p - price) < EPS)}


def _off(m) -> datetime | None:
    off = m.off
    return off if off is None or off.tzinfo else off.replace(tzinfo=timezone.utc)


def _iso(t) -> str | None:
    return t.strftime(_Z) if t is not None else None


def simulate(lines_by_part, day: str | None = None, win_ids: set | None = None) -> tuple[pd.DataFrame, dict]:
    """The tape replayed: one row a quote, and the counts of every market and runner that got none.

    ``lines_by_part``: the day's parts as lists of recorded lines, in order. ``win_ids`` (the catalogue's WIN
    markets) narrows the markets; without it a market is a WIN market by its definition."""
    markets: dict = {}
    st: dict = {}                                  # market id -> done, why, orders, quote_t, end, end_t
    due: list = []
    stats = hs.ParseStats()
    prev = None
    pending_break = False                          # a break whose first market message is still to come
    n_lines = breaks = 0
    skipped = {"no_reference": 0, "out_of_band": 0, "no_lay_offer": 0, "crossed": 0, "not_active": 0}
    missed = {"late": 0, "tape_break_at_mark": 0, "not_open": 0, "no_scheduled_off": 0}

    def stop_all(s, t, why):
        """The market's orders end here (filled ones too: nothing is credited later). A break marks the market."""
        if not s["orders"] or s["end"] is not None:
            return
        s["end"], s["end_t"] = why, t
        for o in s["orders"].values():
            o["order"].done = True

    def quote(mid, t):
        m, s = markets[mid], st[mid]
        s["quote_t"] = t
        for rd in m.defn.get("runners", []) or []:
            sid = int(rd.get("id"))
            r = m.runners.get(sid)
            if str(rd.get("status")) != "ACTIVE" or r is None:
                skipped["not_active"] += 1
                continue
            ref, src = reference(r)
            if ref is None:
                skipped["no_reference"] += 1
                continue
            if not BAND[0] <= ref <= BAND[1]:
                skipped["out_of_band"] += 1
                continue
            (bb, _), (bl, shown) = r.best_back(), r.best_lay()
            if bl is None:
                skipped["no_lay_offer"] += 1
                continue
            if bb is not None and bb >= bl - EPS:
                skipped["crossed"] += 1
                continue
            o = RestingBack(price=bl, size=STAKE, t=t, stop=FOREVER, key=f"{mid}:{sid}", vol_factor=VOL_FACTOR,
                            queue_haircut=QUEUE_HAIRCUT, mode="strict")
            o.place({}, r.atl, at_price(r.trd, bl), t)             # no offer taken at once: the book is not crossed
            s["orders"][sid] = {"order": o, "ref": ref, "ref_source": src, "best_back": bb, "shown": shown}

    for lines in lines_by_part:
        for t, msg in _lines(lines):
            n_lines += 1
            quiet = (t - prev).total_seconds() if prev is not None else 0.0
            broke = msg.get("op") == "connection" or quiet > GAP_SECONDS
            if broke:
                breaks += 1
                pending_break = True
                for s in st.values():              # nothing is known inside the break: every resting order stops
                    stop_all(s, prev or t, "tape_break")
            while due and due[0][0] <= t:
                c, mid = heapq.heappop(due)
                m, s = markets[mid], st[mid]
                if s["done"]:
                    continue
                off = _off(m)
                if off is not None and off - timedelta(minutes=LEAD_MIN) != c:        # the scheduled off was moved
                    c = off - timedelta(minutes=LEAD_MIN)
                    if c > t:
                        heapq.heappush(due, (c, mid))
                        continue
                s["done"] = True
                if pending_break:
                    s["why"] = "tape_break_at_mark"
                elif (t - c).total_seconds() > SEEN_LATE_SECONDS or quiet > SEEN_LATE_SECONDS:
                    s["why"] = "late"
                elif not hs.is_open(m):
                    s["why"] = "not_open"
                else:
                    quote(mid, t)
                if s["why"]:
                    missed[s["why"]] += 1
            prev = t
            if msg.get("op") != "mcm":
                continue
            if msg.get("mc") and msg.get("segmentType") in (None, "SEG_END"):
                pending_break = False              # this message brings the book up to date after the break
            for mc in msg.get("mc") or []:
                if not isinstance(mc, dict) or mc.get("id") is None:
                    continue
                mid, changed = hs.apply(markets, mc, stats)
                if mid is None:
                    continue
                m = markets[mid]
                if mid not in st:
                    mt = m.defn.get("marketType")
                    if (win_ids is not None and mid not in win_ids) or (win_ids is None and mt != "WIN"):
                        continue
                    st[mid] = {"done": False, "why": None, "orders": {}, "quote_t": None, "end": None, "end_t": None}
                    off = _off(m)
                    if off is None:
                        st[mid]["done"], st[mid]["why"] = True, "no_scheduled_off"
                        missed["no_scheduled_off"] += 1
                    else:
                        heapq.heappush(due, (off - timedelta(minutes=LEAD_MIN), mid))
                s = st[mid]
                if not s["orders"] or s["end"] is not None:
                    continue
                if not hs.is_open(m):              # the turn, or a suspension: cancelled, this message not credited
                    stop_all(s, t, "turn" if m.inplay else "not_open")
                    continue
                for sid in changed:
                    o = s["orders"].get(sid)
                    if o is None:
                        continue
                    r = m.runners[sid]
                    o["order"].update(r.atl, at_price(r.trd, o["order"].price), t, open_=True)

    rows = []
    for mid, s in st.items():
        m = markets[mid]
        rem = hs.removals(m.defn)
        qt = s["quote_t"]
        late_removed = bool(len(rem)) and qt is not None and bool(
            (rem["removed_at"].isna() | (rem["removed_at"] >= pd.Timestamp(qt))).any())
        for sid, o in s["orders"].items():
            od = o["order"]
            bsp, won = m.bsp(sid), m.won(sid)
            if s["end"] == "tape_break":
                status = "tape_break"
            elif late_removed:
                status = "void_removal"
            elif s["end"] is None:
                status = "never_turned"
            elif bsp is None or bsp <= 1 or won not in (0, 1):
                status = "unsettled"
            else:
                status = "ok"
            rows.append({"day": day, "market_id": mid, "selection_id": sid, "off": _iso(_off(m)), "quote_t": _iso(qt),
                         "ref": o["ref"], "ref_source": o["ref_source"], "best_back": o["best_back"],
                         "price": od.price, "queue_shown": float(o["shown"] or 0.0),
                         "queue_ahead": round(od.queue_at_place * (1.0 + QUEUE_HAIRCUT), 4),
                         "matched": round(od.matched, 4), "filled": bool(od.matched >= STAKE - EPS),
                         "first_fill": _iso(od.first_fill), "last_fill": _iso(od.last_fill),
                         "end": s["end"] or "tape_end", "end_t": _iso(s["end_t"]),
                         "bsp": bsp, "won": won, "status": status})
    cols = ["day", "market_id", "selection_id", "off", "quote_t", "ref", "ref_source", "best_back", "price",
            "queue_shown", "queue_ahead", "matched", "filled", "first_fill", "last_fill", "end", "end_t", "bsp", "won",
            "status"]
    q = pd.DataFrame(rows, columns=cols)
    tape = {"lines": n_lines, "breaks": breaks, "win_markets": len(st),
            "markets_quoted": sum(1 for s in st.values() if s["orders"]),
            "markets_at_mark_no_runner_in_band": sum(1 for s in st.values() if s["quote_t"] is not None
                                                     and not s["orders"]),
            "markets_mark_not_reached": sum(1 for s in st.values() if not s["done"]),
            "markets_missed": missed, "runners_not_quoted": skipped, "quotes": int(len(q)),
            "quote_status": {k: int(v) for k, v in q["status"].value_counts().items()} if len(q) else {},
            "changes": stats.changes, "bad_changes": stats.bad_changes, "lines_not_json": stats.not_json}
    return q, tape


# ---------------------------------------------------------------------------------------------------------- scoring

def bets(q: pd.DataFrame, arm: str) -> pd.DataFrame:
    """The settled bets of an arm, in us/settle.py's shape: the evaluable quotes with any stake matched. Arm B adds
    the lay at the BSP that levels the back."""
    f = q[(q["status"] == "ok") & (q["matched"] > EPS)]
    back = pd.DataFrame({"day": f["day"].to_numpy(), "market_id": f["market_id"].to_numpy(), "side": "back",
                         "price": f["price"].to_numpy(float), "stake": f["matched"].to_numpy(float),
                         "won": f["won"].to_numpy(int) if len(f) else []})
    if arm == "A":
        return back
    if arm != "B":
        raise ValueError(f"arm {arm!r}: A or B")
    lay = back.assign(side="lay", price=f["bsp"].to_numpy(float),
                      stake=(f["matched"] * f["price"] / f["bsp"]).to_numpy(float))
    return pd.concat([back, lay], ignore_index=True)


def _per_market(q: pd.DataFrame, arm: str) -> pd.DataFrame:
    """One row a market with a fill: the arm's net after commission on the market's net, the stake backed, and the
    stake-weighted CLV sum (matched x (price / BSP - 1))."""
    f = q[(q["status"] == "ok") & (q["matched"] > EPS)]
    net = settle.by_market(bets(q, arm), COMMISSION).set_index("market_id")[["gross", "commission", "net"]]
    g = f.assign(clv_sum=f["matched"] * (f["price"] / f["bsp"] - 1)).groupby("market_id").agg(
        backed=("matched", "sum"), clv_sum=("clv_sum", "sum"), fills=("matched", "size"))
    return g.join(net, how="left").reset_index()


def daily_net(q: pd.DataFrame, arm: str) -> pd.Series:
    """The arm's net a racing day, every racing day in (a day with evaluable quotes and no fill is a zero)."""
    ok = q[q["status"] == "ok"]
    days = sorted(ok["day"].dropna().unique())
    b = bets(q, arm)
    by = settle.by_day(b, COMMISSION).set_index("day")["net"] if len(b) else pd.Series(dtype=float)
    return pd.Series([float(by.get(d, 0.0)) for d in days], index=days, dtype=float)


def measure(q: pd.DataFrame, intervals: bool = False) -> dict:
    """Quotes, fills and both arms: fill share, CLV, ROI after commission; with ``intervals`` the 90% whole-market
    bootstrap (us/tom_early._draws: 1,000 draws, seed 7)."""
    ok = q[q["status"] == "ok"]
    out: dict = {"quotes": int(len(q)), "evaluable_quotes": int(len(ok)),
                 "left_out": {k: int(v) for k, v in q.loc[q["status"] != "ok", "status"].value_counts().items()},
                 "racing_days": int(ok["day"].nunique()), "markets": int(ok["market_id"].nunique())}
    if not len(ok):
        return {**out, "note": NONE}
    f = ok[ok["matched"] > EPS]
    out["fill"] = {"filled_in_full": int(ok["filled"].sum()), "part_filled": int((~f["filled"]).sum()),
                   "share_filled_in_full": round(float(ok["filled"].mean()), 4), "needed": MIN_FILL_SHARE,
                   "stake_quoted": round(STAKE * len(ok), 2), "stake_matched": round(float(f["matched"].sum()), 2)}
    out["at_quote"] = {"median_spread": _r((ok["price"] / ok["best_back"] - 1).median()),
                       "median_queue_shown": _r(ok["queue_shown"].median(), 2),
                       "reference_source": {k: int(v) for k, v in ok["ref_source"].value_counts().items()}}
    if not len(f):
        out["arms"] = {a: {"bets": 0, "note": NONE} for a in ARMS}
        return out
    out["arms"] = {}
    for arm in ARMS:
        per = _per_market(q, arm)
        backed, net = float(per["backed"].sum()), float(per["net"].sum())
        o = {"definition": ARMS[arm], "bets": int(len(f)), "markets": int(len(per)), "backed": round(backed, 2),
             "net": round(net, 2), "commission": round(float(per["commission"].sum()), 2),
             "roi_on_backed": _r(net / backed), "clv": _r(float(per["clv_sum"].sum()) / backed)}
        if intervals:
            from us import tom_early as E
            o["roi_ci90"] = E._ci(E._draws(per, "net", "backed"))
            o["clv_ci90"] = E._ci(E._draws(per, "clv_sum", "backed"))
        out["arms"][arm] = o
    return out


def _r(x, n: int = 5):
    v = _finite(x)
    return None if v is None else round(v, n)


def verdict(m: dict, gates: dict) -> dict:
    """The pass rule, arm by arm: both intervals above zero, the gate passed, and fills on at least 30% of quotes."""
    fill_ok = bool((m.get("fill") or {}).get("share_filled_in_full") is not None
                   and m["fill"]["share_filled_in_full"] >= MIN_FILL_SHARE)
    out = {}
    for arm in ARMS:
        a = (m.get("arms") or {}).get(arm) or {}
        c = {"clv_ci90_above_zero": bool((a.get("clv_ci90") or [None])[0] is not None and a["clv_ci90"][0] > 0),
             "roi_ci90_above_zero": bool((a.get("roi_ci90") or [None])[0] is not None and a["roi_ci90"][0] > 0),
             "deflated_sharpe_passed": bool((gates.get(arm) or {}).get("passed")),
             "fill_share_at_least_0_3": fill_ok}
        c["verdict"] = "pass" if all(c.values()) else "fail"
        out[arm] = c
    return out


# ------------------------------------------------------------------------------------------------- picks and storage

def picks_keys(picks: pd.DataFrame | None, cat: list[dict] | None) -> set | None:
    """The (market, selection) of each pick, joined as us/review_day.join_bets joins our bets. None with no picks
    file or no catalogue."""
    if picks is None or not cat or not len(picks):
        return None
    from us.review_day import join_bets
    j = join_bets(picks, cat, pd.DataFrame(columns=["market_id", "selection_id"]))
    j = j[j["market_id"].notna()]
    return {(str(a), int(b)) for a, b in zip(j["market_id"], j["selection_id"])}


def mark_picks(q: pd.DataFrame, keys: set | None) -> pd.DataFrame:
    q = q.copy()
    q["pick"] = None if keys is None else [(str(a), int(b)) in keys for a, b in zip(q["market_id"], q["selection_id"])]
    return q


def _bucket_json(key: str):
    from betfair_recorder import bucket, s3_client
    try:
        return json.loads(s3_client().get_object(Bucket=bucket(), Key=key)["Body"].read())
    except Exception as exc:
        log.warning("%s not read (%s)", key, exc)
        return None


def run_day(day: str, tape: str, store=None, catalogue=None) -> tuple[pd.DataFrame, dict]:
    """A day's tape simulated, the picks marked. ``tape``: 's3' or a folder of parts."""
    from us.tom_paper_replay import tape_parts
    parts = tape_parts(day, tape)
    if parts is None:
        raise SystemExit(f"{NONE}: no tape parts for {day} ({tape})")
    cat = catalogue if catalogue is not None else (_bucket_json(CATALOGUE_KEY.format(day=day)) if tape == "s3" else None)
    win_ids = {str(m["market_id"]) for m in cat if m.get("type") in (None, "WIN")} if cat else None
    q, rep = simulate(parts(), day=day, win_ids=win_ids)
    picks = None
    if store is not None and (raw := store.get(PICKS_KEY.format(day=day))):
        picks = pd.read_csv(io.BytesIO(raw), dtype={"program": str})
    keys = picks_keys(picks, cat)
    rep.update({"day": day, "tape_parts": parts.parts, "catalogue": bool(cat),
                "picks": NONE if keys is None else {"rows": int(len(picks)), "joined": len(keys)}})
    return mark_picks(q, keys), rep


def forward(day: str) -> bool:
    return str(day) >= START_DAY


def _now() -> datetime:
    return datetime.now(timezone.utc)


def tape_closed(day: str, now: datetime | None = None) -> bool:
    """True once the recorder can no longer be writing the day's tape (TAPE_CLOSED_HOURS after its 00:00 UTC)."""
    start = datetime.combine(date.fromisoformat(day), datetime.min.time(), timezone.utc)
    return (now or _now()) >= start + timedelta(hours=TAPE_CLOSED_HOURS)


def _day(s: str | None, what: str) -> str | None:
    """A day as YYYY-MM-DD exactly, or SystemExit: the window is compared as text, so no other spelling is taken."""
    if s is None:
        return None
    try:
        ok = len(s) == 10 and str(date.fromisoformat(s)) == s
    except ValueError:
        ok = False
    if not ok:
        raise SystemExit(f"{what}: {s!r} is not a day written YYYY-MM-DD")
    return s


def has_result(ledger) -> bool:
    from us import benter
    return bool(benter.registration(TAG, ledger)[1])


def guard(ledger) -> dict:
    """Before anything is loaded: a first manual dispatch on Actions, the tag registered with this module's spec,
    no result line yet."""
    from us import benter
    benter.read_guard()
    reg, results = benter.registration(TAG, ledger)
    if reg is None:
        raise SystemExit(f"{TAG}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{TAG}: the ledger already holds its result: a registered read is read once")
    if reg.get("spec") != json.loads(json.dumps(SPEC)):
        raise SystemExit(f"{TAG}: the registered spec is not the code's")
    return reg


def held_days(store) -> list[str]:
    days = []
    for k in store.listing(f"{PREFIX}/quotes/"):
        name = Path(k).name
        if name.endswith(".parquet") and forward(name[:10]):
            days.append(name[:10])
    return sorted(days)


def read(store, ledger) -> dict:
    """The registered read: the first READ_DAYS racing days from START_DAY, both arms, the picks subset beside."""
    from us import gate
    frames = [f for d in held_days(store) if (f := store.get_parquet(QUOTES_KEY.format(day=d))) is not None and len(f)]
    q = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["day", "status"])
    racing = sorted(q.loc[q["status"] == "ok", "day"].unique())
    if len(racing) < READ_DAYS:
        raise SystemExit(f"{TAG}: {len(racing)} racing days held from {START_DAY}, {READ_DAYS} needed: not read")
    window = racing[:READ_DAYS]
    q = q[(q["day"] >= window[0]) & (q["day"] <= window[-1])]
    m = measure(q, intervals=True)
    gates = {arm: gate.gate(daily_net(q, arm).to_numpy(), ledger=ledger) for arm in ARMS}
    out = {"tag": TAG, "read_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
           "days": [window[0], window[-1]], "racing_days": len(window), "spec": SPEC, "all_runners": m,
           "gate": {a: {k: v for k, v in g.items() if k != "trials"} | {"n_trials": g["n_trials"]}
                    for a, g in gates.items()},
           "dsr_pass": DSR_PASS, "verdict": verdict(m, gates)}
    if "pick" in q and q["pick"].notna().any():
        out["picks_runners_reported_never_judged"] = measure(q[q["pick"] == True], intervals=True)   # noqa: E712
    else:
        out["picks_runners_reported_never_judged"] = NONE
    return out


# -------------------------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--day", help="simulate one day and print it (descriptive): a day before the forward window")
    g.add_argument("--store", action="store_true", help="simulate forward days and keep their quotes; prints counts only")
    g.add_argument("--read", action="store_true", help="the registered read, once")
    ap.add_argument("--from", dest="start", default=START_DAY)
    ap.add_argument("--to", dest="end", default=None, help="--store: the last day (default yesterday, UTC)")
    ap.add_argument("--tape", default="s3", help="'s3' or a folder of .jsonl.gz parts")
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--store-root", default=None, help="a local folder in place of the S3 store (tests)")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    a.day, a.start, a.end = _day(a.day, "--day"), _day(a.start, "--from"), _day(a.end, "--to")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.read:
        guard(a.ledger)                                    # before anything is loaded
    from sources.common import Store
    store = Store(a.store_root) if a.store_root else Store()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.read:
        rep = read(store, a.ledger)
        (out / "us_maker_tape_read.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 0

    if a.day:
        if forward(a.day) and not has_result(a.ledger):
            raise SystemExit(f"{a.day} is inside the forward window of {TAG} (from {START_DAY}): its fills are not "
                             "printed before the registered read. Use --store to keep the day unseen.")
        q, rep = run_day(a.day, a.tape, store)
        rep["descriptive"] = ("a replay of one recorded day: no ledger line, no trial, not part of the registered "
                              "sample")
        rep["all_runners"] = measure(q)
        rep["picks_runners"] = measure(q[q["pick"] == True]) if q["pick"].notna().any() else NONE   # noqa: E712
        q.to_csv(out / f"us_maker_tape_{a.day}.csv", index=False)
        (out / f"us_maker_tape_{a.day}.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 0

    end = a.end or str((_now() - timedelta(days=1)).date())
    start = max(a.start, START_DAY)
    held = set(held_days(store))
    d, done = date.fromisoformat(start), []
    while str(d) <= end:
        day = str(d)
        d += timedelta(days=1)
        if day in held:
            done.append({"day": day, "kept": "already held"})
            continue
        if not tape_closed(day):                           # a part-written day would be held short for good
            done.append({"day": day, "kept": False, "why": "the tape is still being written: kept from 07:00 UTC "
                                                           "the next morning"})
            continue
        try:
            q, rep = run_day(day, a.tape, store)
        except SystemExit as exc:                          # no tape for the day: no racing, or not recorded
            done.append({"day": day, "kept": False, "why": str(exc)})
            continue
        store.put_parquet(QUOTES_KEY.format(day=day), q)
        # the counts kept and printed say nothing of fills or prices: the forward days stay unseen until the read
        blind = {k: rep[k] for k in ("day", "tape_parts", "lines", "breaks", "win_markets", "markets_quoted",
                                     "markets_missed", "runners_not_quoted", "quotes", "catalogue", "picks")}
        store.put(DAY_KEY.format(day=day), json.dumps(blind, indent=1, default=str).encode())
        done.append({"kept": True, **blind})
    held = held_days(store)
    print(json.dumps({"tag": TAG, "days": done, "days_held": len(held), "read_needs_racing_days": READ_DAYS,
                      "note": "fills and prices are not printed before the registered read"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

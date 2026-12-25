"""lays_attack (ledger lays-attack-1225, registered before its run; read-only): an attack on the lay book's pass of plans-recorded-1225 (lay3, a drift of 3% past the best
lay, GBP87.33 a day on GBP3,787 of liability; lay5, 5%, GBP88.07), on the same 54 days, 29 October to 21 December 2026, and the same retrained price.

What could have made it: every horse drifts in the morning, so that any lay does as well; a best lay in the recorded books that was not on offer; a size counted twice; a price
already gone when the order lands; the non-runners' cuts; the evening's rebuild of the price. Every arm goes through the passing test's own session, sizes and limits.

ON THE RECORDED BOOKS, 54 days
    lay3, lay5        the passing arms again: each day within GBP1 of its own earlier self, or nothing is read
    served3           lay3 by the price served that morning (its predictions file: nothing the evening knew)
    key3              lay3 on the trader's own reads alone, the live key; the recorder's, on the delayed key, thrown away
    late3             lay3, each order met by the book ONE MINUTE after its decision, at its limit or not at all; wait3: lay3's lays at the best lay a minute later, whatever it is
    cap1000 to 3000   lay3 with GBP1,000, 2,000, 3,000 of liability a day in place of 4,000
    same0 to same4    NO VIEW: the same minute, the same race, the same liability as each of lay3's lays, on runners to 20 drawn at random (five seeds)
    any0 to any2      NO VIEW, its own minutes: runners to 20 at random at the best lay until the day's GBP4,000 is gone (three seeds)
    turn3, near3      NO VIEW, no luck of the draw: each of lay3's lays spread over every runner of its race to 20, by what each one's best lay holds; or over every runner of the
                      day within a fifth of its price whose lay stands no further over its back than its own does (or 5%): the same minute, price and spread
ON THE LIVE KEY, the days of the Exchange Stream's record (from 10 November; s3 betfair_stream/horse/), the whole ladder, 5 seconds after the minute decided
    best3, best5      lay3's and lay5's own lays, each at the live key's BEST LAY then, whatever it is (at a longer price a smaller stake: never more than the lay's own liability),
                      that one price and no more than stands there, and what stands there taken once: money at a price is ours again only when it has gone from the ladder and
                      come back. bturn3, bturn5: their no-view control, as turn3; bnear3, bnear5: as near3
    sent3, sent5      the same orders as sent: at their limit or better, or not at all
    live3, live5      the lay book deciding on the live key's own ladder each minute and filled 5 seconds on; live1000 to live3000 its caps; liveserved3 the served price;
                      lturn3 live3's no-view control
A lay on the live key is cut only by a horse withdrawn after it by Betfair's own clock; one on the recorded books until those books show the withdrawal, as the passing test had it.
Beside, no rule: was an offer at the price or better standing on the live key at the replay's poll, at its minute, within 5 and within 60 seconds, and how much; where the
money is made; the races whose field and riders stayed as the morning's card had them (the evening's rebuild knew nothing more there); the exposure Betfair holds (one winner a
race, a resting SP order never a credit), alone and with the live trader's own backs and the retrained price's; prices 1% and 3% worse; what the non-runners' cuts are worth;
the close as the order Betfair takes.

READING, once, for lay3 and for lay5, on the stream's days (at least 90% of lay3's liability in races with a live ladder; at least 30 such days), 90% intervals by days, seed 7:
    STANDS   best<bar> makes GBP a day with its interval above zero, AND best<bar> less each of its two no-view controls, bturn<bar> and bnear<bar>, has its interval above zero
    FALLS    any of the three is not above zero: that KILLS it, and nothing else in the run brings it back
A STANDS is marked "NOT TO BE BET YET" when live<bar> (the book deciding on the live key), sent<bar>, or best<bar> at prices 3% worse does not have its interval above zero too, or
when liveserved3, or best<bar> in the races with the morning's own field and riders, or best<bar> closed as the order Betfair takes, loses money on average: then the lays are
real but the money is not yet. No reading at all with a day missing or a passing arm that does not repeat.

Six jobs, every sixth day each. Files hold a row a day an arm, and sums by part for the cuts (none of fewer than five lays): no bet, price, runner or race leaves a job, and no job
prints an arm's money. read() joins them, once, by hand:
    GITHUB_TOKEN=... PYTHONPATH=. python research/lab/done/lays_attack_1225.py <the run's number, or the folder its artifacts were unzipped in>
"""
# needs: books
# parts: a b c d e g
import bisect
import io
import json
import math
import multiprocessing
import os
import re
import sys
import time
import traceback
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk import registry, trials  # noqa: E402
from desk.algos.lay_book import LayBook  # noqa: E402
from desk.risk import Intent  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.horse_maker import stream as hst  # noqa: E402
from research.lab import core, leftover as lo  # noqa: E402
from research.lab.done import plans_recorded as pr  # noqa: E402  the passing test: its session, its settings, its files
from research.strat100 import core as sc, data_b  # noqa: E402
from trading.exchange import Book, Quote  # noqa: E402

mas = pr.mas
TAG, PASS_RUN, FROM_RUN = "lays-attack-1225", 51853186639, pr.FROM_RUN
START, LAST, DAYS, PARTS, DRAWS, STREAM_FROM = pr.START, pr.LAST, pr.DAYS, pr.PARTS, pr.DRAWS, "2026-11-10"
assert LAST < "2026-12-22", "days from 22 Dec 2026 belong to registered forward tests"
LAG, WAIT, FRESH, LOST = timedelta(seconds=5), timedelta(minutes=1), timedelta(seconds=30), timedelta(seconds=30)      # the live fill; the late fill; an older ladder is none; a silence this long is a lost connection
MAX_PRICE, MIN, CAP = 20.0, 2.0, 200.0
DEEP = 8                                                                                   # levels kept of a live ladder, so that what lies under our takes, or under pennies, shows
CAPS, SAME, ANY = (1000, 2000, 3000), 5, 3
ON_BOOKS = ["lay3", "lay5", "served3", "key3", "late3", "wait3", *(f"cap{c}" for c in CAPS), *(f"same{i}" for i in range(SAME)), *(f"any{i}" for i in range(ANY)), "turn3", "near3"]
ON_LIVE = ["best3", "bturn3", "bnear3", "sent3", "best5", "bturn5", "bnear5", "sent5", "live3", "lturn3", "live5", *(f"live{c}" for c in CAPS), "liveserved3"]
NO_RULE = ("lay3", "lay5", "same", "any", "turn", "bturn", "lturn", "near", "bnear", "wait3")                # the passing rules (counted already), the controls, and a yardstick no order could be
N_RULES = sum(not a.startswith(NO_RULE) for a in ON_BOOKS + ON_LIVE)
CUT_ARMS, WINDOWS = ("lay3", "best3", "live3"), ("poll", "minute", "five", "sixty")
BANDS, NAMES = [1, 2, 4, 8, 12, 1e9], ["1-2", "2-4", "4-8", "8-12", "12-20"]
AHEAD, FAR = [-1, 4, 6, 8, 10, 12, 99], ["under 4h", "4-6h", "6-8h", "8-10h", "10-12h", "12h+"]


# ---------------------------------------------------------------------------------------------- who lays, and what
class Desk(pr.Lays):
    """The passing test's session, without the plans of the backs it never places."""

    def plan(self, m, book):
        return []


class Lay(LayBook):
    """The registered lay book. A race where no lay price leaves room for GBP2 inside the day's liability is not forecast: revise() would send nothing there."""

    def candidates(self, view):
        room, p = self.p["day_liability"] - self.day_liability_used, self.p
        if not any(q.lay and 1.01 <= q.lay[0][0] <= p["max_price"] and p["min_stake"] * (q.lay[0][0] - 1) <= room + 1e-6 for q in view.book.runners.values()):
            return []
        return super().candidates(view)


def offers(book) -> list:
    """(runner, best lay, what it holds) of each runner to 20 with GBP2 or more there."""
    if book is None or book.status != "OPEN" or book.inplay:
        return []
    return [(int(s), *q.lay[0]) for s, q in book.runners.items() if q.status == "ACTIVE" and q.lay and 1.01 <= q.lay[0][0] <= MAX_PRICE and q.lay[0][1] >= MIN]


class Any(LayBook):
    """No view, its own minutes: every runner to 20 is as good as another, in an order drawn once for the day; the book's own sizes, top-ups and limits, the best level only."""

    def __init__(self, seed, **p):
        super().__init__(**p)
        self.seed = seed

    def candidates(self, view):
        draw = lambda s: float(np.random.default_rng([self.seed, int(view.market_id.split(".")[-1]), s]).random())  # noqa: E731
        return [{"sid": s, "price": L, "size": z, "ev": draw(s), "exp_bsp": np.inf, "model_price": np.inf, "levels": [(L, z)]} for s, L, z in offers(view.book)]


class Same(LayBook):
    """No view, lay3's minutes: at each of its lays, the same liability in the same race on runners to 20 taken in a random order until it is placed."""

    def __init__(self, seed, due, **p):
        super().__init__(**p)
        self.rng, self.due = np.random.default_rng(seed), due

    def intents(self, view, held):
        out, used = [], defaultdict(float)
        on = offers(view.book)
        for left in self.due.get((stamp(view.now), view.market_id), ()):
            for i in self.rng.permutation(len(on)):
                s, L, z = on[i]
                x = math.floor(min(left / (L - 1), z - used[s], CAP) * 100) / 100
                if x < MIN:
                    continue
                used[s] += x
                left -= x * (L - 1)
                out.append(Intent(strategy_id=self.id, market_id=view.market_id, selection_id=s, side="LAY", price=L, size=x, best_price=L, book_age_s=0.0, decision_price=L,
                                  expected_value=float(self.rng.random())))
        return out

    def revise(self, intent):
        return intent


class SameDesk(Desk):
    def step(self, now=None):
        if any(t == stamp(now) for t, _ in self.algos[0].due):
            super().step(now)


stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731


class Later(mas.LevelExchange):
    """An order meets the book as it stands LAG after its decision, what we have taken out of it: at its limit or better, or not at all."""
    LAG = WAIT

    def later(self, mid):
        now = self.data.now
        self.data.now = now + self.LAG
        try:
            return self.data.books([mid]).get(mid)
        finally:
            self.data.now = now

    def lay(self, market_id, selection_id, price, size, ref, min_fill=2.0):
        keep = self._books.get(market_id)
        self._books[market_id] = self.later(market_id)
        try:
            return super().lay(market_id, selection_id, price, size, ref, min_fill)
        finally:
            self._books[market_id] = keep


class Five(Later):
    LAG = LAG


class Taken(dict):
    def __missing__(self, k):                                                             # a read leaves nothing behind
        return 0.0


def rolled(levels) -> list:
    """Three levels as listMarketBook shows them: money under Betfair's smallest stake is shown with the next price."""
    out, s = [], 0.0
    for p, z in levels:
        s += z
        if s >= MIN:
            out.append((p, round(s, 2)))
            s = 0.0
    return out[:3]


class LiveData(ac.ReplayData):
    """The live key's ladders. What we took at a price is gone while that money stands; it is forgotten only as far as the money itself went (q.low: the least that stood there
    since the snapshot before), so an offer is met once and a fresh one counts."""

    def __init__(self, D, stale=FRESH):
        super().__init__(D, stale=FRESH)
        self.taken_lay, self.seen = Taken(), {}

    def books(self, ids, with_sp=False):
        for mid in ids:
            i = bisect.bisect_right(self.D.poll_times.get(mid) or [], self.now) - 1
            held = [k for k, v in self.taken_lay.items() if k[0] == mid and v > 0]
            for _, b in self.D.polls[mid][self.seen.get(mid, i) + 1:i + 1] if held else ():
                for k in held:
                    q = b.runners.get(k[1])
                    if q is None or not hasattr(q, "low"):
                        continue
                    stood = {round(p, 2): z for p, z in q.lay}
                    if k[2] in q.low or k[2] in stood or not (len(q.lay) == DEEP and k[2] > q.lay[-1][0]):       # past the levels kept: not known to have moved
                        self.taken_lay[k] = min(self.taken_lay[k], q.low.get(k[2], stood.get(k[2], 0.0)))
            self.seen[mid] = max(i, self.seen.get(mid, i))
        out = super().books(ids, with_sp)
        for b in out.values():
            for q in b.runners.values():
                q.back, q.lay = rolled(q.back), rolled(q.lay)
        return out


# ---------------------------------------------------------------------------------------------- the live key's record
HEAD = re.compile(rb"\x1f\x8b\x08[\x00\x08].{4}[\x00\x02\x04][\x03\xff]", re.S)                       # a gzip file's first ten bytes


def pieces(raw) -> list:
    """A part's gzip files. A recorder killed leaves its last part on the disk, and the one started after it counts the files there: it writes over the parts in S3 from that number
    on, and when it comes to the one left behind adds its own hour to it. So a part can hold two times, the first cut off."""
    at = [x.start() for x in HEAD.finditer(raw or b"")]
    return [raw[i:j] for i, j in zip(at, [*at[1:], len(raw)])] if at else []


def text(raw) -> list:
    """The lines of one gzip file, as far as they go."""
    out, z = [], zlib.decompressobj(31)
    for i in range(0, len(raw), 1 << 16):
        try:
            out.append(z.decompress(raw[i:i + (1 << 16)]))
        except zlib.error:
            break
    return b"".join(out).decode("utf-8", "replace").splitlines()


def moments(lines, stats):
    """Every market change in the lines, and (time, None) for each sign of life: Betfair sends one every five seconds when nothing changes."""
    for ln in lines:
        if "HEARTBEAT" not in ln:
            yield from hst.events([ln], stats)
            continue
        try:
            row = json.loads(ln)
            t = hst._time(json.loads(row["m"]), row)
        except (ValueError, KeyError, TypeError):
            t = None
        if t is not None:
            yield t, None


def live_ladders(day, wanted, marks, asks) -> tuple:
    """One pass over the day's stream. ({market: [(mark, Book)]} at each mark, what stood for each ask, a line on the record). asks: (from, to, market, runner, limit): the most
    money on offer to lay at the limit or better at any moment between the two; nan without a ladder. Not a word for LOST is a lost connection: no ladder then."""
    parts, bad, stats = [], 0, hst.ParseStats()
    for key in data_b._ls(f"{hst.PREFIX}/{day}/"):
        if not key.endswith(".jsonl.gz") or ((at := data_b._modified(key)) is not None and at > marks[-1] + timedelta(minutes=30)):
            continue                                                                       # a part holds ten minutes: one written this late begins after the last mark
        got = [(re.match(rb'\{"rt": "([^"]+)"', (text(x[:1 << 16]) or [""])[0].encode()), x) for x in pieces(ac.get(key))]
        bad += not any(first for first, _ in got)
        parts += [(first[1].decode(), x) for first, x in got if first and first[1].decode()[:19] <= stamp(marks[-1])[:19]]
    parts.sort(key=lambda x: x[0])                                                         # by their own clock, not their numbers
    markets, polls, cache, dirty, low, status = {}, defaultdict(list), {}, set(), defaultdict(dict), {}
    order, got, active = sorted(range(len(asks)), key=lambda i: asks[i][0]), np.full(len(asks), np.nan), defaultdict(list)
    i = w = gaps = 0
    last = None

    def snap(at):
        for mid, m in markets.items():
            if not m.defn or not m.runners:
                continue
            for sid, r in m.runners.items():
                k = (mid, sid)
                if k in dirty or k not in cache or cache[k].low:                            # (a quote that carried a low is made again without it)
                    q = cache[k] = Quote(sid, status[mid].get(sid, "ACTIVE"), sorted(((p, z) for p, z in r.atb.items() if z > 0), reverse=True)[:DEEP],
                                         sorted((p, z) for p, z in r.atl.items() if z > 0)[:DEEP], r.ltp)
                    q.low = low.pop(k, {})
                    dirty.discard(k)
            polls[mid].append((at, Book(mid, str(m.defn.get("status") or "OPEN"), m.inplay, None, {s: cache[mid, s] for s in m.runners})))

    def stands(k, limit):
        r = markets[k[0]].runners.get(k[1])
        return sum(z for p, z in r.atl.items() if p <= limit + 1e-9) if r is not None and hst.is_open(markets[k[0]]) else 0.0

    def fell(k, p, was, now):
        low[k][round(float(p), 2)] = min(low[k].get(round(float(p), 2), was), now)

    for t, mc in (e for _, raw in parts for e in moments(text(raw), stats)):
        lost = lambda at: last is None or at - last > LOST  # noqa: E731,B023
        while i < len(marks) and marks[i] <= t:
            if lost(marks[i]):
                gaps += 1
            else:
                snap(marks[i])
            i += 1
        while w < len(order) and asks[order[w]][0] <= t:
            a, b, mid, sid, limit = asks[order[w]]
            if mid in markets and not lost(a):
                got[order[w]] = stands((mid, sid), limit)
                active[mid, sid].append(order[w])
            w += 1
        if i == len(marks):
            break
        last, mid = t, str(mc.get("id")) if mc else None
        if mid not in wanted:
            continue
        m = markets.get(mid)
        full = {s: dict(r.atl) for s, r in m.runners.items()} if m is not None and mc.get("img") else {}
        if m is not None and not mc.get("img"):
            for rc in mc.get("rc") or []:
                r = m.runners.get(int(rc.get("id") or 0))
                for pv in rc.get("atl") or []:
                    if len(pv) >= 2:
                        fell((mid, int(rc.get("id") or 0)), pv[0], r.atl.get(float(pv[0]), 0.0) if r else 0.0, float(pv[1]))
        got_mid, changed = hst.apply(markets, mc, stats)
        if got_mid is None:
            continue
        m = markets[mid]
        if full:                                                                           # a whole image after a lost connection
            for s in set(full) | set(m.runners):
                new = m.runners[s].atl if s in m.runners else {}
                for p in set(full.get(s, {})) | set(new):
                    fell((mid, s), p, full.get(s, {}).get(p, 0.0), new.get(p, 0.0))
        if "marketDefinition" in mc or mid not in status or full:
            status[mid] = {int(r["id"]): str(r.get("status") or "ACTIVE") for r in m.defn.get("runners", []) or [] if r.get("id")}
            changed = set(m.runners)
        for s in changed:
            dirty.add((mid, s))
            for n in active.get((mid, s), ()):
                if t <= asks[n][1]:
                    got[n] = max(got[n], stands((mid, s), asks[n][4]))
    return dict(polls), got, (f"the stream: {len(parts)} parts read, {bad} unreadable, {stats.changes:,} changes, {stats.not_json} lines not read, {len(polls)} of {len(wanted)} markets with a ladder, "
                              f"{gaps} of {len(marks)} moments without a connection")


# ---------------------------------------------------------------------------------------------- the replays
def session(D, preds, algo, t0, t_end, memo, data=ac.ReplayData, exchange=mas.LevelExchange, cls=Desk) -> tuple:
    """plans_recorded.one_arm for the lay book alone: (its matched orders, its account's facts)."""
    X = SimpleNamespace(**vars(D))
    X.preds = preds
    reg = {s.id: s for s in registry.load()[0]}[pr.LAYS]
    policy, old = {"_D": D, "_memo": memo, "backs": False, "algos": [algo], "registry": [reg], "envelope": None}, (ac.ReplayData, ac.ReplayExchange)
    ac.ReplayData, ac.ReplayExchange = data, exchange
    try:
        _, s, x = ac.run_session(X, cls, ac.make_cfg(**{**data_b.RULE, "clv_draws": DRAWS}), policy, t0, t_end=t_end)
    finally:
        ac.ReplayData, ac.ReplayExchange = old
    o = pd.DataFrame(s.desk_rows).reindex(columns=["ts", "event", "market_id", "selection_id", "price", "decision_price", "matched", "avg_price", "reason", "ev"])
    o = o[o["event"].eq("intent")]
    if not isinstance(algo, Lay):                                                           # no view: what it carried was the order it was drawn in
        o["ev"] = np.nan
    return o[pd.to_numeric(o["matched"], errors="coerce") > 0].reset_index(drop=True), {
        "peak": x.peak, "orders": len(o), "missed": int((pd.to_numeric(o["matched"], errors="coerce") == 0).sum()), "collar": int(o["reason"].astype(str).str.contains("collar").sum()),
        "full": int(algo.day_liability_used > algo.p["day_liability"] - 50)}


def resend(rows, X, data, exchange, whatever) -> pd.DataFrame:
    """The replay's own lays met by another book, LAG on: each at the best lay then, whatever it is (no more than stands there; at a longer price a smaller stake, for the same
    liability), or at its limit or better."""
    d = data(X)
    x, out = exchange(d, bank=0.0), []
    for r in rows.sort_values("ts", kind="stable").itertuples():
        d.now, limit, size = pd.Timestamp(r.ts).to_pydatetime(), r.price, r.matched
        if whatever:
            on = {s: L for s, L, _ in offers(x.later(r.market_id))}
            if int(r.selection_id) not in on:
                continue
            limit = on[int(r.selection_id)]
            size = min(size, math.floor(size * (r.avg_price - 1) / (limit - 1) * 100 + 1e-6) / 100)
            if size < MIN:
                continue
        f = x.lay(r.market_id, int(r.selection_id), limit, size, "x")
        if f.matched > 0:
            out.append({"ts": r.ts, "market_id": r.market_id, "selection_id": r.selection_id, "matched": f.matched, "avg_price": f.avg_price,
                        "ev": 1 - f.avg_price * (1 - r.ev) / r.decision_price})
    return pd.DataFrame(out, columns=["ts", "market_id", "selection_id", "matched", "avg_price", "ev"])


def in_turn(rows, X, data, lag, near=False) -> pd.DataFrame:
    """Each lay's liability spread over every runner of its race to 20 at the best lay, by what each one could take of it; near: over every runner of the day within a fifth of its
    price whose lay stands no further over its back than its own does (or 5%): the same minute, price and spread, and no view. Our own takes are left in the book: kind to the control."""
    wide = lambda m, s: q.lay[0][0] / q.back[0][0] if (q := books[m].runners.get(int(s)) if m in books else None) and q.back and q.lay else math.inf  # noqa: E731
    d, out, books, at = data(X), [], {}, None
    for r in rows.sort_values("ts", kind="stable").itertuples():
        if r.ts != at:
            at, d.now = r.ts, pd.Timestamp(r.ts).to_pydatetime() + lag
            books = d.books(list(X.starts) if near else sorted({*rows.loc[rows["ts"].eq(at), "market_id"]}))
        most = max(wide(r.market_id, r.selection_id), 1.05) + 1e-9
        on = [(m, s, L, min(z, CAP) * (L - 1)) for m, b in books.items() if near or m == r.market_id for s, L, z in offers(b) if not near or (abs(math.log(L / r.avg_price)) <= math.log(1.2) and wide(m, s) <= most)]
        risk = r.matched * (r.avg_price - 1)
        w = [min(risk, z) for *_, z in on]
        out += [{"ts": r.ts, "market_id": m, "selection_id": s, "matched": risk * q / sum(w) / (L - 1), "avg_price": L, "ev": np.nan} for (m, s, L, _), q in zip(on, w)]
    return pd.DataFrame(out, columns=["ts", "market_id", "selection_id", "matched", "avg_price", "ev"])


def bets(rows, D, rem, live=False) -> pd.DataFrame:
    """Matched lays as the harness settles them, closed at the SP; clock: the cut by Betfair's own removal time; gone: matched off a book from before a removal already made. live: a lay
    on the live key's ladder is cut by the clock (the harness cuts until the RECORDED books show the removal: kind to a lay that met the market after it)."""
    if not len(rows):
        return pd.DataFrame()
    b = data_b._orders_to_bets(rows.rename(columns={"ev": "edge"}), D, "lay", rem)
    winners = pd.Series([m for (m, _), (_, r) in D.settled.items() if r == "WINNER"], dtype=object).value_counts()
    b["won"] = b["won"] / b["race_key"].map(winners).fillna(1.0).astype(float)
    b["clock"] = data_b.cut_factor(rem, b["race_key"], b["selection"], b["ts"], data_b.min_af_for("lay"), book_time=False)
    b["gone"] = (data_b.cut_factor(rem, b["race_key"], b["selection"], b["ts"], 0.0) < data_b.cut_factor(rem, b["race_key"], b["selection"], b["ts"], 0.0, book_time=False) - 1e-12)
    if live:
        b["cut_factor"], b["gone"] = b["clock"], False
    b["clean"] = b["race_key"].isin(D.clean)
    for c in ("price", "decision_price", "key", "age", "moved", "there"):
        if c in rows.columns:
            b[c + "_"] = rows[c].to_numpy()
    return b


FIELDS = ["fills", "horses", "stake", "risk", "expected", "got", "pnl", "pnl_1", "pnl_3", "pnl_order", "pnl_nocut", "pnl_clock", "pnl_first", "pnl_clean", "pnl_top10", "risk_top10", "best", "worst_horse", "void"]


def money(b, day) -> dict:
    """One day's money of an arm's lays (GBP after 2% of each market's net win, but got, top10, best and worst_horse: before it). void: lays of horses withdrawn, money back."""
    if not len(b) or b["void"].astype(bool).all():
        return {**dict.fromkeys(FIELDS, 0.0), "void": float(len(b))}
    net = lambda x, **k: float(sc.daily_series(sc.check_bets(x), days=[day], **k)["pnl"].sum()) if len(x) else 0.0  # noqa: E731
    v = sc.settle(sc.check_bets(b))
    v = v[~v["void"]]
    h = v.groupby(["race_key", "selection"])[["risk", "pnl"]].sum().sort_values("risk", ascending=False, kind="stable")
    return dict(zip(FIELDS, (len(v), len(h), v["stake"].sum(), v["risk"].sum(), (v["edge"].astype(float) * v["stake"]).sum(), v["pnl"].sum(), net(b), net(b, haircut=.01), net(b, haircut=.03),
                             net(b, sp_hedge="liability"), net(b.assign(cut_factor=1.0)), net(b[~b["gone"]].assign(cut_factor=lambda x: x["clock"])),
                             net(b[~b.duplicated(["race_key", "selection"])]), net(b[b["clean"]]), h["pnl"].head(10).sum(), h["risk"].head(10).sum(), h["pnl"].max(), h["pnl"].min(), len(b) - len(v))))


def cuts(b, arm, D, code) -> list:
    """(arm, cut, value, lays, stake, liability, expected, got) of a day, before commission."""
    if not len(b):
        return []
    v = sc.settle(sc.check_bets(b))
    v = v[~v["void"]].copy()
    ts, place = pd.to_datetime(v["ts"], utc=True), {m.market_id: m.venue for m in D.markets}
    uk = ts.dt.tz_convert("Europe/London")
    q = {"hour, UK": np.where(uk.dt.strftime("%H:%M") < "05:20", "05:15-05:19", np.where(uk.dt.hour < 6, "05:20-05:59", uk.dt.strftime("%H:00"))),
         "price": pd.cut(v["entry_price"], BANDS, labels=NAMES, right=False).astype(str),
         "to the off": pd.cut((v["race_key"].map(D.starts) - ts).dt.total_seconds() / 3600, AHEAD, labels=FAR, right=False).astype(str),
         "code": v["race_key"].map(code).astype(object).fillna("not known").astype(str), "course": v["race_key"].map(place).astype(object).fillna("not known").astype(str),
         "field and riders": np.where(v["clean"], "as the morning's card had them", "a horse or a rider since changed"),
         "lay of the horse": np.where(v.duplicated(["race_key", "selection"]), "later", "first"),
         "withdrawals after it": np.where(v["gone"], "one already made", np.where(v["cut_factor"] < 1, "cut", "no cut")),
         "expected": pd.cut(v["edge"].astype(float), [-np.inf, .03, .05, .08, .12, .2, np.inf], labels=["under 3%", "3-5%", "5-8%", "8-12%", "12-20%", "20%+"], right=False).astype(str)}
    q |= {n: v[c].astype(str) for n, c in (("the poll's key", "key_"), ("the poll's age", "age_"), ("live best lay 5s on against ours", "moved_"), ("live offer at our limit 5s on", "there_")) if c in v.columns}
    out, v = [], v.assign(e=v["edge"].astype(float) * v["stake"])
    for cut, by in q.items():
        g = v.groupby(np.asarray(by, dtype=object))[["stake", "risk", "e", "pnl"]].agg("sum").assign(n=v.groupby(np.asarray(by, dtype=object)).size())
        out += [(arm, cut, k, int(x.n), x.stake, x.risk, x.e, x.pnl) for k, x in g.iterrows()]
    return out


def worst(p, resting) -> float:
    """The most a race can lose by Betfair's reckoning: one runner wins, or one we do not hold. p: {runner: [lays' stake, lays' liability, backs' stake, backs' winnings]}. resting: with
    each bet's closing SP order beside it, which can cost and never credits: a lay then gives nothing if the horse loses, a back nothing if it wins."""
    lose = {s: (0.0 if resting else a) - c for s, (a, _, c, _) in p.items()}
    total = sum(lose.values())
    return -min(0.0, total, *(total - lose[s] - b + (0.0 if resting else e) for s, (_, b, _, e) in p.items()))


def held_at_once(lays, backs, starts, resting=True) -> float:
    """The largest sum over the races of worst(), each held until ten minutes after its off, as the replay's account."""
    f = pd.concat([x.assign(k=k)[["ts", "market_id", "selection_id", "matched", "avg_price", "k"]] for x, k in ((lays, 0), (backs, 2)) if len(x)] or [pd.DataFrame(columns=["ts", "market_id"])])
    steps, by, was = [], defaultdict(lambda: defaultdict(lambda: [0.0] * 4)), defaultdict(float)
    for r in f.assign(ts=pd.to_datetime(f["ts"], utc=True)).sort_values("ts", kind="stable").itertuples():
        x = by[r.market_id][int(r.selection_id)]
        x[r.k] += r.matched
        x[r.k + 1] += r.matched * (r.avg_price - 1)
        now = worst(by[r.market_id], resting)
        steps.append((r.ts, now - was[r.market_id]))
        was[r.market_id] = now
    steps += [(pd.Timestamp(starts[m]) + pd.Timedelta(minutes=10), -v) for m, v in was.items()]
    return float(max(np.cumsum([v for _, v in sorted(steps, key=lambda x: x[0])]), default=0.0))


def exposure(rows, real, cand, starts) -> dict:
    same = lambda b: len(set(map(tuple, rows[["market_id", "selection_id"]].astype({"selection_id": int}).to_numpy())) & set(map(tuple, b[["market_id", "selection_id"]].to_numpy())))  # noqa: E731
    none = rows.iloc[:0]
    return {"x_lays": held_at_once(rows, none, starts), "x_matched": held_at_once(rows, none, starts, False), "x_real": held_at_once(none, real, starts), "x_with_real": held_at_once(rows, real, starts),
            "x_cand": held_at_once(none, cand, starts), "x_with_cand": held_at_once(rows, cand, starts), "x_with_cand_matched": held_at_once(rows, cand, starts, False), "both_real": same(real), "both_cand": same(cand)}


# ---------------------------------------------------------------------------------------------- a day
def keys_of(day) -> dict:
    """{(market, poll): "live" or "delayed"}: Betfair's own word on each recorded read; where two reads share a second, the one the replay used."""
    want = ["polled_utc", "source", "market_id", "is_delayed"]                             # (a file without the flag is read as delayed)
    x = [ac.csv(f"betfair_live/{day}/{n}.csv.gz", usecols=lambda c: c in want).reindex(columns=want) for n in ("books_trader", "books")]
    x = pd.concat([y for y in x if len(y)]).drop_duplicates(["market_id", "polled_utc"], keep="last")
    t = pd.to_datetime(x["polled_utc"], utc=True)
    print("reads of the books by writer and key: " + ", ".join(f"{s} {'delayed' if k else 'live'} {n:,}" for (s, k), n in x.groupby(["source", pd.to_numeric(x["is_delayed"], errors="coerce").fillna(1).gt(0)]).size().items()))
    return dict(zip(zip(x["market_id"].astype(str), t), np.where(pd.to_numeric(x["is_delayed"], errors="coerce").fillna(1) > 0, "delayed", "live")))


def day_job(job) -> tuple:
    """(day, a row an arm, the cuts, what stood on the live key, what went wrong, what was said)."""
    said = io.StringIO()
    with redirect_stdout(said):
        got = attacked(*job)
    return *got, "; ".join(x.strip() for x in said.getvalue().splitlines() if x.strip())


def attacked(day, price, race, cand) -> tuple:
    import logging
    if not START <= day <= LAST:
        raise ValueError(f"{day} is not one of the test's days")
    logging.disable(logging.WARNING)
    code = {m: c for m, (c, _) in race.items()}                                              # race: {market: (code, every priced runner ran, under the morning's rider)}
    rows, parts, stood, notes, lays, covered = [], [], [], [], {}, 1.0                        # covered: the share of lay3's liability in races with a live ladder

    def arm(name, make):
        """One arm made, settled and written down; one that fails is said and left out, the day's others go on."""
        try:
            o, facts = make()
            b = bets(o, D, rem, name in ON_LIVE)
            rows.append({"day": day, "arm": name, "error": "", **money(b, day), **facts, **(exposure(o, real, cand, D.starts) if name in ("lay3", "live3") or name.startswith(("cap", "live1", "live2", "live3")) else {})})
            lays[name] = o
            if name in CUT_ARMS and (name == "lay3" or covered >= .9):
                parts.extend(cuts(b, name, D, code))
        except Exception as e:  # noqa: BLE001
            rows.append({"day": day, "arm": name, "error": f"{type(e).__name__}: {e}"[:200].replace("\n", " ")})
            notes.append(f"{name} failed\n{traceback.format_exc(limit=6)}")

    try:
        D, rem, written = mas.load(day)
        if D is None:
            return day, rows, parts, stood, "no data found: the books, the price file or a predictions file written in time"
        D.clean, served = {m for m, (_, c) in race.items() if c}, D.preds.drop_duplicates(["market_id", "selection_id"])
        new = [price.get((str(m), int(s))) for m, s in served[["market_id", "selection_id"]].itertuples(index=False)]
        mine, memo = served.assign(predicted_bfsp=[q if x is None else x for x, q in zip(new, served["predicted_bfsp"])]), {}      # as the passing test has it
        t0 = max(ac.session_start(D, "win"), pd.Timestamp(written).to_pydatetime())
        t_end = (data_b.uk_time(day, data_b.RULE["trade_until"]).to_pydatetime() + timedelta(minutes=3)).astimezone(timezone.utc)
        led = D.ledger.reindex(columns=["event", "ts", "market_id", "selection_id", "matched", "avg_price"])
        real = led[led["event"].eq("back") & led["market_id"].astype(str).isin(D.starts)].assign(matched=lambda x: pd.to_numeric(x["matched"], errors="coerce"), avg_price=lambda x: pd.to_numeric(x["avg_price"], errors="coerce"))
        real = real[(real["matched"] > 0) & (real["avg_price"] > 1)].astype({"market_id": str, "selection_id": int})
        cand = pd.DataFrame(cand, columns=["ts", "market_id", "selection_id", "matched", "avg_price"])
        cand = cand[cand["market_id"].isin(D.starts)]
        reg = {s.id: s for s in registry.load()[0]}[pr.LAYS].params
        make = lambda **k: Lay(**{**reg, **k})  # noqa: E731
        run = lambda preds, algo, D=D, **k: session(D, preds, algo, t0, t_end, memo, **k)  # noqa: E731

        # the recorded books
        arm("lay3", lambda: run(mine, make()))
        arm("lay5", lambda: run(mine, make(bar=.05)))
        if "lay3" not in lays:
            return day, rows, parts, stood, "\n".join(notes)
        three, key = lays["lay3"], keys_of(day)
        at = [D.poll_times[r.market_id][bisect.bisect_right(D.poll_times[r.market_id], pd.Timestamp(r.ts).to_pydatetime()) - 1] for r in three.itertuples()]      # the poll each lay was read off
        old = [(pd.Timestamp(r.ts) - pd.Timestamp(t)).total_seconds() for r, t in zip(three.itertuples(), at)]
        three["key"] = [key.get((r.market_id, pd.Timestamp(t)), "not known") for r, t in zip(three.itertuples(), at)]
        three["age"] = ["to 5s" if x <= 5 else "to 60s" if x <= 60 else "1-6 min" for x in old]
        parts.extend(x for x in cuts(bets(three, D, rem), "lay3", D, code) if x[1].startswith("the poll"))
        arm("served3", lambda: run(served, make()))
        live = SimpleNamespace(**vars(D))
        live.polls = {m: [p for p in v if p[1].status == "CLOSED" or key.get((m, pd.Timestamp(p[0]))) == "live"] for m, v in D.polls.items()}
        live.poll_times = {m: [t for t, _ in v] for m, v in live.polls.items()}
        arm("key3", lambda: run(mine, make(), live))
        arm("late3", lambda: run(mine, make(), exchange=Later))
        arm("wait3", lambda: (resend(three, D, ac.ReplayData, Later, True), {}))
        for c in CAPS:
            arm(f"cap{c}", lambda c=c: run(mine, make(day_liability=float(c))))
        due = defaultdict(list)
        for r in three.itertuples():
            due[r.ts, r.market_id].append(r.matched * (r.avg_price - 1))
        for i in range(SAME):
            arm(f"same{i}", lambda i=i: run(mine, Same(i, due, **reg), cls=SameDesk))
        for i in range(ANY):
            arm(f"any{i}", lambda i=i: run(mine, Any(i, **reg)))
        arm("turn3", lambda: (in_turn(three, D, ac.ReplayData, timedelta(0)), {}))
        arm("near3", lambda: (in_turn(three, D, ac.ReplayData, timedelta(0), True), {}))

        # the live key
        if day >= STREAM_FROM:
            first = data_b.uk_time(day, "05:14").to_pydatetime()
            minutes = [t for n in range(int((t_end - t0) / WAIT) + 2) if (t := t0 + n * WAIT) >= first]
            sec, asks = timedelta(seconds=1), []
            for r, t in zip(three.itertuples(), at):                                        # at the poll (its reply is stamped on arrival), at the replay's minute, within 5s, within 60s
                now = pd.Timestamp(r.ts).to_pydatetime()
                asks += [(a, z, r.market_id, int(r.selection_id), float(r.price)) for a, z in ((t - 5 * sec, t + sec), (now, now), (now, now + 5 * sec), (now, now + 60 * sec))]
            polls, got, note = live_ladders(day, {m.market_id for m in D.markets}, sorted({*minutes, *(t + LAG for t in minutes)}), asks)
            print(note)
            X = SimpleNamespace(**vars(D))
            X.polls = {m: [*polls.get(m, []), *(p for p in D.polls.get(m, []) if p[1].status == "CLOSED")] for m in D.starts}
            X.poll_times = {m: [t for t, _ in v] for m, v in X.polls.items()}
            d, q = LiveData(X), got.reshape(-1, 4)
            best, seen = [], []
            for r in three.itertuples():
                d.now = pd.Timestamp(r.ts).to_pydatetime() + LAG
                b = d.books([r.market_id]).get(r.market_id)
                seen.append(b is not None and b.status == "OPEN")
                best.append({s: L for s, L, _ in offers(b)}.get(int(r.selection_id), np.nan))
            risk, ratio = three["matched"] * (three["avg_price"] - 1), np.array(best, float) / three["decision_price"].to_numpy(float) - 1
            three["moved"] = np.where(~np.array(seen, bool), "no ladder", np.where(np.isnan(ratio), "no offer to 20", pd.cut(ratio, [-np.inf, -.02, -1e-9, 1e-9, .02, .05, np.inf], labels=[
                "over 2% shorter", "shorter", "the same", "to 2% longer", "2-5% longer", "over 5% longer"], right=False).astype(str)))
            three["there"] = np.where(np.isnan(q[:, 2]), "no ladder", np.where(q[:, 2] >= three["matched"] - .01, "all of it", np.where(q[:, 2] >= MIN, "part of it", "none")))
            for k, g in three.groupby("key"):
                z = {"day": day, "key": k, "lays": len(g), "stake": g["matched"].sum()}
                for n, w in enumerate(WINDOWS):
                    x, had = np.nan_to_num(q[g.index, n]), ~np.isnan(q[g.index, n])
                    z |= {f"had_{w}": int(had.sum()), f"stake_{w}": g["matched"][had].sum(), f"n_{w}": int((x >= MIN).sum()), f"gbp_{w}": np.minimum(x, g["matched"]).sum()}
                stood.append(z)
            covered = float(risk[np.array(seen, bool)].sum() / risk.sum()) if len(three) else 1.0
            if covered >= .9:
                parts.extend(x for x in cuts(bets(three, D, rem), "lay3", D, code) if x[1].startswith("live "))
            for n in (3, 5):
                if f"lay{n}" in lays:
                    o = lays[f"lay{n}"]
                    arm(f"best{n}", lambda: (resend(o, X, LiveData, Five, True), {}))
                    arm(f"bturn{n}", lambda: (in_turn(lays[f"best{n}"], X, LiveData, LAG), {}))
                    arm(f"bnear{n}", lambda: (in_turn(lays[f"best{n}"], X, LiveData, LAG, True), {}))
                    arm(f"sent{n}", lambda: (resend(o, X, LiveData, Five, False), {}))
            k = dict(data=LiveData, exchange=Five)
            arm("live3", lambda: run(mine, make(), X, **k))
            arm("lturn3", lambda: (in_turn(lays["live3"], X, LiveData, LAG), {}))
            arm("live5", lambda: run(mine, make(bar=.05), X, **k))
            for c in CAPS:
                arm(f"live{c}", lambda c=c: run(mine, make(day_liability=float(c)), X, **k))
            arm("liveserved3", lambda: run(served, make(), X, **k))
            for r in rows:
                r["covered"] = covered
        return day, rows, parts, stood, "\n".join(notes)
    except Exception:  # noqa: BLE001
        return day, rows, parts, stood, "\n".join([*notes, traceback.format_exc(limit=8)])
    finally:
        logging.disable(logging.NOTSET)


# ---------------------------------------------------------------------------------------------- the parts
def arms_of(day) -> list:
    return ON_BOOKS + (ON_LIVE if day >= STREAM_FROM else [])


def earlier() -> tuple:
    """(the retrained price and the race's code of every priced runner, that price's backs as replayed, the passing arms' own GBP a day)."""
    d = pr.held_files(FROM_RUN, "lab-candidate_replay", "candidate_replay", "abcd")
    b = pr.held_files(FROM_RUN, "lab-candidate_replay", "candidate_bets", "abcd")
    p = pr.held_files(PASS_RUN, "lab-plans_recorded", "plans_daily", PARTS)
    days = sorted(d["day"].unique())
    if not all(x.between(START, LAST).all() for x in (d["day"], b["race_date"], p["day"])):
        raise SystemExit("a day outside 29 October to 21 December 2026: nothing was read")
    was = p[p["arm"].isin(["lay3", "lay5"])].pivot(index="day", columns="arm", values="pnl").reindex(days)
    twice, thin = int(d.duplicated(["market", "sel"]).sum()), int((~(d["p_cand"] > 1)).sum())
    core.say(f"run {FROM_RUN}: {len(d):,} priced runners in, {len(d) - twice - thin:,} out, {twice} twice, {thin} without the retrained price; {len(days)} days, {days[0]} to {days[-1]}")
    if len(days) != DAYS or twice or thin or was.isna().any().any():
        raise SystemExit("not the 54 days whole: nothing was replayed")
    b = b[b["id"].eq("cand") & b["side"].eq("back")].rename(columns={"race_key": "market_id", "selection": "selection_id", "stake": "matched", "entry_price": "avg_price"})
    d["clean"] = d["has"].astype(bool) & d["rider"].astype(bool)
    return d[["day", "market", "sel", "p_cand", "code", "clean"]], b[["race_date", "ts", "market_id", "selection_id", "matched", "avg_price"]].astype({"selection_id": int}), was


def off(rows, was) -> float:
    """How far the passing arms are from their earlier selves that day, GBP."""
    got = {r["arm"]: r["pnl"] for r in rows if r["arm"] in was.index and not r["error"]}
    return max(abs(got[a] - was[a]) if a in got else np.inf for a in was.index)


def run():
    lo.registered(TAG)                                                                      # refused without its line in the ledger, or once its result is there
    k, tic = os.environ["LAB_FOLD"], time.time()
    d, b, was = earlier()
    mine = [x for i, x in enumerate(sorted(d["day"].unique())) if i % len(PARTS) == PARTS.index(k)]
    jobs = {x: (x, {(m, int(s)): float(p) for m, s, p in g[["market", "sel", "p_cand"]].itertuples(index=False)}, {m: (next(iter(z["code"].dropna()), "not known"), bool(z["clean"].all())) for m, z in g.groupby("market")},
                b.loc[b["race_date"].eq(x)].drop(columns="race_date").to_dict("records")) for x, g in d[d["day"].isin(mine)].groupby("day")}
    core.say(f"part {k}: {len(mine)} days, {sum(len(j[1]) for j in jobs.values()):,} priced runners, {len(ON_BOOKS)} arms on the recorded books and {len(ON_LIVE)} on the live key, {N_RULES} of them rules")
    os.environ["OMP_NUM_THREADS"] = "1"
    done, state, left = {}, {}, list(mine)                                                    # state: 0 whole, 1 an arm failed, 2 the passing arms missing or not as they were
    for go, workers in enumerate((3, 2)):
        if not left or (go and time.time() - tic > 25 * 60):
            break
        if go:
            core.say(f"once more, {len(left)} days: {', '.join(left)}")
        with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1), mp_context=multiprocessing.get_context("spawn")) as ex:
            asked = {ex.submit(day_job, jobs[x]): x for x in left}
            for f in as_completed(asked):
                day = asked[f]
                try:
                    _, rows, parts, stood, note, said = f.result()
                except Exception as e:  # noqa: BLE001  a worker killed takes the pool with it: every day not yet in comes here, and is run again
                    rows, parts, stood, note, said = [], [], [], f"{type(e).__name__}: {e}", "lost with its worker"
                gap, ok = off(rows, was.loc[day]), {r["arm"] for r in rows if not r["error"]}
                now = 2 if gap > 1 else int(ok != set(arms_of(day)))
                if day not in done or now <= state[day]:
                    done[day], state[day] = (rows, parts, stood), now
                    save(k, done, was)
                core.say(f"   {day}: {len(ok)} of {len(arms_of(day))} arms, " + ("the passing arms repeat" if gap <= 1 else f"the passing arms DO NOT REPEAT: GBP{gap:.2f} off") +
                         f" [{(time.time() - tic) / 60:.0f} min]\n      {said}" + (f"\n!! {day}: {note}" if note else ""))
        some = [x for x in mine if state[x] == 1]
        left = [x for x in mine if state[x] == 2 or (x in some and len(some) <= 3)]             # an arm that fails on most days is a fault of the code, not of the night
    core.say(f"{sum(bool(done[x][0]) for x in mine)} of {len(mine)} days written; no arm's money is printed here: read() joins the six parts")
    if bad := [x for x in mine if state[x] == 2]:
        raise SystemExit(f"the passing arms are missing or not as they were on {', '.join(bad)}: run this part again before the reading")


def save(k, done, was):
    """The part's three files, whole again after every day."""
    R, C, S = (pd.DataFrame([r for x in sorted(done) for r in done[x][i]]) for i in range(3))
    if len(R):
        w = was.reset_index(names="day").melt("day", var_name="arm", value_name="was")
        R.round(4).merge(w, on=["day", "arm"], how="left").to_csv(core.out_dir() / f"lays_attack_daily_{k}.csv", index=False)
    if len(C):                                                                               # over the part's days: the sums, and the sum of the days' squares for the interval
        C = pd.concat([pd.DataFrame(done[x][1], columns=["arm", "cut", "value", "lays", "stake", "risk", "expected", "got"]).assign(day=x) for x in sorted(done)], ignore_index=True)
        few = lambda: C.groupby(["arm", "cut", "value"])["lays"].transform("sum") < 5  # noqa: E731
        C.loc[few(), "value"] = "fewer than 5 lays"                                          # and where these together are still fewer they stay here
        C = C[~few()].groupby(["day", "arm", "cut", "value"], as_index=False).sum().drop(columns="day")
        C.assign(sq=C["got"] ** 2, days=1).groupby(["arm", "cut", "value"], as_index=False).sum().round(2).to_csv(core.out_dir() / f"lays_attack_cuts_{k}.csv", index=False)
    if len(S):
        S.round(2).to_csv(core.out_dir() / f"lays_attack_stood_{k}.csv", index=False)


# ---------------------------------------------------------------------------------------------- the reading, once
def read(where):
    lo.registered(TAG)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    d, C, S = (pr.held_files(where, "lab-lays_attack_1225", f"lays_attack_{n}", PARTS) for n in ("daily", "cuts", "stood"))
    days = sorted(d["day"].unique())
    d = d[d["error"].isna()]
    T = {c: d.pivot(index="day", columns="arm", values=c).reindex(days).astype(float) for c in [*FIELDS, "was", "peak", "orders", "missed", "collar", "full"]}
    P, R, one = T["pnl"], T["risk"], d[d["arm"].eq("lay3")].set_index("day").reindex(days)
    gap = max((P[a] - T["was"][a]).abs().max() for a in ("lay3", "lay5")) if {"lay3", "lay5"} <= set(P) else np.inf
    if len(days) != DAYS or days[0] < START or days[-1] > LAST or not {"lay3", "lay5"} <= set(P) or P[["lay3", "lay5"]].isna().any().any() or gap > 1:
        raise SystemExit(f"{len(days)} of {DAYS} days, the passing arms GBP{gap:.2f} from their earlier selves: no reading. Run the short part again")
    cov = one["covered"].astype(float).fillna(0.0)
    live = [x for x in days if x >= STREAM_FROM and cov[x] >= .9]
    whole = lambda a, on: a in P and not P.loc[on, a].isna().any()  # noqa: E731
    lines = trials.parse(trials.LEDGER.read_text())[0]
    nt = trials.count_rules([x for x in lines if x.get("tag") != TAG], "horse_racing") + N_RULES
    boot, dsr = pr.boot, lambda z: overfit.dsr_check(np.asarray(z, float), nt, None)["dsr"] or 0.0
    print(f"{len(d):,} rows, {len(days)} days {days[0]} to {days[-1]}; lay3 and lay5 are their earlier selves (largest difference GBP{gap:.2f}); {nt:,} rules counted, {N_RULES} of them here\n"
          f"the live key: {len(live)} days with a ladder for 90% or more of lay3's liability" + (f", {live[0]} to {live[-1]}" if live else "") + "; from 10 November left out: "
          + (", ".join(f"{x} ({cov[x]:.0%})" for x in days if x >= STREAM_FROM and x not in live) or "none"))
    arms = [a for a in ON_BOOKS + ON_LIVE if whole(a, live if a in ON_LIVE else days)]
    print("three figures in brackets: the mean, then its 90% interval by days. Arms not read, failed on a day: " + (", ".join(a for a in ON_BOOKS + ON_LIVE if a not in arms) or "none"))

    def table(names, on):
        q = lambda c: T[c].loc[on]  # noqa: E731
        t = pd.DataFrame({"lays": q("fills").mean(), "horses": q("horses").mean(), "stake": q("stake").mean(), "liab": q("risk").mean(), "GBP": q("pnl").mean(), "per100": 100 * q("pnl").sum() / q("risk").sum(),
                          "exp%": 100 * q("expected").sum() / q("stake").sum(), "got%": 100 * q("got").sum() / q("stake").sum(), "sd": q("pnl").std(ddof=1), "worst": q("pnl").min(), "down": (q("pnl") < 0).sum(),
                          "1%worse": q("pnl_1").mean(), "3%worse": q("pnl_3").mean(), "order": q("pnl_order").mean(), "void": q("void").mean(), "missed": q("missed").mean(), "full": q("full").sum()})
        t[["low", "high"]] = [boot(P.loc[on, a])[1:] if a in names else (np.nan, np.nan) for a in t.index]
        t["DSR"] = [dsr(P.loc[on, a]) if a in names else np.nan for a in t.index]
        return t.reindex([a for a in names if a in arms])[["lays", "horses", "stake", "liab", "GBP", "low", "high", "per100", "DSR", "exp%", "got%", "sd", "worst", "down", "1%worse", "3%worse", "order", "void", "missed", "full"]].round(2).to_string()
    print("\n1. THE RECORDED BOOKS, 54 days, GBP a day after 2%, closed at the SP after cuts. liab: GBP at risk; per100: GBP on each 100 of it; order: the close as the order Betfair takes; void: lays a day of horses withdrawn, no bet; missed: orders a day "
          "that found nothing;\n   full: days at the day's limit. same, any, turn and near have no view\n" + table(ON_BOOKS, days))
    if live:
        print("\n2. THE LIVE KEY'S LADDER, 5 seconds after the minute, " + f"{len(live)} days; lay3, lay5, served3, turn3 and near3 on the same days' recorded books\n" + table(["lay3", "lay5", "served3", "turn3", "near3", *ON_LIVE], live))
    mean = lambda c, what: T[c][[a for a in arms if a.startswith(what) and a[len(what):].isdigit()]].mean(axis=1)  # noqa: E731

    def less(a, p, r, on, name):
        x, eq = P.loc[on, a] - p.loc[on], P.loc[on, a] - p.loc[on] * R.loc[on, a].sum() / max(r.loc[on].sum(), 1e-9)
        print(f"   {a} less {name}: GBP a day {boot(x)}, for the same liability {boot(eq)}; the control itself {boot(p.loc[on])}, {100 * p.loc[on].sum() / max(r.loc[on].sum(), 1e-9):+.2f} on each 100; ahead {int((x > 0).sum())} of {len(x)}")
        return boot(x)
    print("\n3. WHAT THE MODEL ADDS (the same day, resampled together)")
    for a, c, name, on in (("lay3", "turn3", "every runner in turn, its minutes and money", days), ("lay3", "near3", "every runner of the day at about its price, its minutes and money", days), ("best3", "bturn3", "every runner in turn on the live key", live),
                           ("best3", "bnear3", "every runner of the day at about its price on the live key", live), ("best5", "bturn5", "every runner in turn on the live key", live), ("best5", "bnear5", "every runner of the day at about its price on the live key", live),
                           ("live3", "lturn3", "every runner in turn on the live key", live), ("lay3", "served3", "the served price's lays", days), ("live3", "liveserved3", "the served price's lays", live)):
        if {a, c} <= set(arms) and len(on) > 1:
            less(a, P[c], R[c], on, name)
    for what, name in (("same", f"runners at random, its minutes and money (mean of {SAME})"), ("any", f"runners at random, their own minutes (mean of {ANY})")):
        if any(a.startswith(what) for a in arms):
            for a in ("lay3", "served3"):
                if a in arms:
                    less(a, mean("pnl", what), mean("risk", what), days, name)
    print("\n4. WAS THE LAY ON OFFER ON THE LIVE KEY? lay3's lays on days from 10 November, by the key of the poll they were read off: the share with GBP2 or more at our limit or better, and the share of our stake that "
          "money covers.\n   poll: in the 5 seconds to the read itself; minute: at the replay's minute; five, sixty: at some moment in the seconds after it")
    for k, g in [*S.groupby("key"), ("both", S)]:
        print(f"   {k}: {g['lays'].sum():,} lays; " + "; ".join(f"{w} {g[f'n_{w}'].sum() / max(g[f'had_{w}'].sum(), 1):.1%} of the {g[f'had_{w}'].sum():,} lays with a ladder, {g[f'gbp_{w}'].sum() / max(g[f'stake_{w}'].sum(), 1e-9):.1%} of their stake" for w in WINDOWS))
    print("\n5. WHERE IT IS MADE, GBP a day before commission with a 90% interval by days (normal), lay3 on 54 days, best3 and live3 on their days")
    G = C.groupby(["arm", "cut", "value"], as_index=False)[["lays", "stake", "risk", "expected", "got", "sq", "days"]].sum()
    for a in CUT_ARMS:
        x = G[G["arm"].eq(a)]
        for cut in x["cut"].unique():
            n = len(live) if a != "lay3" or cut.startswith("live ") else DAYS
            t = x[x["cut"].eq(cut)].set_index("value")
            m = t["got"] / n
            se = 1.645 * np.sqrt((t["sq"] - n * m ** 2).clip(lower=0) / (n - 1) / n)
            o = pd.DataFrame({"lays": t["lays"], "days": t["days"], "liab": t["risk"] / n, "GBP": m, "low": m - se, "high": m + se, "share": t["got"] / t["got"].sum(), "per100": 100 * t["got"] / t["risk"], "exp%": 100 * t["expected"] / t["stake"],
                              "got%": 100 * t["got"] / t["stake"]})
            o = o.sort_values("GBP", ascending=False) if cut == "course" else o
            print(f"   {a} by {cut}\n" + "\n".join("      " + z for z in o.round(2).to_string().splitlines()))
    print("\n6. A FEW HORSES? GBP a day before commission")
    for a, on in (("lay3", days), ("best3", live), ("live3", live)):
        if a in arms and len(on) > 1:
            g, q = T["got"].loc[on, a], lambda c: T[c].loc[on, a]  # noqa: B023
            print(f"   {a}: the day's ten largest liabilities hold {q('risk_top10').sum() / R.loc[on, a].sum():.1%} of the money and make {q('pnl_top10').sum() / g.sum():.1%} of the GBP; the ten best single horses of all the days, one a day at most, make {np.sort(q('best'))[-10:].sum() / g.sum():.1%}; without each day's best horse {boot(g - q('best'))}, "
                  f"without its best and worst {boot(g - q('best') - q('worst_horse'))}; first lays only {boot(q('pnl_first'))} after 2%; without the best 3 days {np.sort(P.loc[on, a])[:-3].mean():+.2f}; "
                  f"in the races whose field and riders are the morning's {boot(q('pnl_clean'))}")
    print("\n7. A SMALLER DAY, AND WHAT BETFAIR HOLDS. liability a day, GBP a day, per 100; then the most held at once on the usual and the worst day: each lay's own liability added up; Betfair's own worst case with the closing "
          "SP orders resting; matched bets alone\n   (one winner a race); the backs alone (the live trader's own; the retrained price's replayed); lays and backs together")
    E = {c: d.pivot(index="day", columns="arm", values=c).reindex(days).astype(float) for c in d.columns if c.startswith(("x_", "both_"))}
    for a, on in [(a, days) for a in ("cap1000", "cap2000", "cap3000", "lay3")] + [(a, live) for a in ("live1000", "live2000", "live3000", "live3")]:
        if a in arms and len(on) > 1:
            two = lambda c, F=E: f"{F[c].loc[on, a].median():,.0f}/{F[c].loc[on, a].max():,.0f}"  # noqa: E731,B023
            print(f"   {a}: GBP{R.loc[on, a].mean():,.0f} a day, GBP {boot(P.loc[on, a])}, {100 * P.loc[on, a].sum() / R.loc[on, a].sum():+.2f}, 3% worse {T['pnl_3'].loc[on, a].mean():+.2f}, order {boot(T['pnl_order'].loc[on, a])}; held: added up {two('peak', T)}, "
                  f"Betfair {two('x_lays')}, matched alone {two('x_matched')}; the live backs {two('x_real')}, with them {two('x_with_real')}; the retrained backs {two('x_cand')}, with them {two('x_with_cand')} ({two('x_with_cand_matched')} matched alone)")
    print(f"   horses laid that were also backed that day: by the live trader {E['both_real'].loc[days, 'lay3'].mean():.2f} a day, by the retrained price's backs {E['both_cand'].loc[days, 'lay3'].mean():.2f}, of {T['horses']['lay3'].mean():.1f} laid")
    print("\n8. WORSE PRICES, A LATER FILL, THE CUTS")
    for a, on in (("lay3", days), ("lay5", days), ("late3", days), ("wait3", days), ("best3", live), ("sent3", live), ("live3", live)):
        if a in arms and len(on) > 1:
            print(f"   {a}: GBP a day {boot(P.loc[on, a])}; 1% worse {boot(T['pnl_1'].loc[on, a])}; 3% worse {boot(T['pnl_3'].loc[on, a])}; without any cut {T['pnl_nocut'].loc[on, a].mean():+.2f}; cut by Betfair's own clock, lays off a book from before "
                  f"a withdrawal already made thrown out {boot(T['pnl_clock'].loc[on, a])}")
    print()
    out = {}
    for n in (3, 5):
        b, c, e = f"best{n}", f"bturn{n}", f"bnear{n}"
        if len(live) < 30 or not {b, c, e} <= set(arms):
            out[n] = f"NOT READ: {len(live)} stream days, {b} or a control not whole"
        else:
            own, more, like = boot(P.loc[live, b]), boot(P.loc[live, b] - P.loc[live, c]), boot(P.loc[live, b] - P.loc[live, e])
            why = [w for w, z in ((f"{b} makes {own}", own), (f"{b} less no view in its race {more}", more), (f"{b} less no view at its price {like}", like)) if not z[1] > 0]
            weak = [w for w, ok in ((f"the live session live{n}", whole(f"live{n}", live) and boot(P.loc[live, f"live{n}"])[1] > 0), (f"the orders as sent, sent{n}", whole(f"sent{n}", live) and boot(P.loc[live, f"sent{n}"])[1] > 0),
                                    ("prices 3% worse", boot(T["pnl_3"].loc[live, b])[1] > 0), ("the served price on the live key (mean)", whole("liveserved3", live) and P.loc[live, "liveserved3"].mean() > 0),
                                    ("the races whose field and riders are the morning's (mean)", T["pnl_clean"].loc[live, b].mean() > 0), ("the close as the order Betfair takes (mean)", T["pnl_order"].loc[live, b].mean() > 0)) if not ok]
            out[n] = f"FALLS: {'; '.join(why)}" if why else f"STANDS: {b} {own} GBP a day, less no view in its race {more}, at its price {like}" + (f". NOT TO BE BET YET, not above zero: {'; '.join(weak)}" if weak else "")
        print(f"READING lay{n}: {out[n]}")
    return T, out


if __name__ == "__main__" and len(sys.argv) > 1:
    read(sys.argv[1])
elif __name__ == "__main__":                                                                # a spawned worker imports this file again
    core.main(run)

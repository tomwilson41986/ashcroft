"""The attack on the lay book (research/lab/exp or done/lays_attack_1225.py): the passing arm is the desk's own session bet for bet, no view spends the same money at the same minute, the live key's
ladder is read moment by moment as a slow reading of the record has it, through a recorder killed and started again, what we took is not met twice, Betfair's worst case is one winner a race, and the six parts are read together only when
whole. Every frame here is MADE UP: it checks code, never horses."""
import gzip
import importlib.util
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import Future
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(os.environ.get("ASHCROFT_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(ROOT))
from tests.test_strategy_arms import A, B, C, D_, E, MID, START, _book, day  # noqa: E402,F401  (the made-up day: A and D_ long in the market, B short)
from trading.exchange import Book, Quote  # noqa: E402

PRICE = {(MID, A): 5.0, (MID, B): 4.0, (MID, C): 4.0, (MID, D_): 20.0, (MID, E): 8.0}
T0 = datetime(2026, 11, 12, 6, 20, tzinfo=timezone.utc)
DAY = "2026-11-12"


@pytest.fixture(scope="module")
def m():
    f = os.environ.get("LAYS_ATTACK") or next((ROOT / "research/lab").glob("*/lays_attack_1225.py"))
    s = importlib.util.spec_from_file_location("lays_attack_1225", f)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


def stream(changes, start=T0 - timedelta(minutes=70)):
    """Betfair's lines for one market: an image of the made-up book at `start`, then (time, runner, side, price, size) changes; None as runner: a new image of the book as it stands,
    or with "alive" for a side a sign of life."""
    book = {s: {"atb": dict(q.back), "atl": dict(q.lay)} for s, q in _book(0).runners.items()}
    ms = lambda t: int(t.timestamp() * 1000)  # noqa: E731
    defn = {"status": "OPEN", "inPlay": False, "marketTime": START.isoformat(), "runners": [{"id": s, "status": "ACTIVE"} for s in book]}
    line = lambda t, mc: json.dumps({"rt": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "m": json.dumps({"op": "mcm", "pt": ms(t), "mc": [mc]})})  # noqa: E731
    image = lambda: {"id": MID, "img": True, "marketDefinition": defn, "rc": [{"id": s, **{k: [[p, z] for p, z in x.items()] for k, x in b.items()}, "ltp": 5.0} for s, b in book.items()]}  # noqa: E731
    out = [line(start, image())]
    for t, s, side, p, z in changes:
        if side == "alive":
            out.append(json.dumps({"rt": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "m": json.dumps({"op": "mcm", "pt": ms(t), "ct": "HEARTBEAT"})}))
            continue
        if s is None:
            out.append(line(t, image()))
            continue
        book[s][side].pop(p, None)
        if z > 0:
            book[s][side][p] = z
        out.append(line(t, {"id": MID, "rc": [{"id": s, side: [[p, z]]}]}))
    return out


def store(m, monkeypatch, lines, tmp_path):
    """The lines as a recorder killed and started again leaves them: written by the recorder's own Writer, the first session's last part cut off on the disk and the second's hour
    added to it, the parts in between numbered over; one part no file at all, one written in the evening that must not be asked for."""
    from greyhound.stream_record import Writer
    raw, now = {}, [0.0]
    cut = np.array_split(np.array(lines, dtype=object), 5)
    w = Writer(date.fromisoformat(DAY), put=raw.__setitem__, root=tmp_path / "stream", clock=lambda: now[0], prefix="betfair_stream/horse", keep_local=False)

    def write(x):
        for ln in x:
            row = json.loads(ln)
            w.write(datetime.fromisoformat(row["rt"].replace("Z", "+00:00")), row["m"])
    write(cut[0])
    w.maybe_roll(force=True)                                                                 # part 0, in S3
    write(cut[1])
    w.f.close()                                                                               # part 1, on the disk when the session is killed: its end is lost
    left = tmp_path / "stream" / "part-001.jsonl.gz"
    left.write_bytes(left.read_bytes()[:-6])
    (tmp_path / "stream" / "part-000.jsonl.gz").write_bytes(b"")                              # (the next session counts the files left: two here, so that nothing is written over)
    w = Writer(date.fromisoformat(DAY), put=raw.__setitem__, root=tmp_path / "stream", clock=lambda: now[0], prefix="betfair_stream/horse", keep_local=False)
    assert w.part == 2
    write(cut[2])
    w.maybe_roll(force=True)
    write(cut[4])
    w.maybe_roll(force=True)                                                                 # numbered before the part it follows
    w.part = 1
    write(cut[3])                                                                             # its own hour behind the killed session's
    w.maybe_roll(force=True)
    pre = f"betfair_stream/horse/{DAY}/"
    assert sorted(raw) == [f"{pre}part-{i:03d}.jsonl.gz" for i in range(4)]
    raw[f"{pre}part-009.jsonl.gz"] = b"not a part"
    monkeypatch.setattr(m.data_b, "_ls", lambda p: sorted([*raw, f"{pre}part-010.jsonl.gz", f"{pre}note.txt"]))
    monkeypatch.setattr(m.data_b, "_modified", lambda k: pd.Timestamp(f"{DAY}T20:00:00Z") if "010" in k else None)
    monkeypatch.setattr(m.ac, "get", lambda k: raw[k])
    return raw


def test_the_ladder_is_read_as_a_slow_reading_has_it(m, monkeypatch, tmp_path):
    r = np.random.default_rng(3)
    at, ch = T0 - timedelta(minutes=5), []
    while at < T0 + timedelta(minutes=12):
        at += timedelta(milliseconds=int(r.integers(200, 9000)))
        ch.append((at, None, "", 0, 0) if r.random() < .02 else (at, int(r.choice([A, B, C])), "atl", float(r.choice([2.0, 2.02, 2.04, 2.06, 4.2, 4.3])), float(r.choice([0, 0, 5, 20, 60]))))
    quiet = [c for c in ch if not T0 + timedelta(minutes=6) < c[0] < T0 + timedelta(minutes=9)]                          # three minutes without a word: a lost connection
    quiet = [c if not T0 + timedelta(minutes=2) < c[0] < T0 + timedelta(minutes=4) else (c[0], A, "alive", 0, 0) for c in quiet]          # two in which nothing changes: no loss
    store(m, monkeypatch, stream(quiet, T0 - timedelta(minutes=5)), tmp_path)
    marks = sorted(t + timedelta(seconds=s) for t in (T0 + timedelta(minutes=k) for k in range(12)) for s in (0, 5))
    asks = [(T0 + timedelta(seconds=int(a)), T0 + timedelta(seconds=int(a) + int(w)), MID, B, 2.04) for a, w in zip(r.integers(0, 600, 40), r.choice([0, 5, 60], 40))]
    polls, got, note = m.live_ladders(DAY, {MID}, marks, asks)
    assert "5 parts read, 1 unreadable" in note
    # the slow reading: every change in turn
    state, seen = {s: dict(q.lay) for s, q in _book(0).runners.items()}, []
    for t, s, side, p, z in quiet:
        if s is not None and side != "alive":
            state[s].pop(p, None)
            if z:
                state[s][p] = z
        seen.append((t, {k: dict(v) for k, v in state.items()}))
    then = lambda t: [x for a, x in seen if a < t][-1]  # noqa: E731
    lost = lambda t: t - max(a for a, _ in seen if a < t) > timedelta(seconds=30)  # noqa: E731
    have = dict(polls[MID])
    assert set(have) == {t for t in marks if not lost(t)} and len(have) < len(marks)
    prev = None
    for t, b in polls[MID]:
        for s, q in b.runners.items():
            assert dict(q.lay) == {p: z for p, z in then(t)[s].items()}
            if prev is not None:                                                             # the least that stood at each price since the moment before
                path = [then(prev)[s]] + [x[s] for a, x in seen if prev <= a < t]
                for p in {2.0, 2.02, 2.04, 2.06, 4.2, 4.3}:
                    least = min(x.get(p, 0.0) for x in path)
                    assert q.low.get(p, then(t)[s].get(p, 0.0)) == least
        prev = t
    stands = lambda x: sum(z for p, z in x[B].items() if p <= 2.04)  # noqa: E731
    for (a, b, *_), g in zip(asks, got):
        if lost(a):
            assert np.isnan(g)
        else:
            assert g == max([stands(then(a))] + [stands(x) for t, x in seen if a <= t <= b])


def test_what_we_took_is_met_once_and_a_fresh_offer_counts(m):
    def poll(k, lay, low=None):
        q = Quote(B, back=[(1.9, 50.0)], lay=lay)
        q.low = low or {}
        return T0 + timedelta(minutes=k), Book(MID, "OPEN", False, None, {B: q})
    ps = [poll(0, [(2.0, 1.0), (2.02, 50.0), (2.04, 30.0)]), poll(1, [(2.02, 50.0), (2.04, 30.0)]), poll(2, [(2.02, 50.0)], {2.02: 10.0}), poll(3, [(2.04, 30.0)]), poll(4, [(2.02, 25.0)], {2.02: 0.0})]
    D = SimpleNamespace(polls={MID: ps}, poll_times={MID: [t for t, _ in ps]}, starts={MID: START}, real_fills={})
    d = m.LiveData(D)
    x = m.mas.LevelExchange(d, bank=0.0)

    def lays(k):
        d.now = T0 + timedelta(minutes=k)
        return x.books([MID])[MID].runners[B].lay
    assert lays(0) == [(2.02, 51.0), (2.04, 30.0)]                                             # GBP1 alone is shown with the next price
    assert m.rolled([(1.95, .5), (1.9, 1.0), (1.85, 9.0), (1.8, 2.0), (1.7, 3.0), (1.6, 4.0)]) == [(1.85, 10.5), (1.8, 2.0), (1.7, 3.0)]
    assert x.lay(MID, B, 2.02, 40.0, "x").matched == 40.0
    assert lays(1) == [(2.02, 10.0), (2.04, 30.0)]                                              # the same money, standing: what we left of it
    assert lays(2) == [(2.02, 40.0)]                                                              # it fell to 10 and 40 more came: only 10 of ours is still in the count
    assert lays(3) == [(2.04, 30.0)] and lays(4) == [(2.02, 25.0)]                               # gone from the ladder, then back: a fresh offer
    d.now = T0 + timedelta(minutes=4, seconds=31)
    assert x.books([MID]) == {}                                                                     # a ladder over 30 seconds old is none


def test_the_same_liability_the_same_spread_and_betfairs_clock(m):
    """At a longer price a smaller stake; the control of a lay is as tight a book as its own; a withdrawal the recorded books show a minute late does not cut a lay met on the live key after it."""
    q = lambda s, b, l: Quote(s, back=[(b, 50.0)] if b else [], lay=[(l, 500.0)])  # noqa: E731,E741
    b = Book(MID, "OPEN", False, None, {A: q(A, 4.0, 5.0), B: q(B, 4.8, 5.0), C: q(C, 4.9, 5.1), D_: q(D_, None, 4.6), E: q(E, 2.0, 5.9)})
    ps = [(T0 + timedelta(seconds=s), b) for s in (0, 5)]
    X = SimpleNamespace(polls={MID: ps}, poll_times={MID: [t for t, _ in ps]}, starts={MID: START}, real_fills={}, settled={(MID, s): (5.0, "LOSER") for s in (A, B, C, E)}, day=DAY, clean={MID})
    rows = pd.DataFrame({"ts": ["2026-11-12T06:20:00Z"], "market_id": [MID], "selection_id": [B], "price": [3.0], "decision_price": [3.0], "matched": [100.0], "avg_price": [3.0], "ev": [.1]})
    o = m.resend(rows, X, m.LiveData, m.Five, True)
    assert o["matched"].tolist() == [50.0] and o["avg_price"].tolist() == [5.0] and o["ev"].iloc[0] == pytest.approx(1 - 5 / (3 / .9))                         # GBP200 at risk either way
    assert not len(m.resend(rows, X, m.LiveData, m.Five, False))                                    # as sent, at 3.0: nothing
    near = lambda s: m.in_turn(o.assign(selection_id=s), X, m.LiveData, m.LAG, True)  # noqa: E731
    assert set(near(B)["selection_id"]) == {B, C} and set(near(A)["selection_id"]) == {A, B, C} and set(near(D_)["selection_id"]) == {A, B, C, D_, E}
    assert (near(A)["matched"] * (near(A)["avg_price"] - 1)).sum() == pytest.approx(200)
    rem = pd.DataFrame({"market_id": [MID], "selection_id": [D_], "af": [20.0], "rt": [pd.Timestamp("2026-11-12T06:19:30Z")], "first_seen": [pd.Timestamp("2026-11-12T06:21:00Z")]})
    kind, true = m.bets(o, X, rem), m.bets(o, X, rem, True)
    assert kind["cut_factor"].tolist() == [.8] and kind["gone"].all() and true["cut_factor"].tolist() == [1.0] and not true["gone"].any()
    assert m.money(kind, DAY)["got"] == pytest.approx(50 * (1 - 4 / 5)) and m.money(true, DAY)["got"] == pytest.approx(0) and m.money(kind, DAY)["pnl_clean"] == m.money(kind, DAY)["pnl"]
    X.clean = set()
    assert m.money(m.bets(o, X, rem), DAY)["pnl_clean"] == 0


def test_betfair_holds_one_winner_a_race(m):
    lay, back = lambda s, p: [s, s * (p - 1), 0.0, 0.0], lambda s, p: [0.0, 0.0, s, s * (p - 1)]  # noqa: E731
    assert m.worst({1: lay(100, 5), 2: lay(50, 4)}, True) == 400 and m.worst({1: lay(100, 5), 2: lay(50, 4)}, False) == 350
    assert m.worst({1: lay(100, 5), 2: back(30, 8)}, True) == 430 and m.worst({1: lay(100, 5), 2: back(30, 8)}, False) == 430
    assert m.worst({1: back(30, 8)}, True) == 30 and m.worst({1: [100, 400, 100, 500]}, True) == 400 and m.worst({1: [100, 400, 100, 500]}, False) == 0
    f = lambda *r: pd.DataFrame(r, columns=["ts", "market_id", "selection_id", "matched", "avg_price"])  # noqa: E731
    a, b = f(("2026-11-12T06:00:00Z", "1.1", 1, 100.0, 5.0), ("2026-11-12T06:05:00Z", "1.2", 7, 10.0, 3.0), ("2026-11-12T13:30:00Z", "1.2", 8, 100.0, 4.0)), f(("2026-11-12T06:01:00Z", "1.1", 2, 30.0, 8.0))
    starts = {"1.1": datetime(2026, 11, 12, 13, 0, tzinfo=timezone.utc), "1.2": datetime(2026, 11, 12, 15, 0, tzinfo=timezone.utc)}
    assert m.held_at_once(a, a.iloc[:0], starts) == 420 and m.held_at_once(a, b, starts) == 450 and m.held_at_once(a.iloc[:0], b, starts) == 30 and m.held_at_once(a.iloc[:0], b.iloc[:0], starts) == 0
    assert m.exposure(a, b, b.assign(selection_id=1), starts)["both_cand"] == 1


@pytest.fixture
def made(m, day, monkeypatch, tmp_path):  # noqa: F811
    """The made-up day moved to 12 November with a runner withdrawn after the first minutes, the books read by the trader, and the live key's record of it."""
    shift = timedelta(days=10)
    move = lambda t: t + shift  # noqa: E731
    day.day, day.markets[0].start = move(day.day), move(START)
    day.starts = {MID: move(START)}
    day.polls = {MID: [(move(t), b) for t, b in day.polls[MID]]}
    for k in range(3, 8):                                                                         # a few more minutes of the same book
        day.polls[MID].insert(-1, (T0 + timedelta(minutes=k), _book(k)))
    for i, (_, b) in enumerate(day.polls[MID][:-1]):
        b.runners[B].lay = [(2.02, 60.0), (2.04, 40.0)] if i < 3 else [(2.06, 50.0)]
    day.poll_times = {MID: [t for t, _ in day.polls[MID]]}
    day.ledger = day.ledger.assign(ts="2026-11-12T06:20:00Z")
    day.settled[MID, E] = (float("nan"), "REMOVED")
    rem = pd.DataFrame({"market_id": [MID], "selection_id": [E], "af": [12.0], "rt": [pd.Timestamp("2026-11-12T10:00:00Z")], "first_seen": [pd.Timestamp("2026-11-12T10:01:00Z")]})
    written = pd.Timestamp("2026-11-12T04:10:00Z")
    monkeypatch.setattr(m.mas, "load", lambda d: (SimpleNamespace(**vars(day)), rem, written))
    monkeypatch.setattr(m, "DRAWS", 2000)
    reads = pd.DataFrame({"polled_utc": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in day.poll_times[MID][:-1]], "market_id": MID, "is_delayed": [0, 0, 1, 0, 0, 0, 0, 0], "source": "trader"})
    monkeypatch.setattr(m.ac, "csv", lambda key, **k: reads if "books_trader" in key else pd.DataFrame())
    word = [(T0 - timedelta(minutes=70) + timedelta(seconds=30 * i), D_, "atb", 30.0, 10.0 + i % 2) for i in range(1, 170)]              # something is said every half minute
    book = [(T0 - timedelta(minutes=2), B, "atl", 2.02, 60.0), (T0 - timedelta(minutes=2), B, "atl", 2.04, 40.0), (T0 + timedelta(seconds=3), B, "atl", 2.02, 0.0),
            (T0 + timedelta(seconds=40), B, "atl", 2.02, 25.0), (T0 + timedelta(minutes=3, seconds=1), B, "atl", 2.02, 0.0), (T0 + timedelta(minutes=3, seconds=1), B, "atl", 2.04, 0.0),
            (T0 + timedelta(minutes=3, seconds=1), B, "atl", 2.08, 50.0)]
    store(m, monkeypatch, stream(sorted(word + book, key=lambda x: x[0])), tmp_path)
    return day, rem, written


def test_a_whole_day(m, made, monkeypatch):
    D, rem, written = made
    seen, real = {}, m.bets
    monkeypatch.setattr(m, "bets", lambda rows, *a: seen.setdefault(len(seen), rows.copy()) is None or real(rows, *a))
    cand = [{"ts": "2026-11-12T06:21:00Z", "market_id": MID, "selection_id": A, "matched": 40.0, "avg_price": 9.0}]
    _, rows, parts, stood, note, said = m.day_job((DAY, PRICE, {MID: ("hurdle", True)}, cand))
    assert not note, note
    assert [r["arm"] for r in rows] == m.arms_of(DAY) and not any(r["error"] for r in rows)
    r = {x["arm"]: x for x in rows}
    # lay3 is plans_recorded's own
    X = SimpleNamespace(**vars(D))
    X.preds = D.preds.assign(predicted_bfsp=[PRICE[MID, s] for s in D.preds["selection_id"]])
    monkeypatch.setattr(m.pr, "DRAWS", 2000)
    t_end = m.data_b.uk_time(DAY, "10:03").to_pydatetime()
    b, acc = m.pr.one_arm(X, "lay3", m.ac.session_start(D, "win"), t_end, rem, {})
    was, _ = m.pr.money(b, DAY)
    assert was["fills"] >= 2 and set(b["selection"]) == {str(B)}
    assert all(r["lay3"][k] == pytest.approx(was[k]) for k in ("fills", "stake", "expected", "got", "pnl", "pnl_order")) and r["lay3"]["risk"] == pytest.approx(was["lay_risk"]) and r["lay3"]["peak"] == pytest.approx(acc["peak"])
    # the money by hand: closed at 2.5, the price cut 12% by the withdrawal at 10:00
    cut = np.maximum(1.01, b["entry_price"] * .88)
    assert (b["cut_factor"] == .88).all() and r["lay3"]["got"] == pytest.approx((b["stake"] * (1 - cut / 2.5)).sum())
    assert r["lay3"]["pnl_nocut"] == pytest.approx(.98 * (b["stake"] * (1 - b["entry_price"] / 2.5)).sum()) and r["lay3"]["pnl_3"] < r["lay3"]["pnl_1"] < r["lay3"]["pnl"]
    # no view: the same liability in the same race, on whoever can take it; the withdrawn horse is no bet
    three = seen[0]
    risk = (three["matched"] * (three["avg_price"] - 1)).sum()
    same = {i: x for i, x in seen.items() if len(x) and x["selection_id"].nunique() > 1}
    assert len(same) and all(r[f"same{i}"]["horses"] >= 1 for i in range(m.SAME))
    turn = m.in_turn(three, D, m.ac.ReplayData, timedelta(0))
    assert (turn["matched"] * (turn["avg_price"] - 1)).sum() == pytest.approx(risk) and set(turn["selection_id"]) == {A, B, C, E}               # D_ is over 20
    assert r["turn3"]["risk"] < risk and r["turn3"]["horses"] == 3
    near = m.in_turn(three, D, m.ac.ReplayData, timedelta(0), True)
    assert set(near["selection_id"]) == {B} and (near["matched"] * (near["avg_price"] - 1)).sum() == pytest.approx(risk)                          # nobody else is near 2
    # one minute later: the first lay's price is there at 06:21, so the late order is filled one minute's book on
    assert r["late3"]["fills"] >= 1 and r["wait3"]["fills"] >= 1 and r["cap1000"]["risk"] <= 1000 + 1e-6 and r["key3"]["fills"] >= 1
    # the live key: at 06:20:05 the 2.02 is gone (it went 3 seconds after the minute) and the best lay is the 2.04
    i = three[three["ts"].eq("2026-11-12T06:20:00Z")].index[0]
    assert three.loc[i, "price"] == 2.04 and three.loc[i, "matched"] == 100.0
    z = pd.DataFrame(stood)
    assert z["lays"].sum() == z["had_minute"].sum() == len(three) and set(z["key"]) <= {"live", "delayed"} and z["gbp_minute"].sum() >= 100
    best = m.resend(three, SimpleNamespace(**live(m, D)), m.LiveData, m.Five, True)
    assert best.iloc[0]["matched"] == 40.0 and best.iloc[0]["avg_price"] == 2.04 and r["best3"]["stake"] == pytest.approx(best["matched"].sum())
    assert best["matched"].sum() <= three["matched"].sum() and r["sent3"]["stake"] <= r["lay3"]["stake"] + 1e-6 and r["live3"]["fills"] >= 1 and r["best3"]["covered"] == 1.0
    assert r["bturn3"]["horses"] == 3 and r["lay3"]["x_lays"] == pytest.approx(r["lay3"]["risk"]) and r["lay3"]["x_with_real"] == pytest.approx(r["lay3"]["risk"] + 40) and r["lay3"]["both_cand"] == 0
    p = pd.DataFrame(parts, columns=["arm", "cut", "value", "lays", "stake", "risk", "expected", "got"])
    for (a, c), g in p.groupby(["arm", "cut"]):
        assert g["got"].sum() == pytest.approx(r[a]["got"], abs=.01) and g["lays"].sum() == r[a]["fills"], (a, c)
    assert {"the poll's key", "live offer at our limit 5s on", "code", "course"} <= set(p.loc[p["arm"].eq("lay3"), "cut"]) and "5 parts read" in said and "live 7" in said


def live(m, D):
    marks = sorted({*(ms := [T0 + timedelta(minutes=k) for k in range(-30, 12)]), *(t + timedelta(seconds=5) for t in ms)})
    polls, _, _ = m.live_ladders(DAY, {MID}, marks, [])
    polls = {MID: [*polls[MID], D.polls[MID][-1]]}
    return {**vars(D), "polls": polls, "poll_times": {MID: [t for t, _ in polls[MID]]}}


def test_a_broken_arm_leaves_the_others_and_a_day_before_the_stream_has_no_live_arm(m, made, monkeypatch):
    monkeypatch.setattr(m, "STREAM_FROM", "2026-11-13")
    monkeypatch.setattr(m, "Any", None)
    _, rows, parts, stood, note, _ = m.day_job((DAY, PRICE, {}, []))
    r = {x["arm"]: x for x in rows}
    assert "any0 failed" in note and list(r) == m.ON_BOOKS and [a for a, x in r.items() if x["error"]] == ["any0", "any1", "any2"] and not stood
    was = pd.Series({"lay3": r["lay3"]["pnl"], "lay5": r["lay5"]["pnl"] + 3})
    assert m.off(rows, was) == pytest.approx(3) and m.off(rows[1:], was) == np.inf
    with pytest.raises(ValueError, match="not one of the test's days"):
        m.attacked("2026-12-22", {}, {}, [])


def test_the_reading(m, tmp_path, monkeypatch, capsys):
    f = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(m.trials, "LEDGER", f)
    f.write_text(json.dumps({"kind": "preregistration", "tag": "another", "sport": "horse_racing", "n_rules": 5}) + "\n")
    with pytest.raises(PermissionError, match="not registered"):
        m.read(tmp_path)
    f.write_text(json.dumps({"kind": "preregistration", "tag": m.TAG, "sport": "horse_racing", "n_rules": m.N_RULES}) + "\n")
    days, r = list(pd.date_range(m.START, m.LAST).strftime("%Y-%m-%d")), np.random.default_rng(1)
    monkeypatch.setattr(m.core, "out_dir", lambda: tmp_path)
    was = pd.DataFrame({"lay3": 80.0, "lay5": 82.0}, index=days)
    level = defaultdict(lambda: 20.0, lay3=80, lay5=82, best3=50, best5=45, bturn3=5, bnear3=8, bturn5=44, bnear5=5, turn3=-10, live3=40, sent3=45, live5=30, sent5=40, liveserved3=15)

    def write(level=level, gone=()):
        for i, k in enumerate(m.PARTS):
            done = {}
            for x in days[i::6]:
                e = r.normal(0, 30)
                rows = [{"day": x, "arm": a, "error": "", **dict.fromkeys(m.FIELDS, 1.0), "risk": 1000.0, "stake": 200.0, "got": level[a] + e, "pnl": level[a] + (e + r.normal(0, 5) if a not in ("lay3", "lay5") else 0),
                         "pnl_3": level[a] - 10 + e, "peak": 900.0, "orders": 9, "missed": 1, "collar": 0, "full": 1, "covered": 1.0 if x != "2026-11-10" else .4,
                         **({c: 5.0 for c in ("x_lays", "x_matched", "x_real", "x_with_real", "x_cand", "x_with_cand", "x_with_cand_matched", "both_real", "both_cand")} if a[:3] in ("lay", "cap", "liv") else {})}
                        for a in m.arms_of(x) if (a, x) not in gone]
                done[x] = (rows, [("lay3", "price", "4-8", 3, 100.0, 400.0, 10.0, 12.0), ("live3", "price", "4-8", 3, 100.0, 400.0, 10.0, 12.0)],
                           [{"day": x, "key": "live", "lays": 4, "stake": 100.0, **{f"{a}_{w}": 3 for a in ("had", "stake", "n", "gbp") for w in ("poll", "minute", "five", "sixty")}}] if x >= m.STREAM_FROM else [])
            m.save(k, done, was)
    write()
    T, out = m.read(tmp_path)
    text = capsys.readouterr().out
    assert T["pnl"].shape == (54, 34) and "41 days with a ladder" in text and "2026-11-10 (40%)" in text and out[3].startswith("STANDS") and "NOT TO BE BET" not in out[3] and out[5].startswith("FALLS: best5 less no view in its race")
    assert "Arms not read, failed on a day: none" in text and "{" not in text and "nan (" not in text
    write(defaultdict(lambda: 20.0, {**level, "live3": -20, "liveserved3": -20}))
    assert "NOT TO BE BET YET, not above zero: the live session live3; the served price on the live key" in m.read(tmp_path)[1][3]
    write(defaultdict(lambda: 20.0, {**level, "bnear3": 49}))                                    # as good as any horse of its price: no view, no pass
    assert m.read(tmp_path)[1][3].startswith("FALLS: best3 less no view at its price")
    write(gone={("bturn3", days[30])})
    assert m.read(tmp_path)[1][3].startswith("NOT READ") and "failed on a day: bturn3" in capsys.readouterr().out
    was["lay3"] = 77.0
    write()
    with pytest.raises(SystemExit, match="GBP3.00 from their earlier selves"):
        m.read(tmp_path)
    (tmp_path / "lays_attack_daily_g.csv").unlink()
    with pytest.raises(SystemExit, match="lays_attack_daily_g.csv"):
        m.read(tmp_path)


class Pool:
    """An executor that runs in this process; `script` says what each day's nth call does."""
    script: dict = {}

    def __init__(self, **k):
        assert k["max_workers"] >= 1

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, job):
        f, do = Future(), self.script[job[0]].pop(0)
        f.set_exception(do) if isinstance(do, Exception) else f.set_result(do)
        return f


def test_a_lost_worker_costs_a_day_not_the_part(m, tmp_path, monkeypatch, capsys):
    days = list(pd.date_range(m.START, m.LAST).strftime("%Y-%m-%d"))
    d = pd.DataFrame({"day": days, "market": "1.10", "sel": 7, "p_cand": 3.0, "code": "flat", "clean": True})
    b = pd.DataFrame({"race_date": days, "ts": "x", "market_id": "1.10", "selection_id": 7, "matched": 2.0, "avg_price": 3.0})
    was = pd.DataFrame({"lay3": 100.0, "lay5": 90.0}, index=days)
    monkeypatch.setattr(m.lo, "registered", lambda tag: None)
    monkeypatch.setattr(m, "earlier", lambda: (d, b, was))
    monkeypatch.setattr(m, "ProcessPoolExecutor", Pool)
    monkeypatch.setenv("LAB_FOLD", "b")
    monkeypatch.setenv("LAB_OUT", str(tmp_path))
    mine = days[1::6]

    def out(x, off=0.0, bad=()):
        rows = [{"day": x, "arm": a, "error": "ValueError: x" if a in bad else "", "pnl": {"lay3": 100.0 + off, "lay5": 90.0}.get(a, 12345.67)} for a in m.arms_of(x)]
        return x, rows, [("lay3", "price", "4-8", 1, 10.0, 40.0, 1.0, 2.0)], [{"day": x, "key": "live", "lays": 1}], "", "books read"
    script = {x: [out(x)] for x in mine}
    script[mine[0]], script[mine[1]], script[mine[2]] = [RuntimeError("the pool broke"), out(mine[0])], [out(mine[1], 5.0), out(mine[1])], [out(mine[2], bad=("live3", "any0")), out(mine[2])]
    monkeypatch.setattr(Pool, "script", script)
    m.run()
    text, r = capsys.readouterr().out, pd.read_csv(tmp_path / "lays_attack_daily_b.csv")
    assert not any(script.values()) and "once more, 3 days" in text and "12345" not in text and "GBP5.00 off" in text
    assert sorted(r["day"].unique()) == mine and len(r) == sum(len(m.arms_of(x)) for x in mine) and r["error"].isna().all() and (r.loc[r["arm"].eq("lay3"), ["pnl", "was"]] == 100).all().all()
    c = pd.read_csv(tmp_path / "lays_attack_cuts_b.csv").iloc[0]
    assert c["days"] == 9 and c["got"] == 18 and c["sq"] == 36 and len(pd.read_csv(tmp_path / "lays_attack_stood_b.csv")) == 9
    few = [("lay3", "course", "x", 1, 10.0, 40.0, 1.0, 2.0), ("lay3", "course", "y", 1, 10.0, 40.0, 1.0, 3.0)]                       # sums of a few lays do not leave a job
    m.save("b", {x: ([{"day": x, "arm": "lay3"}], few if x in mine[:2] else [], []) for x in mine}, was)
    assert not len(pd.read_csv(tmp_path / "lays_attack_cuts_b.csv"))
    m.save("b", {x: ([{"day": x, "arm": "lay3"}], few if x in mine[:3] else [], []) for x in mine}, was)
    c = pd.read_csv(tmp_path / "lays_attack_cuts_b.csv")
    assert c["value"].tolist() == ["fewer than 5 lays"] and c.iloc[0][["lays", "got", "sq", "days"]].tolist() == [6, 15, 75, 3]
    Pool.script = {x: [out(x)] for x in mine} | {mine[3]: [RuntimeError("lost")] * 2}
    with pytest.raises(SystemExit, match=mine[3]):
        m.run()
    assert pd.read_csv(tmp_path / "lays_attack_daily_b.csv")["day"].nunique() == 8

"""us/bettor.py: the US picks bettor. GBP2 a bet, two bets a pick, never twice, stops when it cannot tell.

Format fixtures only (markets, runners and prices written for the code); no figure here is data."""
from datetime import date, datetime, timezone

import pandas as pd

from trading.exchange import Book, Quote
from us import bettor as b

DAY = date(2026, 12, 2)
RUNNERS = [{"selectionId": 7, "runnerName": "Fixture Horse", "metadata": {"CLOTH_NUMBER": "5"}},
           {"selectionId": 8, "runnerName": "Other Horse", "metadata": {"CLOTH_NUMBER": "6"}}]
EV = {"id": "e1", "venue": "Philadelphia", "name": "Philadelphia (US) 2nd Dec"}
CAT = [{"marketId": "1.10", "marketName": "R3 1m Clm", "marketStartTime": "2026-12-02T18:00:00.000Z", "event": EV,
        "description": {"marketType": "WIN"}, "runners": RUNNERS},
       {"marketId": "1.11", "marketName": "To Be Placed", "marketStartTime": "2026-12-02T18:00:00.000Z", "event": EV,
        "description": {"marketType": "PLACE"}, "runners": RUNNERS}]


def picks():
    return pd.DataFrame([{"track": "PRX", "race": 3, "program": "5", "horse": "Fixture Ho", "lines": "entry1"},
                         {"track": "MVR", "race": 1, "program": "2", "horse": "Nowhere", "lines": "entry1"}])


class FakeEx:
    def __init__(self, back=(4.0, 10.0), reply="SUCCESS", record=()):
        self.back, self.reply, self.record, self.sent = back, reply, list(record), []

    def books(self, mids):
        q = Quote(selection_id=7, back=[self.back] if self.back else [])
        return {m: Book(m, "OPEN", False, 100.0, {7: q}) for m in ("1.10", "1.11")}

    def _place(self, mid, instruction, ref):
        self.sent.append(instruction)
        if self.reply is None:
            return None
        return {"status": self.reply, "instructionReports": [{"status": self.reply, "betId": "b1", "sizeMatched": 0}]}

    def orders(self, mids, refs):
        return [o for o in self.record if o["customerOrderRef"] in refs]


def test_sam_houston_zia_park_and_los_alamitos_are_matched():
    """The owner, 27 Dec 2026: "yes, add them to Betfair Bettor". The venue names are Betfair's (reports/us_breed)."""
    from us.power_picks import TRACKS
    for code, venue in (("HOU", "Sam Houston Race Park"), ("HOU", "Sam (Us) Houston Race Park"), ("ZIA", "Zia Park"),
                        ("LRC", "Los Alamitos")):
        cat = [dict(m, event=dict(m["event"], venue=venue, name=f"{venue} (US) 2nd Dec")) for m in CAT]
        found, missed = b.match_picks(picks().query("track == 'PRX'").assign(track=code), cat)
        assert [f["market_id"] for f in found] == ["1.10"] and not missed
        assert code in TRACKS                                    # the nightly download asks HRN for it
        assert not b.match_picks(picks().query("track == 'PRX'").assign(track=code), CAT)[0]     # and not at Parx


def test_picks_find_their_runner_and_say_why_not():
    found, missed = b.match_picks(picks(), CAT)
    assert [(f["market_id"], f["place_market_id"], f["selection_id"]) for f in found] == [("1.10", "1.11", 7)]
    assert missed[0]["track"] == "MVR" and missed[0]["why"] == "track not mapped"


def test_a_win_and_a_place_bet_at_the_early_price_and_never_twice():
    found, _ = b.match_picks(picks(), CAT)
    ex = FakeEx()
    bt = b.Bettor(ex, DAY, live=True)
    early = datetime(2026, 12, 2, 17, 50, tzinfo=timezone.utc)              # 10 minutes out: not yet
    assert bt.step(found, early) == 0 and ex.sent == []
    now = datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)           # 90 seconds out
    assert bt.step(found, now) == 2
    assert bt.step(found, now) == 0                                         # already bet: nothing more
    assert [i["orderType"] for i in ex.sent] == ["LIMIT", "LIMIT"]
    assert all(i["limitOrder"] == {"size": b.STAKE, "price": 4.0, "persistenceType": "LAPSE"} for i in ex.sent)
    assert [i["customerOrderRef"][:6] for i in ex.sent] == ["usp-w-", "usp-p-"] and bt.staked == 2 * b.STAKE
    assert [bt.placed[r]["market_id"] for r in (b.refs(DAY, 7)["win"], b.refs(DAY, 7)["place"])] == ["1.10", "1.11"]


def test_a_restart_reads_betfairs_record_first():
    found, _ = b.match_picks(picks(), CAT)
    r = b.refs(DAY, 7)
    ex = FakeEx(record=[{"customerOrderRef": r["win"], "betId": "x"}, {"customerOrderRef": r["place"], "betId": "y"}])
    bt = b.Bettor(ex, DAY, live=True)
    bt.sync(found)
    assert bt.step(found, datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)) == 0 and ex.sent == []


def test_paper_sends_nothing():
    found, _ = b.match_picks(picks(), CAT)
    ex2 = FakeEx()
    paper = b.Bettor(ex2, DAY, live=False)
    assert paper.step(found, datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)) == 2 and ex2.sent == []


def test_a_lost_reply_with_no_record_stops_the_day():
    found, _ = b.match_picks(picks(), CAT)
    bt = b.Bettor(FakeEx(reply=None), DAY, live=True)
    t = datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)
    bt.step(found, t)
    assert bt.halted.startswith("order state unknown")
    assert bt.step(found, t) == 0


def test_the_stop_object_and_the_day_cap_hold():
    found, _ = b.match_picks(picks(), CAT)
    assert b.Bettor(FakeEx(), DAY, live=True, stopped=lambda: True).step(found, datetime.now(timezone.utc)) == 0
    bt = b.Bettor(FakeEx(), DAY, live=True, max_stake=2 * b.STAKE * len(found))
    bt.staked = 2 * b.STAKE * len(found)
    bt.step(found, datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc))
    assert bt.halted == "day stake reached" and b.STAKE == 2.0 and b.MAX_DAY_STAKE is None


def test_no_early_price_waits_then_takes_the_bsp_near_the_off_and_never_over_30_1():
    found, _ = b.match_picks(picks(), CAT)
    far = datetime(2026, 12, 2, 17, 0, tzinfo=timezone.utc)                 # an hour before the off
    near = datetime(2026, 12, 2, 17, 59, 30, tzinfo=timezone.utc)           # 30 seconds before
    ex = FakeEx(back=(4.0, 1.0))                                            # GBP1 on the best back: not enough
    bt = b.Bettor(ex, DAY, live=True)
    assert bt.step(found, far) == 0 and ex.sent == []
    assert bt.step(found, datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)) == 0   # 90 s: wait for money
    assert bt.step(found, near) == 2 and {i["orderType"] for i in ex.sent} == {"MARKET_ON_CLOSE"}
    ex2 = FakeEx(back=(40.0, 10.0))
    bt2 = b.Bettor(ex2, DAY, live=True)
    assert bt2.step(found, near) == 0 and ex2.sent == [] and bt2.staked == 0


def test_ledger_kept_across_runs_and_synced_bets_recorded():
    import json as _j
    from datetime import date as _d
    from us.bettor import STAKE, Bettor, refs
    day = _d(2026, 12, 3)
    r1, r2 = refs(day, 11)["win"], refs(day, 22)["win"]

    class Ex:
        def orders(self, mids, want):
            return [{"customerOrderRef": r1, "betId": "1", "marketId": "1.5", "selectionId": 11,
                     "priceSize": {"price": 3.0}, "placedDate": "2026-12-03T14:47:00Z"},
                    {"customerOrderRef": r2, "betId": "2", "marketId": "1.6", "selectionId": 22,
                     "priceSize": {"price": 4.0}, "placedDate": "2026-12-03T14:47:01Z"}]

    put = {}
    b = Bettor(Ex(), day, live=True, put=lambda k, v: put.__setitem__(k, v))
    b.load((_j.dumps({"ref": r1, "market_id": "1.5"}) + "\n").encode())
    b.sync([{"market_id": "1.5", "selection_id": 11}, {"market_id": "1.6", "selection_id": 22}])
    rows = [_j.loads(x) for x in list(put.values())[0].decode().splitlines()]
    assert [x["ref"] for x in rows] == [r1, r2]          # the earlier line kept, the missing bet added once
    assert rows[1]["market_id"] == "1.6" and b.staked == 2 * STAKE


def test_depth_recorded_with_the_bet():
    from trading.exchange import Quote
    q = Quote(7, back=[(4.0, 30.0), (3.9, 20.0), (3.8, 10.0), (3.7, 99.0)], lay=[(4.1, 15.0)], traded=500.0)
    d = b.depth(q, type("B", (), {"total_matched": 2500.0})())
    assert d == {"bb_price": 4.0, "bb_size": 30.0, "bl_price": 4.1, "bl_size": 15.0, "back_depth3": 60.0,
                 "lay_depth3": 15.0, "runner_matched": 500.0, "market_matched": 2500.0}


# ---- the order mode and the hardening (US review, 4 Dec 2026; us/config.py). Fixture books only ----

import json  # noqa: E402

import pytest  # noqa: E402

from us import config  # noqa: E402

T2 = datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)                # 90 seconds before the fixture's off
T1 = datetime(2026, 12, 2, 17, 59, 30, tzinfo=timezone.utc)                # 30 seconds before


class Book2:
    """A fixture exchange whose book can change between passes: back, market status, in play, runner status."""

    def __init__(self, back=(4.0, 10.0), status="OPEN", inplay=False, runner="ACTIVE", reply="SUCCESS"):
        self.back, self.status, self.inplay, self.runner, self.reply, self.sent, self.reads = back, status, inplay, runner, reply, [], 0

    def books(self, mids):
        self.reads += 1
        q = Quote(selection_id=7, status=self.runner, back=[self.back] if self.back else [])
        return {m: Book(m, self.status, self.inplay, 100.0, {7: q}) for m in mids}

    def _place(self, mid, instruction, ref):
        self.sent.append(instruction)
        return {"status": self.reply, "instructionReports": [{"status": self.reply, "betId": "b1", "sizeMatched": 0}]}

    def orders(self, mids, refs):
        return []


def _ledger(put: dict) -> list[dict]:
    return [json.loads(x) for x in list(put.values())[-1].decode().splitlines()] if put else []


def test_with_the_mode_unset_the_orders_are_todays_to_the_byte(monkeypatch):
    """US_ORDER_MODE unset: the instructions are the ones the bettor sent before this change. The two strings are the
    base branch's own output (commit 556af77) for these two books, written here as text so any drift fails, with one
    change: the LIMIT's persistence is LAPSE from 7 Dec 2026 (US review, section 5), MARKET_ON_CLOSE before."""
    monkeypatch.delenv(config.ORDER_MODE_ENV, raising=False)
    monkeypatch.delenv(config.HARDEN_ENV, raising=False)
    assert config.order_mode() == "take" and config.ORDER_MODE == "take" and config.harden(live=True) is False
    found, _ = b.match_picks(picks(), CAT)
    ex = Book2()
    bt = b.Bettor(ex, DAY, live=True)
    assert bt.mode == "take" and bt.harden is False and bt.step(found, T2) == 2
    assert json.dumps(ex.sent) == (
        '[{"selectionId": 7, "handicap": 0, "side": "BACK", "orderType": "LIMIT", "customerOrderRef": "usp-w-1202-7", '
        '"limitOrder": {"size": 2.0, "price": 4.0, "persistenceType": "LAPSE"}}, '
        '{"selectionId": 7, "handicap": 0, "side": "BACK", "orderType": "LIMIT", "customerOrderRef": "usp-p-1202-7", '
        '"limitOrder": {"size": 2.0, "price": 4.0, "persistenceType": "LAPSE"}}]')
    thin = Book2(back=(4.0, 1.0))
    bt2 = b.Bettor(thin, DAY, live=True)
    assert bt2.step(found, T2) == 0 and bt2.step(found, T1) == 2
    assert json.dumps(thin.sent) == (
        '[{"selectionId": 7, "handicap": 0, "side": "BACK", "orderType": "MARKET_ON_CLOSE", "customerOrderRef": '
        '"usp-w-1202-7", "marketOnCloseOrder": {"liability": 2.0}}, '
        '{"selectionId": 7, "handicap": 0, "side": "BACK", "orderType": "MARKET_ON_CLOSE", "customerOrderRef": '
        '"usp-p-1202-7", "marketOnCloseOrder": {"liability": 2.0}}]')


def test_the_mode_is_read_from_the_environment_and_a_mistyped_one_is_an_error():
    assert config.order_mode({}) == "take" and config.order_mode({"US_ORDER_MODE": ""}) == "take"
    assert config.order_mode({"US_ORDER_MODE": " SP "}) == "sp" and config.order_mode({"US_ORDER_MODE": "take"}) == "take"
    with pytest.raises(ValueError):
        config.order_mode({"US_ORDER_MODE": "bsp"})
    with pytest.raises(ValueError):
        b.Bettor(Book2(), DAY, live=False, mode="limit_on_close")
    # the hardening: on for paper, off for live orders, unless said
    assert config.harden(False, {}) is True and config.harden(True, {}) is False
    assert config.harden(True, {"US_BETTOR_HARDEN": "yes"}) is True and config.harden(False, {"US_BETTOR_HARDEN": "no"}) is False
    with pytest.raises(ValueError):
        config.harden(True, {"US_BETTOR_HARDEN": "on"})
    assert config.COMMISSION_US == 0.02                         # the account's rate, confirmed 10 Dec 2026 (run 48525682868)


def test_sp_mode_sends_one_back_at_the_bsp_and_never_a_limit_on_close():
    """The sp instruction's shape: the stake at the BSP. Not LIMIT_ON_CLOSE at 31.0 - a back's limit on close is its
    lowest price (us/bettor.py sp_instruction), so that order would bet only horses at 31.0 or longer."""
    found, _ = b.match_picks(picks(), CAT)
    ex = Book2(back=(4.0, 1.0))                                 # GBP1 on the best back: the take mode would wait
    bt = b.Bettor(ex, DAY, live=True, mode="sp")
    assert bt.step(found, datetime(2026, 12, 2, 17, 50, tzinfo=timezone.utc)) == 0 and ex.sent == []   # 10 minutes out
    assert bt.step(found, T2) == 2 and bt.step(found, T2) == 0 and bt.staked == 2 * b.STAKE
    assert ex.sent == [{"selectionId": 7, "handicap": 0, "side": "BACK", "orderType": "MARKET_ON_CLOSE",
                        "customerOrderRef": ref, "marketOnCloseOrder": {"liability": b.STAKE}}
                       for ref in (b.refs(DAY, 7)["win"], b.refs(DAY, 7)["place"])]
    assert not any(i["orderType"] == "LIMIT_ON_CLOSE" or "limitOnCloseOrder" in i or "limitOrder" in i for i in ex.sent)
    assert b.sp_instruction(7, "r") == b.bsp_instruction(7, "r")


def test_sp_mode_holds_the_30_1_cap_on_the_best_back_and_on_an_empty_book():
    found, _ = b.match_picks(picks(), CAT)
    put = {}
    over = Book2(back=(32.0, 1.0))                              # over 30-1, whatever money is on it: no bet
    bt = b.Bettor(over, DAY, live=True, mode="sp", put=lambda k, v: put.__setitem__(k, v))
    assert bt.step(found, T2) == 0 and over.sent == [] and bt.staked == 0
    over.back = (4.0, 50.0)                                     # and not asked again when the price comes in
    assert bt.step(found, T1) == 0 and over.sent == []
    assert [x["status"] for x in _ledger(put)] == ["SKIPPED: best back 32.0 over 30-1"] * 2
    # the empty-book path: no back price at 2 minutes waits; none by 1 minute out is not bet, because no order can
    # carry the cap and there is no price to hold it against
    put2 = {}
    empty = Book2(back=None)
    bt2 = b.Bettor(empty, DAY, live=True, mode="sp", put=lambda k, v: put2.__setitem__(k, v))
    assert bt2.step(found, T2) == 0 and empty.sent == [] and not bt2.placed
    assert bt2.step(found, T1) == 0 and empty.sent == [] and bt2.staked == 0
    assert [x["status"] for x in _ledger(put2)] == ["SKIPPED: no back price to hold the 30-1 cap against"] * 2
    assert bt2.step(found, T1) == 0 and len(_ledger(put2)) == 2
    # a price that appears inside the wait is used
    late = Book2(back=None)
    bt3 = b.Bettor(late, DAY, live=True, mode="sp")
    assert bt3.step(found, T2) == 0
    late.back = (6.0, 2.0)
    assert bt3.step(found, T1) == 2 and {i["orderType"] for i in late.sent} == {"MARKET_ON_CLOSE"}


def test_take_mode_on_an_empty_book_is_as_it_was_and_the_cap_does_not_bind_there():
    """The review's item 2, confirmed and left alone in the default mode (no live change without the owner): with no
    back price at all the take mode sends a BSP order one minute out, and nothing limits that BSP."""
    found, _ = b.match_picks(picks(), CAT)
    ex = Book2(back=None)
    bt = b.Bettor(ex, DAY, live=True, mode="take")
    assert bt.step(found, T2) == 0 and bt.step(found, T1) == 2
    assert [i["orderType"] for i in ex.sent] == ["MARKET_ON_CLOSE"] * 2 and all("limitOnCloseOrder" not in i for i in ex.sent)


@pytest.mark.parametrize("mode", ["take", "sp"])
def test_the_best_back_at_the_decision_is_logged_beside_every_pick(mode):
    found, _ = b.match_picks(picks(), CAT)
    put = {}
    ex = Book2(back=(4.0, 1.5))                                 # thin at 2 minutes
    bt = b.Bettor(ex, DAY, live=False, mode=mode, put=lambda k, v: put.__setitem__(k, v))
    bt.step(found, T2)
    ex.back = (4.4, 12.0)
    bt.step(found, T1)
    rows = _ledger(put)
    assert len(rows) == 2 and {x["status"] for x in rows} == {"PAPER"} and {x["order_mode"] for x in rows} == {mode}
    for x in rows:                                               # the book first seen inside 2 minutes, always
        assert (x["t2_bb_price"], x["t2_bb_size"], x["t2_time_utc"], x["t2_mins_to_off"]) == (4.0, 1.5, "2026-12-02T17:58:30Z", 1.5)
    if mode == "sp":                                             # bet on the first price: decided at 2 minutes
        assert [(x["decision_bb_price"], x["decision_bb_size"], x["price"], x["take_would"]) for x in rows] == \
            [(4.0, 1.5, None, "wait, then the BSP")] * 2
    else:                                                        # waited for STAKE on the best back: decided at 1 minute
        assert [(x["decision_bb_price"], x["decision_bb_size"], x["price"]) for x in rows] == [(4.4, 12.0, 4.4)] * 2
    skip = {}
    bt2 = b.Bettor(Book2(back=(40.0, 9.0)), DAY, live=False, mode=mode, put=lambda k, v: skip.__setitem__(k, v))
    bt2.step(found, T2)
    assert [(x["decision_bb_price"], x["decision_bb_size"], x["horse"], x["market_id"]) for x in _ledger(skip)] == \
        [(40.0, 9.0, "Fixture Ho", "1.10"), (40.0, 9.0, "Fixture Ho", "1.11")]


def test_a_restart_after_a_skip_or_a_refusal_does_not_decide_again_when_hardened():
    found, _ = b.match_picks(picks(), CAT)
    put = {}
    ex = Book2(back=(40.0, 10.0))
    first = b.Bettor(ex, DAY, live=True, harden=True, put=lambda k, v: put.__setitem__(k, v))
    assert first.step(found, T2) == 0                            # both bets skipped over 30-1
    raw = list(put.values())[-1]
    again = Book2(back=(4.0, 10.0))                              # the restart finds the price inside the cap
    bt = b.Bettor(again, DAY, live=True, harden=True, put=lambda k, v: put.__setitem__(k, v))
    bt.load(raw)
    bt.sync(found)
    assert bt.step(found, T1) == 0 and again.sent == [] and bt.staked == 0
    assert list(put.values())[-1] == raw                         # and nothing more in the ledger
    # a refused bet (FAILURE) stands too
    put2 = {}
    no = Book2(reply="FAILURE")
    f1 = b.Bettor(no, DAY, live=True, harden=True, put=lambda k, v: put2.__setitem__(k, v))
    f1.step(found, T2)
    assert len(no.sent) == 2
    ok = Book2()
    f2 = b.Bettor(ok, DAY, live=True, harden=True)
    f2.load(list(put2.values())[-1])
    assert f2.step(found, T1) == 0 and ok.sent == []
    # not hardened (the live default): as before this change, the restart decides again - the review's item 3
    old = Book2(back=(4.0, 10.0))
    bt0 = b.Bettor(old, DAY, live=True, harden=False)
    bt0.load(raw)
    assert bt0.step(found, T1) == 2 and len(old.sent) == 2


def test_a_paper_restart_does_not_log_its_bets_again():
    found, _ = b.match_picks(picks(), CAT)
    put = {}
    p1 = b.Bettor(Book2(), DAY, live=False, harden=True, put=lambda k, v: put.__setitem__(k, v))
    assert p1.step(found, T2) == 2
    raw = list(put.values())[-1]
    p2 = b.Bettor(Book2(), DAY, live=False, harden=True, put=lambda k, v: put.__setitem__(k, v))
    p2.load(raw)
    assert p2.staked == 2 * b.STAKE and p2.step(found, T1) == 0 and list(put.values())[-1] == raw
    assert list(put) == [f"us/bets/{DAY:%Y-%m-%d}_paper.jsonl"]
    p3 = b.Bettor(Book2(), DAY, live=False, harden=False, put=lambda k, v: put.__setitem__(k, v))   # as it was: logged twice
    p3.load(raw)
    assert p3.step(found, T1) == 2 and len(_ledger(put)) == 4


LATE_EV = {"id": "e2", "venue": "Mountaineer Park", "name": "Mountaineer Park (US) 2nd Dec"}
LATE = {"marketId": "1.20", "marketName": "R1 6f Mdn", "marketStartTime": "2026-12-03T00:10:00.000Z", "event": LATE_EV,
        "description": {"marketType": "WIN"},
        "runners": [{"selectionId": 21, "runnerName": "Late Listed", "metadata": {"CLOTH_NUMBER": "2"}}]}


def test_a_market_listed_later_is_matched_on_the_next_catalogue_read():
    pk = pd.DataFrame([{"track": "PRX", "race": 3, "program": "5", "horse": "Fixture Ho", "lines": "entry1"},
                       {"track": "MNR", "race": 1, "program": "2", "horse": "Late Listed", "lines": "entry2"},
                       {"track": "MVR", "race": 1, "program": "2", "horse": "Nowhere", "lines": "entry1"}])
    found, missed = b.match_picks(pk, CAT)
    assert len(found) == 1 and sorted(m["why"] for m in missed) == ["0 WIN markets for the race", "track not mapped"]
    found[0]["_depth"] = {"bb_price": 4.0}                       # what the bettor wrote on the pick is kept
    moved = [dict(m, marketStartTime="2026-12-02T18:07:00.000Z") for m in CAT]      # the post time moved 7 minutes
    out, missed2, added = b.refresh(found, pk, moved + [LATE])
    assert out is found and [p["market_id"] for p in out] == ["1.10", "1.20"] and [p["selection_id"] for p in added] == [21]
    assert out[0]["off"] == "2026-12-02T18:07:00.000Z" and out[0]["_depth"] == {"bb_price": 4.0}
    assert [m["why"] for m in missed2] == ["track not mapped"]
    assert b.refresh(out, pk, moved + [LATE])[2] == []           # read again: nothing added twice


def test_the_loop_ends_only_when_every_market_is_off_or_decided_when_hardened():
    pk = picks()
    found, missed = b.match_picks(pk, CAT)
    after = datetime(2026, 12, 2, 18, 3, tzinfo=timezone.utc)   # 3 minutes after the scheduled off: the race is late
    sus = Book2(status="SUSPENDED")                              # no decision could be made: the book is suspended
    bt = b.Bettor(sus, DAY, live=True, harden=True)
    assert bt.step(found, after) == 0 and not b.loop_done(bt, found, missed, after)
    old = b.Bettor(Book2(status="SUSPENDED"), DAY, live=True, harden=False)
    old.step(found, after)
    assert b.loop_done(old, found, missed, after)                # as it was: the loop ends with the race not yet run
    sus.status = "OPEN"                                          # the late race opens again: bet, and then done
    assert bt.step(found, after) == 2 and b.loop_done(bt, found, missed, after)
    # in play or closed with no bet on: over, and not read again
    off = Book2(inplay=True)
    b2 = b.Bettor(off, DAY, live=True, harden=True)
    assert b2.step(found, after) == 0 and b.loop_done(b2, found, missed, after) and off.sent == []
    reads = off.reads
    assert b2.step(found, after) == 0 and off.reads == reads
    # a scratched horse is over too; a pick whose race Betfair has not listed yet holds the loop
    out = Book2(runner="REMOVED")
    b3 = b.Bettor(out, DAY, live=True, harden=True)
    b3.step(found, T2)
    assert b.loop_done(b3, found, missed, T2)
    assert not b.loop_done(b3, found, [{"why": "0 WIN markets for the race"}], T2)


def test_a_place_market_listed_after_the_win_bet_is_still_bet_and_the_ceiling_follows_it():
    # main()'s hardened loop, by its parts: the ceiling is set from the matches after every catalogue read
    win_only = [m for m in CAT if m["description"]["marketType"] == "WIN"]
    found, _ = b.match_picks(picks(), win_only)
    assert found[0]["place_market_id"] is None and b.day_ceiling(found) == b.STAKE
    ex = Book2()
    bt = b.Bettor(ex, DAY, live=True, harden=True, max_stake=b.day_ceiling(found))
    assert bt.step(found, T2) == 1 and bt.staked == b.STAKE      # the WIN bet is on, the ceiling is used up
    found, _, added = b.refresh(found, picks(), CAT)             # the PLACE market is listed now: a bet, not a pick
    assert added == [] and found[0]["place_market_id"] == "1.11"
    bt.max_stake = b.day_ceiling(found, bt)
    assert bt.max_stake == 2 * b.STAKE
    assert bt.step(found, T1) == 1 and not bt.halted and len(ex.sent) == 2
    assert [i["customerOrderRef"][:5] for i in ex.sent] == ["usp-w", "usp-p"]
    # left at the old ceiling (what the loop did when no pick was added), the day halted one bet short
    f0, _ = b.match_picks(picks(), win_only)
    ex0 = Book2()
    b0 = b.Bettor(ex0, DAY, live=True, harden=True, max_stake=b.day_ceiling(f0))
    b0.step(f0, T2)
    b.refresh(f0, picks(), CAT)
    assert b0.step(f0, T1) == 1 and b0.halted == "day stake reached" and len(ex0.sent) == 1


def test_stake_restored_for_a_pick_no_longer_in_the_picks_file_does_not_use_up_the_ceiling():
    found, _ = b.match_picks(picks(), CAT)
    gone = {"ref": b.refs(DAY, 99)["win"], "kind": "win", "status": "PAPER", "stake": b.STAKE, "market_id": "1.99",
            "selection_id": 99}                                  # an earlier run's bet on a pick since dropped
    kept = {"ref": b.refs(DAY, 7)["win"], "kind": "win", "status": "PAPER", "stake": b.STAKE, "market_id": "1.10",
            "selection_id": 7}
    raw = "\n".join(json.dumps(x) for x in (gone, kept)).encode()
    ex = Book2()
    bt = b.Bettor(ex, DAY, live=False, harden=True, max_stake=b.day_ceiling(found))
    bt.load(raw)
    assert bt.staked == 2 * b.STAKE and b.day_ceiling(found) == 2 * b.STAKE
    bt.max_stake = b.day_ceiling(found, bt)                      # today's two bets plus the dropped pick's stake
    assert bt.max_stake == 3 * b.STAKE
    assert bt.step(found, T2) == 1 and not bt.halted and bt.staked == 3 * b.STAKE     # the PLACE bet it lacked
    # counted against the matches alone, the day would have halted with the PLACE bet not made
    b0 = b.Bettor(Book2(), DAY, live=False, harden=True, max_stake=b.day_ceiling(found))
    b0.load(raw)
    assert b0.step(found, T2) == 1 and b0.halted == "day stake reached" and b0.staked == 2 * b.STAKE
    # not hardened: nothing is restored, the ceiling is the matches' as it always was
    old = b.Bettor(Book2(), DAY, live=False, harden=False)
    old.load(raw)
    assert old.restored == {} and b.day_ceiling(found, old) == b.day_ceiling(found) == 2 * b.STAKE


def test_the_paired_read_takes_only_rows_where_the_take_price_was_seen():
    ok = {"status": "PAPER", "decision_bb_price": 4.0}
    assert b.take_observed({**ok, "order_mode": "take", "price": 4.0})                       # a LIMIT at the best back
    assert not b.take_observed({**ok, "order_mode": "take", "price": None})                  # went to the BSP
    assert b.take_observed({**ok, "order_mode": "sp", "take_would": "limit at the best back"})
    assert not b.take_observed({**ok, "order_mode": "sp", "take_would": "wait, then the BSP"})
    assert not b.take_observed({"status": "SKIPPED: best back 40.0 over 30-1", "order_mode": "take", "decision_bb_price": 40.0})
    assert not b.take_observed({"status": "SUCCESS", "price": 4.0})                           # a line from before this change
    # the reviewer's book: thin at 2 minutes, GBP12 at 4.4 a minute later. Take bets 4.4; sp never saw that price
    found, _ = b.match_picks(picks(), CAT)
    for mode, want in (("take", True), ("sp", False)):
        put = {}
        ex = Book2(back=(4.0, 1.5))
        bt = b.Bettor(ex, DAY, live=False, mode=mode, put=lambda k, v: put.__setitem__(k, v))
        bt.step(found, T2)
        ex.back = (4.4, 12.0)
        bt.step(found, T1)
        assert [r["take_observed"] for r in b.decision_rows([], _ledger(put), {}, {})] == [want, want]


def test_the_decisions_file_holds_both_prices_for_a_pick():
    live = [{"kind": "win", "ref": "usp-w-1202-7", "market_id": "1.10", "selection_id": 7, "status": "SUCCESS", "stake": 5.0,
             "price": 4.0, "order_mode": "take", "decision_bb_price": 4.0, "decision_bb_size": 10.0, "t2_bb_price": 4.0},
            {"ref": "x", "kind": "win", "status": "SKIPPED: old line with no market"}]
    paper = [{"kind": "win", "ref": "usp-w-1202-8", "market_id": "1.10", "selection_id": 8, "status": "PAPER",
              "order_mode": "sp", "decision_bb_price": 6.0, "decision_bb_size": 2.0, "take_would": "wait, then the BSP"}]
    rows = b.decision_rows(live, paper, {("1.10", 7): 4.4}, {"usp-w-1202-7": {"priceMatched": 4.0, "profit": -5.0}})
    assert [(r["ledger"], r["ref"], r["decision_bb_price"], r["bsp"], r["price_matched"], r["profit"]) for r in rows] == \
        [("live", "usp-w-1202-7", 4.0, 4.4, 4.0, -5.0), ("paper", "usp-w-1202-8", 6.0, None, None, None)]
    assert rows[1]["take_would"] == "wait, then the BSP" and rows[1]["order_mode"] == "sp"
    assert [r["take_observed"] for r in rows] == [True, False]


def test_a_later_picks_file_only_adds_picks():
    old = pd.DataFrame({"track": ["PRX"], "race": [1], "program": ["3"], "horse": ["A"]})
    assert b.merge_picks(old, None) is None and b.merge_picks(old, old.copy()) is None
    new = pd.DataFrame({"track": ["PRX", "BEL"], "race": [1, 2], "program": ["3", "5"], "horse": ["changed", "B"]})
    got = b.merge_picks(old, new)
    assert list(got["track"]) == ["PRX", "BEL"] and got.loc[0, "horse"] == "A"      # the held pick is not changed


def test_with_no_picks_the_bettor_waits_for_a_late_file(monkeypatch, capsys):
    import us.bettor as m
    calls = []
    monkeypatch.setattr(m, "load_picks", lambda day, path=None, store=None: calls.append(1) or None)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setattr(m, "PICKS_RETRY_SECONDS", 3600 * 6)       # one wait fits before a 04:30 stop at most
    import inspect
    src = inspect.getsource(m.main)
    assert "while picks is None and" in src and "PICKS_RETRY_SECONDS" in src


# ---- PR A (US review, 7 Dec 2026, sections 5, 6 row 1 and 8): the cap on three prices, LAPSE, the defects.
# Fixture books and fixture SP projections only; no figure here is data ----

def test_cap_ok_refuses_when_the_best_back_or_the_near_sp_is_over_31():
    assert b.cap_ok(4.0, 4.2) == (True, "")
    assert b.cap_ok(31.0, 31.0) == (True, "")                       # 30-1 itself is inside the cap
    assert b.cap_ok(32.0, 4.0) == (False, "best back 32.0 over 30-1")
    assert b.cap_ok(4.0, 31.5) == (False, "near SP 31.5 over 30-1")
    # a projection Betfair does not give (None, "NaN", "Infinity") is not known and does not refuse by itself
    assert b.cap_ok(4.0, None)[0] and b.cap_ok(4.0, "NaN")[0] and b.cap_ok(4.0, "Infinity")[0] and b.cap_ok(None, None)[0]
    assert b.MAX_EARLY_PRICE == 31.0


@pytest.mark.parametrize("mode", ["take", "sp"])
@pytest.mark.parametrize("spn,spf,why", [(35.0, 6.0, "near SP 35.0 over 30-1"), (33.0, 90.0, "near SP 33.0 over 30-1")])
def test_no_order_is_sent_when_the_near_sp_is_over_31(mode, spn, spf, why):
    found, _ = b.match_picks(picks(), CAT)
    put, asked = {}, []
    ex = Book2(back=(4.0, 10.0))                                 # the best back is inside the cap
    reader = lambda mids: asked.append(list(mids)) or {m: {7: (spn, spf)} for m in mids}   # noqa: E731
    bt = b.Bettor(ex, DAY, live=True, mode=mode, put=lambda k, v: put.__setitem__(k, v), sp_reader=reader)
    assert bt.step(found, datetime(2026, 12, 2, 17, 50, tzinfo=timezone.utc)) == 0 and asked == []   # 10 min: not read
    assert bt.step(found, T2) == 0 and ex.sent == [] and bt.staked == 0
    assert asked == [["1.10", "1.11"]]
    rows = _ledger(put)
    assert [x["status"] for x in rows] == [f"SKIPPED: {why}"] * 2
    assert {(x["decision_spn"], x["decision_spf"]) for x in rows} == {(spn, spf)}
    assert bt.step(found, T1) == 0 and ex.sent == []             # not asked again


@pytest.mark.parametrize("mode", ["take", "sp"])
def test_a_far_sp_over_31_no_longer_stops_a_bet_and_is_still_logged(mode):
    """The owner, 24 Dec 2026: "Drop far SP"."""
    found, _ = b.match_picks(picks(), CAT)
    put = {}
    bt = b.Bettor(Book2(back=(4.0, 10.0)), DAY, live=True, mode=mode, put=lambda k, v: put.__setitem__(k, v),
                  sp_reader=lambda mids: {m: {7: (4.1, 120.9)} for m in mids})
    assert bt.step(found, T2) == 2 and bt.unbet(found) == []
    assert {(x["decision_spn"], x["decision_spf"]) for x in _ledger(put)} == {(4.1, 120.9)}


def test_inside_the_cap_the_bet_goes_on_with_the_sp_logged():
    found, _ = b.match_picks(picks(), CAT)
    put = {}
    ex = Book2(back=(4.0, 10.0))
    bt = b.Bettor(ex, DAY, live=False, put=lambda k, v: put.__setitem__(k, v),
                  sp_reader=lambda mids: {m: {7: (4.1, 3.8)} for m in mids})
    assert bt.step(found, T2) == 2
    assert {(x["decision_spn"], x["decision_spf"]) for x in _ledger(put)} == {(4.1, 3.8)}


def test_the_sp_projection_is_read_through_the_read_only_client_and_a_failure_is_not_fatal():
    class Data:
        def __init__(self, fail=False):
            self.fail, self.calls = fail, []

        def _read(self, method, params):
            self.calls.append((method, params))
            if self.fail:
                raise RuntimeError("fixture refusal")
            return [{"marketId": m, "runners": [{"selectionId": 7, "sp": {"nearPrice": 5.5, "farPrice": "Infinity"}}]}
                    for m in params["marketIds"]]

    ex = type("Ex", (), {"data": Data()})()
    assert b.sp_projection(ex, ["1.10"]) == {"1.10": {7: (5.5, None)}}
    assert ex.data.calls == [("listMarketBook", {"marketIds": ["1.10"], "priceProjection": {"priceData": ["SP_AVAILABLE"]}})]
    assert b.sp_projection(type("Ex", (), {"data": Data(fail=True)})(), ["1.10"]) == {}
    assert b.sp_projection(object(), ["1.10"]) == {}             # no read-only client (a fixture): nothing read


def test_limit_orders_lapse_at_the_turn():
    i = b.early_instruction(7, 4.0, "usp-w-1202-7")
    assert i["orderType"] == "LIMIT" and i["limitOrder"]["persistenceType"] == "LAPSE" == b.LIMIT_PERSISTENCE
    # the BSP orders are untouched: MARKET_ON_CLOSE carries no persistence
    assert "persistenceType" not in json.dumps(b.bsp_instruction(7, "r")) and b.sp_instruction(7, "r") == b.bsp_instruction(7, "r")


def test_the_sync_records_the_size_betfair_holds_not_the_stake_constant():
    day = date(2026, 12, 4)
    r1, r2, r3 = refs = [b.refs(day, s)["win"] for s in (11, 22, 33)]

    class Ex:
        def orders(self, mids, want):                            # fixture orders: GBP5 LIMIT, GBP5 MOC, no size given
            return [{"customerOrderRef": r1, "betId": "1", "marketId": "1.5", "selectionId": 11, "orderType": "LIMIT",
                     "priceSize": {"price": 3.0, "size": 5.0}},
                    {"customerOrderRef": r2, "betId": "2", "marketId": "1.6", "selectionId": 22,
                     "orderType": "MARKET_ON_CLOSE", "priceSize": {"price": 0.0, "size": 0.0}, "bspLiability": 5.0},
                    {"customerOrderRef": r3, "betId": "3", "marketId": "1.7", "selectionId": 33, "orderType": "LIMIT"}]

    put = {}
    bt = b.Bettor(Ex(), day, live=True, put=lambda k, v: put.__setitem__(k, v))
    bt.sync([{"market_id": m, "selection_id": s} for m, s in (("1.5", 11), ("1.6", 22), ("1.7", 33))])
    rows = _ledger(put)
    assert [x["stake"] for x in rows] == [5.0, 5.0, b.STAKE] and bt.staked == 10.0 + b.STAKE
    assert [x["price"] for x in rows] == [3.0, None, None] and rows[1]["order_type"] == "MARKET_ON_CLOSE"
    assert [x["ref"] for x in rows] == refs


def test_step_has_one_return_and_the_refs_docstring_names_the_real_prefixes():
    import ast
    import inspect
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(b.Bettor.step)))
    body = tree.body[0].body
    assert isinstance(body[-1], ast.Return) and not isinstance(body[-2], ast.Return)
    assert "usp-w-" in b.refs.__doc__ and "usp-p-" in b.refs.__doc__ and "BSP and PLACE at the BSP" not in b.refs.__doc__
    assert "usp-e-" not in b.__doc__ and "usp-s-" not in b.__doc__
    assert b.refs(DAY, 7) == {"win": "usp-w-1202-7", "place": "usp-p-1202-7"}


def test_the_orders_read_is_tried_again_after_a_betfair_500():
    """12 Dec 2026: one 500 ANGX-0006 on listCurrentOrders at start-up stopped the bettor for the night."""
    class Flaky(FakeEx):
        def __init__(self, fails):
            super().__init__()
            self.fails, self.calls = fails, 0

        def orders(self, mids, refs):
            self.calls += 1
            if self.calls <= self.fails:
                raise RuntimeError("500 Server Error: ANGX-0006")
            return []

    waits = []
    ex = Flaky(2)
    bt = b.Bettor(ex, DAY, live=True)
    bt.sleep = waits.append
    bt.sync([{"market_id": "1.5", "selection_id": 11}])
    assert ex.calls == 3 and waits == list(b.SYNC_WAITS[:2]) and not bt.placed

    ex = Flaky(len(b.SYNC_WAITS) + 1)                       # Betfair down on every try: raised, nothing bet
    bt = b.Bettor(ex, DAY, live=True)
    bt.sleep = lambda s: None
    with pytest.raises(RuntimeError):
        bt.sync([{"market_id": "1.5", "selection_id": 11}])
    assert ex.calls == len(b.SYNC_WAITS) + 1 and not bt.placed


def test_the_start_up_read_goes_in_batches_and_counts_each_order_once():
    """12, 18 and 19 Dec 2026: one listCurrentOrders read of 164+ picks (328+ references) failed with ANGX-0006 and
    the bettor bet nothing. FIXTURE picks and orders, not real data."""
    from datetime import date as _d
    day = _d(2026, 12, 19)
    picks = [{"market_id": f"1.{i // 3}", "place_market_id": f"2.{i // 3}", "selection_id": 1000 + i} for i in range(170)]
    first = b.refs(day, 1000)["win"]

    class Ex:
        def __init__(self):
            self.sizes = []

        def orders(self, mids, want):
            assert len(want) <= 2 * b.SYNC_BATCH and len(mids) <= 2 * b.SYNC_BATCH
            self.sizes.append(len(want))
            return [{"customerOrderRef": first, "betId": "1", "marketId": "1.0", "selectionId": 1000,
                     "orderType": "LIMIT", "priceSize": {"price": 3.0, "size": 2.0}}]   # returned by every read

    ex = Ex()
    bt = b.Bettor(ex=ex, live=True, day=day)
    bt.sync(picks)
    assert sum(ex.sizes) == 2 * len(picks) and len(ex.sizes) == -(-len(picks) // b.SYNC_BATCH)
    assert list(bt.placed) == [first] and bt.staked == 2.0


def test_every_matched_pick_left_unbet_says_why():
    """24 Dec 2026: 31 of 71 matched picks went unbet on 23 Dec with no reason in the log."""
    found, _ = b.match_picks(picks(), CAT)
    near = datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)
    early = datetime(2026, 12, 2, 17, 50, tzinfo=timezone.utc)
    late = datetime(2026, 12, 2, 18, 5, tzinfo=timezone.utc)

    def left(books, *times, ex=None):
        ex = ex or FakeEx()
        if books is not None:
            ex.books = lambda mids: books
        bt = b.Bettor(ex, DAY, live=True)
        for t in times:
            bt.step(found, t)
        return bt.unbet(found)
    q = Quote(selection_id=7, back=[(4.0, 10.0)])
    out = Quote(selection_id=7, back=[(4.0, 10.0)])
    out.status = "REMOVED"
    assert left(None, near) == []                                                    # bet: nothing to say
    assert left(None, early)[0]["why"] == "never seen inside 2 minutes of the off"
    assert left({}, near)[0]["why"] == "no book returned"
    assert left({"1.10": Book("1.10", "SUSPENDED", False, 0.0, {7: q})}, near)[0]["why"] == "market SUSPENDED"
    assert left({"1.10": Book("1.10", "OPEN", False, 0.0, {7: out})}, near)[0]["why"] == "horse REMOVED"
    assert left({"1.10": Book("1.10", "OPEN", False, 0.0, {})}, near)[0]["why"] == "horse not in the book"
    x = left(None, near, ex=FakeEx(back=(40.0, 10.0)))[0]
    assert x["why"] == "SKIPPED: best back 40.0 over 30-1" and x["track"] == "PRX"
    assert b.Bettor(FakeEx(), DAY, live=True).unbet(found)[0]["why"] == "no pass read its market"


def test_what_was_seen_near_the_off_is_not_hidden_by_a_later_pass():
    found, _ = b.match_picks(picks(), CAT)
    ex, bt = FakeEx(), None
    q = Quote(selection_id=7, back=[(4.0, 10.0)])
    bt = b.Bettor(ex, DAY, live=True)
    ex.books = lambda mids: {"1.10": Book("1.10", "SUSPENDED", False, 0.0, {7: q})}
    bt.step(found, datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc))
    ex.books = lambda mids: {"1.10": Book("1.10", "CLOSED", False, 0.0, {7: q})}
    bt.step(found, datetime(2026, 12, 2, 18, 30, tzinfo=timezone.utc))
    assert bt.unbet(found)[0]["why"] == "market SUSPENDED" and ex.sent == []

"""us/bettor.py: the US picks bettor. GBP5 a bet, two bets a pick, never twice, stops when it cannot tell.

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
    assert all(i["limitOrder"] == {"size": b.STAKE, "price": 4.0, "persistenceType": "MARKET_ON_CLOSE"} for i in ex.sent)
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
    assert bt.halted == "day stake reached" and b.STAKE == 5.0 and b.MAX_DAY_STAKE is None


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
    from us.bettor import Bettor, refs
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
    assert rows[1]["market_id"] == "1.6" and b.staked == 10.0


def test_depth_recorded_with_the_bet():
    from trading.exchange import Quote
    q = Quote(7, back=[(4.0, 30.0), (3.9, 20.0), (3.8, 10.0), (3.7, 99.0)], lay=[(4.1, 15.0)], traded=500.0)
    d = b.depth(q, type("B", (), {"total_matched": 2500.0})())
    assert d == {"bb_price": 4.0, "bb_size": 30.0, "bl_price": 4.1, "bl_size": 15.0, "back_depth3": 60.0,
                 "lay_depth3": 15.0, "runner_matched": 500.0, "market_matched": 2500.0}

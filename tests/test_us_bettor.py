"""us/bettor.py: the US picks bettor. GBP5 a bet, two bets a pick, never twice, stops when it cannot tell.

Format fixtures only (markets, runners and prices written for the code); no figure here is data."""
from datetime import date, datetime, timezone

import pandas as pd

from trading.exchange import Book, Quote
from us import bettor as b

DAY = date(2026, 12, 2)
CAT = [{"marketId": "1.10", "marketName": "R3 1m Clm", "marketStartTime": "2026-12-02T18:00:00.000Z",
        "event": {"venue": "Philadelphia", "name": "Philadelphia (US) 2nd Dec"},
        "runners": [{"selectionId": 7, "runnerName": "Fixture Horse", "metadata": {"CLOTH_NUMBER": "5"}},
                    {"selectionId": 8, "runnerName": "Other Horse", "metadata": {"CLOTH_NUMBER": "6"}}]}]


def picks():
    return pd.DataFrame([{"track": "PRX", "race": 3, "program": "5", "horse": "Fixture Ho", "lines": "entry1"},
                         {"track": "MVR", "race": 1, "program": "2", "horse": "Nowhere", "lines": "entry1"}])


class FakeEx:
    def __init__(self, back=(4.0, 10.0), reply="SUCCESS", record=()):
        self.back, self.reply, self.record, self.sent = back, reply, list(record), []

    def books(self, mids):
        q = Quote(selection_id=7, back=[self.back] if self.back else [])
        return {"1.10": Book("1.10", "OPEN", False, 100.0, {7: q})}

    def _place(self, mid, instruction, ref):
        self.sent.append(instruction)
        if self.reply is None:
            return None
        return {"status": self.reply, "instructionReports": [{"status": self.reply, "betId": "b1", "sizeMatched": 0}]}

    def orders(self, mids, refs):
        return [o for o in self.record if o["customerOrderRef"] in refs]


def test_picks_find_their_runner_and_say_why_not():
    found, missed = b.match_picks(picks(), CAT)
    assert [(f["market_id"], f["selection_id"]) for f in found] == [("1.10", 7)]
    assert missed[0]["track"] == "MVR" and missed[0]["why"] == "track not mapped"


def test_two_bets_of_two_pounds_a_pick_and_never_twice():
    found, _ = b.match_picks(picks(), CAT)
    ex = FakeEx()
    bt = b.Bettor(ex, DAY, live=True)
    assert bt.step(found, datetime.now(timezone.utc)) == 2
    assert bt.step(found, datetime.now(timezone.utc)) == 0                     # already bet: nothing more
    kinds = {i["orderType"]: i for i in ex.sent}
    assert kinds["MARKET_ON_CLOSE"]["marketOnCloseOrder"] == {"liability": b.STAKE}
    assert kinds["LIMIT"]["limitOrder"] == {"size": b.STAKE, "price": 4.0, "persistenceType": "MARKET_ON_CLOSE"}
    assert all(i["customerOrderRef"].startswith("usp-") for i in ex.sent) and bt.staked == 2 * b.STAKE


def test_a_restart_reads_betfairs_record_first():
    found, _ = b.match_picks(picks(), CAT)
    r = b.refs(DAY, 7)
    ex = FakeEx(record=[{"customerOrderRef": r["bsp"], "betId": "x"}, {"customerOrderRef": r["early"], "betId": "y"}])
    bt = b.Bettor(ex, DAY, live=True)
    bt.sync(found)
    assert bt.step(found, datetime.now(timezone.utc)) == 0 and ex.sent == []


def test_no_early_back_over_30_1_and_paper_sends_nothing():
    found, _ = b.match_picks(picks(), CAT)
    ex = FakeEx(back=(40.0, 10.0))
    bt = b.Bettor(ex, DAY, live=True)
    bt.step(found, datetime.now(timezone.utc))
    assert [i["orderType"] for i in ex.sent] == ["MARKET_ON_CLOSE"]
    ex2 = FakeEx()
    paper = b.Bettor(ex2, DAY, live=False)
    assert paper.step(found, datetime.now(timezone.utc)) == 2 and ex2.sent == []


def test_a_lost_reply_with_no_record_stops_the_day():
    found, _ = b.match_picks(picks(), CAT)
    bt = b.Bettor(FakeEx(reply=None), DAY, live=True)
    bt.step(found, datetime.now(timezone.utc))
    assert bt.halted.startswith("order state unknown")
    assert bt.step(found, datetime.now(timezone.utc)) == 0


def test_the_stop_object_and_the_day_cap_hold():
    found, _ = b.match_picks(picks(), CAT)
    assert b.Bettor(FakeEx(), DAY, live=True, stopped=lambda: True).step(found, datetime.now(timezone.utc)) == 0
    bt = b.Bettor(FakeEx(), DAY, live=True, max_stake=2 * b.STAKE * len(found))
    bt.staked = 2 * b.STAKE * len(found)
    bt.step(found, datetime.now(timezone.utc))
    assert bt.halted == "day stake reached" and b.STAKE == 5.0 and b.MAX_DAY_STAKE is None

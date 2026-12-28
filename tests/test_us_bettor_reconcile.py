"""us/reconcile.py and the bettor's lost-reply path: an order whose state placeOrders left unknown is looked up by
its customerOrderRef (current, then cleared orders, three tries), and only a lookup that cannot tell halts the night.

The 10 Dec 2026 case (us-stream.yml run 48560777499: placeOrders on 1.266671349, usp-w-1210-92171689, answered
500 ANGX-0006 and the night halted with 2 of 121 picks bet) is replayed through the real trading.exchange
LiveExchange and BetfairData on a fake API client. FIXTURES ONLY: every market, price, order and limit here is
hand-built for the code; no figure is data. No network."""
import json
from collections import Counter
from datetime import datetime, timezone

import pandas as pd
import pytest

from tests.test_us_bettor import CAT, DAY, EV, RUNNERS
from tests.test_us_guard import Store, guard
from trading.exchange import Book, BetfairData, LiveExchange, Quote
from us import bettor as b
from us import guard as g
from us import reconcile as rc

ANGX = ('500 Server Error: Internal Server Error for url: https://api.betfair.com/exchange/betting/rest/v1.0/'
        'placeOrders/: {"faultcode":"Server","faultstring":"ANGX-0006","detail":{"APINGException":'
        '{"errorCode":"UNEXPECTED_ERROR"}}}')
# a second race later on the card (fixture), to show the night goes on past the lost reply
CAT2 = CAT + [{"marketId": "1.20", "marketName": "R4 6f Clm", "marketStartTime": "2026-12-02T18:30:00.000Z",
               "event": EV, "description": {"marketType": "WIN"},
               "runners": [{"selectionId": 9, "runnerName": "Later Horse", "metadata": {"CLOTH_NUMBER": "3"}}]}]
NEAR = datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)      # 90 s before race 3's fixture off
LATER = datetime(2026, 12, 2, 18, 28, 30, tzinfo=timezone.utc)     # 90 s before race 4's
WIN, PLACE = b.refs(DAY, 7)["win"], b.refs(DAY, 7)["place"]


def found():
    p = pd.DataFrame([{"track": "PRX", "race": 3, "program": "5", "horse": "Fixture Ho", "lines": "entry1"},
                      {"track": "PRX", "race": 4, "program": "3", "horse": "Later Hor", "lines": "entry1"}])
    return b.match_picks(p, CAT2)[0]


class Client:
    """A fake betfair_client: placeOrders raises the 10 Dec reply for the refs in ``fail``; listCurrentOrders and
    listClearedOrders answer from ``current(n)`` and ``cleared(status, n)`` (n: the read's number, from 1)."""

    def __init__(self, fail=(WIN,), current=lambda n: [], cleared=lambda status, n: [], raise_on=()):
        self.fail, self.current, self.cleared, self.raise_on = set(fail), current, cleared, set(raise_on)
        self.calls, self.n = [], Counter()

    def login(self):
        pass

    def _api_call(self, method, params):
        self.calls.append((method, params))
        self.n[method] += 1
        if method in self.raise_on:
            raise RuntimeError(f"{method}: 503 Service Unavailable (fixture)")
        if method == "placeOrders":
            ref = params["instructions"][0]["customerOrderRef"]
            if ref in self.fail:
                raise RuntimeError(ANGX)
            return {"status": "SUCCESS", "instructionReports": [{"status": "SUCCESS", "betId": f"b-{ref}",
                                                                 "sizeMatched": 0}]}
        if method == "listCurrentOrders":
            want = set(params.get("customerOrderRefs") or [])
            return {"currentOrders": [o for o in self.current(self.n[method]) if o["customerOrderRef"] in want],
                    "moreAvailable": False}
        if method == "listClearedOrders":
            got = self.cleared(params["betStatus"], self.n[method])
            return {"clearedOrders": [o for o in got if o["customerOrderRef"] in params["customerOrderRefs"]],
                    "moreAvailable": False}
        raise AssertionError(f"unexpected call {method}")

    def placed_refs(self):
        return [p["instructions"][0]["customerOrderRef"] for m, p in self.calls if m == "placeOrders"]


class Ex(LiveExchange):
    """The real LiveExchange (its _place, orders and BetfairData reader) with fixture books."""

    def books(self, mids, with_sp=False):
        return {m: Book(m, "OPEN", False, 100.0, {s: Quote(selection_id=s, back=[(4.0, 10.0)]) for s in (7, 9)})
                for m in mids}


def bettor(client, **kw):
    bt = b.Bettor(Ex(BetfairData(client=client)), DAY, live=True, **kw)
    bt.slept = []
    bt.sleep = bt.slept.append
    bt.sp_reader = lambda mids: {}
    return bt


def order(ref=WIN, status="EXECUTION_COMPLETE", matched=2.0, remaining=0.0, lapsed=0.0, bet="555"):
    return {"customerOrderRef": ref, "betId": bet, "marketId": "1.10", "selectionId": 7, "status": status,
            "orderType": "LIMIT", "priceSize": {"price": 4.0, "size": 2.0}, "sizeMatched": matched,
            "sizeRemaining": remaining, "sizeLapsed": lapsed, "averagePriceMatched": 4.0 if matched else 0.0,
            "placedDate": "2026-12-02T17:58:31.000Z"}


def no_duplicates(client):
    assert all(n == 1 for n in Counter(client.placed_refs()).values()), client.placed_refs()


def line(bt, ref):
    return [json.loads(x) for x in bt.lines if json.loads(x)["ref"] == ref][-1]


# --- 10 Dec 2026: one 500 ANGX-0006 on placeOrders --------------------------------------------------------------

def test_10_dec_500_angx_0006_on_place_orders_no_longer_halts_the_night():
    """Halts on the code before this change (one listCurrentOrders read, nothing there: UNKNOWN, no new bets
    today); goes on with the PLACE bet and the next race now."""
    c = Client()
    bt = bettor(c)
    f = found()
    bt.step(f, NEAR)
    assert not bt.halted
    assert PLACE in c.placed_refs()                                  # the same pick's PLACE bet went on
    assert line(bt, WIN)["status"].startswith("NOT PLACED")
    bt.step(f, LATER)
    assert b.refs(DAY, 9)["win"] in c.placed_refs() and not bt.halted   # and the next race
    bt.step(f, LATER)
    assert c.placed_refs().count(WIN) == 1                           # never sent again
    no_duplicates(c)


# --- found -------------------------------------------------------------------------------------------------------

def test_an_unknown_order_later_found_matched_is_recorded_with_its_fill_and_the_night_goes_on():
    c = Client(current=lambda n: [order()] if n >= 2 else [])        # Betfair shows it on the second try
    bt = bettor(c)
    bt.step(found(), NEAR)
    rec = line(bt, WIN)
    assert rec["status"] == "SUCCESS (reconciled from Betfair's record: matched)"
    assert (rec["bet_id"], rec["matched"], rec["avg_price"], rec["stake"]) == ("555", 2.0, 4.0, 2.0)
    assert rec["reconcile"]["result"] == "found" and rec["reconcile"]["tries"] == 2
    assert bt.slept == [5.0, 10.0] and not bt.halted and PLACE in c.placed_refs()
    no_duplicates(c)


@pytest.mark.parametrize("o, state", [
    (order(status="EXECUTABLE", matched=0.0, remaining=2.0), "executable"),
    (order(status="EXECUTABLE", matched=1.0, remaining=1.0), "part-matched"),
    (order(matched=1.0, lapsed=1.0), "part-matched, the rest lapsed"),
    (order(matched=0.0, lapsed=2.0), "lapsed"),
])
def test_found_executable_part_matched_or_lapsed_is_recorded_and_the_night_goes_on(o, state):
    c = Client(current=lambda n: [o])
    bt = bettor(c)
    bt.step(found(), NEAR)
    rec = line(bt, WIN)
    assert rec["status"] == f"SUCCESS (reconciled from Betfair's record: {state})"
    assert rec["reconcile"]["size_matched"] == o["sizeMatched"] and rec["reconcile"]["price"] == 4.0
    assert bt.slept == [5.0] and not bt.halted and PLACE in c.placed_refs()
    no_duplicates(c)


def test_found_only_in_cleared_orders_is_recorded():
    lapsed = {"customerOrderRef": WIN, "betId": "556", "marketId": "1.10", "orderType": "LIMIT",
              "priceRequested": 4.0, "sizeCancelled": 2.0}
    c = Client(cleared=lambda status, n: [lapsed] if status == "LAPSED" else [])
    bt = bettor(c)
    bt.step(found(), NEAR)
    rec = line(bt, WIN)
    assert rec["status"] == "SUCCESS (reconciled from Betfair's record: lapsed)"
    assert rec["reconcile"]["source"] == "listClearedOrders" and not bt.halted
    no_duplicates(c)


# --- absent ------------------------------------------------------------------------------------------------------

def test_confirmed_absent_after_three_tries_is_not_placed_never_sent_again_and_the_night_goes_on():
    c = Client()
    bt = bettor(c)
    f = found()
    bt.step(f, NEAR)
    rec = line(bt, WIN)
    assert rec["status"] == ("NOT PLACED (reconciled: absent from Betfair's current and cleared orders after 3 "
                             "tries)")
    assert rec["reconcile"]["result"] == "absent" and rec["reconcile"]["tries"] == 3
    assert c.n["listCurrentOrders"] == 3 and c.n["listClearedOrders"] == 3 * len(rc.CLEARED_STATUSES)
    assert bt.slept == list(rc.WAITS) and not bt.halted
    for t in (NEAR, LATER, LATER):
        bt.step(f, t)
    assert c.placed_refs().count(WIN) == 1
    no_duplicates(c)


def test_a_restart_after_not_placed_does_not_send_it_again_hardened_or_not():
    c = Client()
    first = bettor(c)
    first.step(found(), NEAR)
    for harden in (False, True):
        c2 = Client(fail=())
        again = bettor(c2, harden=harden)
        again.load("\n".join(first.lines).encode())
        again.sync(found())
        again.step(found(), NEAR)
        assert WIN not in c2.placed_refs()
        no_duplicates(c2)


# --- reconcile cannot tell: halts as before ----------------------------------------------------------------------

@pytest.mark.parametrize("raise_on", [("listCurrentOrders",), ("listClearedOrders",)])
def test_reconcile_calls_that_raise_halt_the_day_as_before(raise_on):
    c = Client(raise_on=raise_on)
    bt = bettor(c)
    f = found()
    bt.step(f, NEAR)
    assert bt.halted.startswith(f"order state unknown ({WIN}): no new bets today")
    rec = line(bt, WIN)
    assert rec["status"].startswith("UNKNOWN (reconcile failed") and rec["reconcile"]["result"] == "failed"
    assert len(rec["reconcile"]["errors"]) == 3
    assert bt.step(f, LATER) == 0 and c.placed_refs() == [WIN]
    no_duplicates(c)


def test_an_ambiguous_record_halts():
    c = Client(current=lambda n: [order(bet="1"), order(bet="2")])
    bt = bettor(c)
    bt.step(found(), NEAR)
    assert bt.halted.startswith("order state unknown") and "ambiguous" in line(bt, WIN)["reconcile"]["why"]
    no_duplicates(c)


def test_an_exchange_with_no_cleared_reader_halts_without_waiting():
    from tests.test_us_bettor import FakeEx                         # no .data: the old fixture exchange
    found_, _ = b.match_picks(pd.DataFrame([{"track": "PRX", "race": 3, "program": "5", "horse": "Fixture Ho"}]), CAT)
    bt = b.Bettor(FakeEx(reply=None), DAY, live=True)
    bt.sleep = lambda s: (_ for _ in ()).throw(AssertionError("slept"))
    bt.step(found_, NEAR)
    assert bt.halted.startswith("order state unknown")


# --- timings, ledger, risk kernel ------------------------------------------------------------------------------

def test_backoff_timings_are_bounded():
    assert len(rc.WAITS) == 3 and list(rc.WAITS) == sorted(rc.WAITS) and rc.WAITS[0] >= 1.0
    assert sum(rc.WAITS) <= rc.MAX_TOTAL_WAIT <= 60.0          # under a minute: inside a 2-minute window
    assert b.Bettor.reconcile_waits == rc.WAITS


def test_the_ledger_line_carries_the_reconcile_result():
    store = Store()
    c = Client()
    bt = bettor(c, put=store.put)
    bt.ledger_get = store.get
    bt.step(found(), NEAR)
    lines = [json.loads(x) for x in store.d[f"us/bets/{DAY:%Y-%m-%d}.jsonl"].decode().splitlines()]
    w = [x for x in lines if x["ref"] == WIN][0]
    assert w["reconcile"] == {"tries": 3, "waited_s": sum(rc.WAITS), "errors": [], "result": "absent"}
    assert bt.ledger_breaks == 0
    assert "reconcile" not in [x for x in lines if x["ref"] == PLACE][0]       # a clean reply carries none


@pytest.mark.parametrize("client", [
    lambda: Client(),                                                   # absent
    lambda: Client(current=lambda n: [order()]),                        # found
    lambda: Client(raise_on=("listClearedOrders",)),                    # failed
])
def test_the_risk_kernel_counts_the_bet_whatever_the_reconcile_finds(client):
    c = client()
    bt = bettor(c)
    bt.guard = guard()
    bt.step(found(), NEAR)
    pos = bt.guard.state.positions[g.STRATEGY_ID]
    assert any(p.market_id == "1.10" for p in pos)                     # the WIN bet held at its worst case
    assert bt.staked >= b.STAKE * (1 + (PLACE in c.placed_refs()))
    # and a restart reading the ledger counts it again (guard.seed)
    fresh = guard()
    assert fresh.seed(bt.lines, b.STAKE) == len(bt.lines)


def test_a_reconciled_absent_bet_uses_up_the_day_loss_limit():
    """With a (fixture) day-loss limit of one stake, the absent WIN bet is held at its worst case, so the PLACE bet
    is refused by the kernel: the day's exposure is never undercounted."""
    c = Client()
    bt = bettor(c)
    bt.guard = guard(max_day_loss=b.STAKE)
    bt.step(found(), NEAR)
    assert line(bt, PLACE)["status"].startswith("REFUSED (risk)") and PLACE not in c.placed_refs()
    no_duplicates(c)

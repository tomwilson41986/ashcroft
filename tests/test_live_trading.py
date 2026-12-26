"""The live trader (the owner's rule, real orders): the closing-CLV strategy, the live exchange's orders, the
session with it, and the owner's switch. Hand-made markets and a stand-in for Betfair: nothing here reaches the
exchange, and nothing is evaluated on these numbers."""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from trading import config as tc
from trading.exchange import BetfairData, Book, LiveExchange, Market, PaperExchange, Quote
from trading.session import LEDGER_FIELDS, SETTLED_BY_BETFAIR, Session
from trading.strategy import RunnerView, plan_race

UTC = timezone.utc
DAY = date(2026, 10, 1)
LIVE = tc.load_config("trading/config_live.json", env={})
STAKE = 250.0      # the mechanics below are written to win GBP250 (the live target until 7 Oct); the owner's own
                   # target and limits are tested on LIVE itself (test_the_owners_commission_stake_and_limits)


def _live_cfg(**limits):
    cfg = tc.load_config("trading/config_live.json", env={})
    cfg.target = STAKE
    cfg.closing_volume, cfg.topups = True, True   # the mechanics below read the feed's volume and top up; the owner's
                                                  # rule from 9 Oct (neither) is tested on LIVE (test_the_owners_rule_*)
    cfg.limits.max_stake, cfg.stake_floor, cfg.topup_to = 300.0, 0.0, "winnings"   # written for GBP300 a bet and
    cfg.min_move = -100.0                         # and backing at any price over the closing model's bar
    cfg.ladder = False                            # at the best back only; the owner's ladder of 20 Oct on LIVE (test_*_ladder*)
    cfg.max_topups = None                         # no cap on top-ups; the owner's cap of 21 Oct on LIVE (test_*_max_topups*)
                                                  # the top-ups to win; the owner's of 17 Oct on LIVE (test_*_17_oct)
    for k, v in limits.items():
        setattr(cfg.limits, k, v)
    return cfg


MECH = _live_cfg()


def _views(backs, ours, traded, lays=None):
    lays = lays or [b * 1.04 for b in backs]
    return [RunnerView(selection_id=i + 1, name=f"h{i + 1}", model_price=ours[i], back=backs[i], back_size=500.0,
                       lay=lays[i], traded=traded[i]) for i in range(len(backs))]


# ---------------------------------------------------------------- the strategy

def test_the_rule_backs_the_value_to_win_250_at_most_300_a_bet():
    # books like a real market's: the back prices add to about 100%
    got = plan_race(_views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300]), MECH, 4000)
    assert [d.selection_id for d in got] == [1]
    assert got[0].edge >= 0.03 and got[0].target == pytest.approx(250 / 6.0)
    short = plan_race(_views([1.4, 5.0, 12.0], [1.15, 12.0, 20.0], [5000, 900, 800]), MECH, 4000)
    assert [d.selection_id for d in short] == [1]
    assert short[0].target == pytest.approx(300.0)                # to win 250 at 1.4 would be GBP625


def test_a_race_not_wholly_priced_is_left_alone():
    views = _views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    views[2].model_price = None                                    # a reserve that got in: the model never priced it
    assert plan_race(views, MECH, 4000) == []


def test_matched_money_is_required_unless_the_feed_has_none():
    thin = _views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [50, 900, 800, 300])   # the value horse: GBP50
    assert plan_race(thin, MECH, 4000) == []
    blind = _views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [0, 0, 0, 0])          # the delayed key's feed
    got = plan_race(blind, MECH, 4000)
    assert [d.selection_id for d in got] == [1] and "without volume" in got[0].reason


# ---------------------------------------------------------------- the live exchange

class _Client:
    """A stand-in for betfair_client: records each call, answers placeOrders as filled at the limit (or as told)."""

    def __init__(self, fill=True, lose_reply=False, orders=None, orders_fail=False):
        self.calls, self.fill, self.lose_reply = [], fill, lose_reply
        self.current, self.orders_fail = orders or [], orders_fail

    def login(self):
        self.calls.append(("login", None))

    def _api_call(self, method, params):
        self.calls.append((method, params))
        if method == "placeOrders":
            if self.lose_reply:
                raise TimeoutError("read timed out")
            ins = params["instructions"][0]
            if ins["orderType"] == "MARKET_ON_CLOSE":
                return {"status": "SUCCESS", "instructionReports": [{"status": "SUCCESS", "betId": "L1"}]}
            if not self.fill:
                return {"status": "SUCCESS", "instructionReports": [
                    {"status": "SUCCESS", "betId": "B0", "sizeMatched": 0.0, "orderStatus": "EXPIRED"}]}
            lo = ins["limitOrder"]
            return {"status": "SUCCESS", "instructionReports": [
                {"status": "SUCCESS", "betId": "B1", "sizeMatched": lo["size"], "averagePriceMatched": lo["price"]}]}
        if method == "listCurrentOrders":
            if self.orders_fail:
                raise ConnectionError("no route")
            return {"currentOrders": self.current, "moreAvailable": False}
        return {}


class _Data:
    def __init__(self, client, markets=(), books=None, cleared=None, cleared_fail=False):
        self.client, self._markets, self._books = client, list(markets), books or {}
        self._cleared, self.cleared_fail = list(cleared or []), cleared_fail

    def login(self):
        self.client.login()

    def markets(self, start, end, countries=("GB", "IE")):
        return list(self._markets)

    def books(self, ids, with_sp=False):
        return {i: self._books[i] for i in ids if i in self._books}

    def cleared(self, ids):                                         # Betfair's record of the settled bets
        if self.cleared_fail:
            raise ConnectionError("no route")
        return [o for o in self._cleared if o["marketId"] in ids]


def test_a_back_is_a_fill_or_kill_limit_order_at_the_price_read():
    c = _Client()
    f = LiveExchange(_Data(c)).back("1.5", 7, 10.0, 27.777, "ash10017")
    method, params = c.calls[-1]
    ins = params["instructions"][0]
    assert method == "placeOrders" and params["marketId"] == "1.5"
    assert ins["side"] == "BACK" and ins["orderType"] == "LIMIT" and ins["customerOrderRef"] == "ash10017"
    assert ins["limitOrder"] == {"size": 27.77, "price": 10.0, "persistenceType": "LAPSE",
                                 "timeInForce": "FILL_OR_KILL", "minFillSize": 2.0}
    assert len(params["customerRef"]) <= 32
    assert f.status == "SUCCESS" and f.matched == 27.77 and f.avg_price == 10.0 and f.bet_id == "B1"
    miss = LiveExchange(_Data(_Client(fill=False))).back("1.5", 7, 10.0, 27.77, "ash10017")
    assert miss.status == "FAILURE" and miss.matched == 0 and miss.error == "EXPIRED"


def test_the_trade_out_is_a_lay_at_the_sp_for_a_liability_and_nothing_is_ever_cancelled():
    c = _Client()
    x = LiveExchange(_Data(c))
    f = x.lay_at_bsp("1.5", 7, 249.93, "ash10017x")
    ins = c.calls[-1][1]["instructions"][0]
    assert ins["side"] == "LAY" and ins["orderType"] == "MARKET_ON_CLOSE"
    assert ins["marketOnCloseOrder"] == {"liability": 249.93}
    assert f.status == "PENDING"
    n = len(c.calls)
    x.cancel_all()
    assert len(c.calls) == n                                       # the hedges stay


def test_a_lost_reply_is_settled_by_betfairs_own_record():
    placed = [{"betId": "B9", "marketId": "1.5", "selectionId": 7, "side": "BACK", "sizeMatched": 27.77,
               "averagePriceMatched": 10.0, "customerOrderRef": "ash10017", "placedDate": "2026-10-01T08:00:00Z"}]
    got = LiveExchange(_Data(_Client(lose_reply=True, orders=placed))).back("1.5", 7, 10.0, 27.77, "ash10017")
    assert got.status == "SUCCESS" and got.matched == 27.77 and got.bet_id == "B9"
    none = LiveExchange(_Data(_Client(lose_reply=True))).back("1.5", 7, 10.0, 27.77, "ash10017")
    assert none.status == "FAILURE" and none.matched == 0
    blind = LiveExchange(_Data(_Client(lose_reply=True, orders_fail=True))).back("1.5", 7, 10.0, 27.77, "ash10017")
    assert blind.status == "UNKNOWN"


class _Book(_Client):
    """Betfair holding what it placed: every order placed is in listCurrentOrders under its reference with its own
    bet id (B<n>, L<n>: n counts the placeOrders calls). `lose`: the calls whose reply is lost though the order was
    placed; `drop`: the calls that never reached Betfair; `part`: the share of a back that is matched."""

    def __init__(self, lose=(), drop=(), part=None):
        super().__init__()
        self.lose, self.drop, self.part, self.n = set(lose), set(drop), dict(part or {}), 0

    def _api_call(self, method, params):
        if method == "listCurrentOrders":
            self.calls.append((method, params))
            refs = params.get("customerOrderRefs")
            return {"currentOrders": [o for o in self.current if not refs or o.get("customerOrderRef") in refs],
                    "moreAvailable": False}
        if method != "placeOrders":
            return super()._api_call(method, params)
        self.calls.append((method, params))
        self.n += 1
        if self.n in self.drop:
            raise ConnectionError("connection reset")
        ins = params["instructions"][0]
        order = {"betId": f"{ins['side'][0]}{self.n}", "marketId": params["marketId"],
                 "selectionId": ins["selectionId"], "side": ins["side"], "orderType": ins["orderType"],
                 "customerOrderRef": ins["customerOrderRef"]}
        rep = {"status": "SUCCESS", "betId": order["betId"]}
        if ins["orderType"] == "MARKET_ON_CLOSE":
            order["bspLiability"] = ins["marketOnCloseOrder"]["liability"]
        else:
            lo = ins["limitOrder"]
            order.update(sizeMatched=round(lo["size"] * self.part.get(self.n, 1.0), 2), averagePriceMatched=lo["price"])
            rep.update(sizeMatched=order["sizeMatched"], averagePriceMatched=lo["price"])
        self.current.append(order)
        if self.n in self.lose:
            raise TimeoutError("read timed out")
        return {"status": "SUCCESS", "instructionReports": [rep]}


def test_a_lost_reply_on_a_top_up_is_never_settled_by_the_horses_earlier_fill():
    """Every back of a horse on a day shares one reference, so Betfair's orders under it hold the earlier fills too.
    Until 11 Nov the newest of them was taken for the order just sent: a top-up that never reached Betfair came back
    as a second copy of the earlier fill, and the session laid winnings that did not exist."""
    c = _Book(drop={2})                                            # the top-up never reached Betfair
    x = LiveExchange(_Data(c))
    first = x.back("1.5", 7, 5.0, 100.0, "ash10017")
    assert (first.status, first.matched, first.bet_id) == ("SUCCESS", 100.0, "B1")
    top = x.back("1.5", 7, 4.8, 30.0, "ash10017")
    assert (top.status, top.matched, top.bet_id) == ("FAILURE", 0.0, "")   # not the GBP100 at 5.0 a second time
    c = _Book(lose={2})                                            # placed and matched: only the reply was lost
    x = LiveExchange(_Data(c))
    x.back("1.5", 7, 5.0, 100.0, "ash10017")
    top = x.back("1.5", 7, 4.8, 30.0, "ash10017")
    assert (top.status, top.matched, top.avg_price, top.bet_id) == ("SUCCESS", 30.0, 4.8, "B2")
    # a session that starts again tells the exchange what Betfair already holds: none of it is a new order
    c = _Book(drop={1})
    c.current = [{"betId": "B0", "marketId": "1.5", "selectionId": 7, "side": "BACK", "orderType": "LIMIT",
                  "sizeMatched": 100.0, "averagePriceMatched": 5.0, "customerOrderRef": "ash10017"}]
    x = LiveExchange(_Data(c))
    x.note_orders(x.orders(["1.5"]))
    assert x.back("1.5", 7, 4.8, 30.0, "ash10017").status == "FAILURE"
    # two matched orders nobody here placed, after the session's sync: which is this one cannot be told, and the
    # day stops
    def two():
        c = _Book(drop={1})
        c.current = [{"betId": b, "marketId": "1.5", "selectionId": 7, "side": "BACK", "orderType": "LIMIT",
                      "sizeMatched": 30.0, "averagePriceMatched": p, "customerOrderRef": "ash10017",
                      "placedDate": f"2026-10-01T08:0{i}:00.000Z"} for i, (b, p) in enumerate((("B9", 4.8), ("B8", 4.6)))]
        return LiveExchange(_Data(c))
    x = two()
    x.note_orders([])                                              # the horse trader's session: nothing held at the start
    assert x.back("1.5", 7, 4.8, 30.0, "ash10017").status == "UNKNOWN"
    # a trader that never gives the exchange Betfair's record at its start (the morning models, football) can meet
    # its own earlier run's orders this way: for it the rule is as it was, the newest matched order
    late = two().back("1.5", 7, 4.8, 30.0, "ash10017")
    assert (late.status, late.bet_id, late.avg_price) == ("SUCCESS", "B8", 4.6)


def test_a_lost_reply_on_a_top_ups_lay_is_never_settled_by_the_horses_earlier_lay():
    """The lays of a horse share a reference as well. Until 11 Nov a lost reply was called placed whenever the lays
    already under it summed to the new liability: an earlier lay of GBP400 certified a GBP114 lay that was never
    placed, and the top-up stayed open to the result with the ledger saying it was closed."""
    c = _Book(drop={2})                                            # the second lay never reached Betfair
    x = LiveExchange(_Data(c))
    assert x.lay_at_bsp("1.5", 7, 400.0, "ash10017x").status == "PENDING"
    again = x.lay_at_bsp("1.5", 7, 114.0, "ash10017x")
    assert again.status == "FAILURE" and again.bet_id == ""        # sent again at the next poll
    c = _Book(lose={2})                                            # placed: only the reply was lost
    x = LiveExchange(_Data(c))
    x.lay_at_bsp("1.5", 7, 400.0, "ash10017x")
    again = x.lay_at_bsp("1.5", 7, 114.0, "ash10017x")
    assert again.status == "PENDING" and again.bet_id == "L2"
    # a lay nobody here placed, and not for the liability asked: laid or not cannot be told
    c = _Book(drop={1})
    c.current = [{"betId": "L9", "marketId": "1.5", "selectionId": 7, "side": "LAY", "orderType": "MARKET_ON_CLOSE",
                  "bspLiability": 50.0, "customerOrderRef": "ash10017x"}]
    assert LiveExchange(_Data(c)).lay_at_bsp("1.5", 7, 114.0, "ash10017x").status == "UNKNOWN"


class _Unclear(_Book):
    """Betfair answering placeOrders with `reply` (a TIMEOUT, say) for the calls in `which`. `placed`: whether the
    order was in fact placed; `late`: how many reads of listCurrentOrders pass before Betfair shows it."""

    def __init__(self, reply, which=(1,), placed=True, late=0, **kw):
        super().__init__(**kw)
        self.reply, self.which, self.placed, self.late, self.hidden = reply, set(which), placed, late, []

    def _api_call(self, method, params):
        if method == "listCurrentOrders":
            if self.late > 0:
                self.late -= 1
            elif self.hidden:
                self.current += self.hidden
                self.hidden = []
            return super()._api_call(method, params)
        if method != "placeOrders" or self.n + 1 not in self.which:
            return super()._api_call(method, params)
        before = list(self.current)
        try:
            super()._api_call(method, params)                     # Betfair's record as it would be
        except Exception:
            pass
        made = [o for o in self.current if o not in before]
        self.current = before
        if self.placed:
            self.hidden += made
        return dict(self.reply)


TIMEOUT = {"status": "TIMEOUT", "instructionReports": [{"status": "TIMEOUT"}]}


def _quick(x):
    x._reread_waits = (0.0, 0.0, 0.0)                              # the re-reads, without the 15 s of waiting
    return x


def test_a_timeout_on_a_back_is_settled_by_betfairs_record_never_by_a_second_back():
    """Audit EX-01/EL-01 (24 Nov 2026): Betfair's TIMEOUT means the order's state is unknown. Until now it was booked
    as a refusal: the horse was backed again at the next poll while the first fill sat unhedged."""
    c = _Unclear(TIMEOUT)                                          # placed and matched; shown at the first read
    f = _quick(LiveExchange(_Data(c))).back("1.5", 7, 10.0, 27.77, "ash10017")
    assert (f.status, f.matched, f.avg_price, f.bet_id) == ("SUCCESS", 27.77, 10.0, "B1")
    c = _Unclear(TIMEOUT, late=2)                                  # Betfair shows it only at the third read
    f = _quick(LiveExchange(_Data(c))).back("1.5", 7, 10.0, 27.77, "ash10017")
    assert (f.status, f.matched, f.bet_id) == ("SUCCESS", 27.77, "B1")
    c = _Unclear(TIMEOUT, placed=False)                            # never shown: placed or not cannot be told
    f = _quick(LiveExchange(_Data(c))).back("1.5", 7, 10.0, 27.77, "ash10017")
    assert f.status == "UNKNOWN" and f.matched == 0
    assert sum(1 for m, _ in c.calls if m == "listCurrentOrders") == 4      # read, then three re-reads

    class Blind(_Unclear):                                         # and Betfair's orders cannot be read
        def _api_call(self, method, params):
            if method == "listCurrentOrders":
                raise ConnectionError("no route")
            return super()._api_call(method, params)
    assert _quick(LiveExchange(_Data(Blind(TIMEOUT)))).back("1.5", 7, 10.0, 27.77, "ash10017").status == "UNKNOWN"
    assert _quick(LiveExchange(_Data(Blind(TIMEOUT)))).lay_at_bsp("1.5", 7, 249.93, "a").status == "UNKNOWN"


@pytest.mark.parametrize("reply", [
    {"status": "SUCCESS", "instructionReports": [{"status": "TIMEOUT"}]},
    {"status": "TIMEOUT"},
    {"status": "PROCESSED_WITH_ERRORS", "instructionReports": [{"status": "SUCCESS", "sizeMatched": 27.77}]},
    {"instructionReports": [{"betId": "X", "sizeMatched": 27.77}]},                      # no status
    {"status": "SUCCESS", "instructionReports": [{"status": "SUCCESS", "sizeMatched": 27.77}]},   # no bet id
    {},
])
def test_any_reply_but_a_clean_success_or_failure_is_a_lost_reply(reply):
    for placed, want in ((True, "SUCCESS"), (False, "UNKNOWN")):
        c = _Unclear(reply, placed=placed)
        f = _quick(LiveExchange(_Data(c))).back("1.5", 7, 10.0, 27.77, "ash10017")
        assert f.status == want and f.matched == (27.77 if placed else 0)
        c = _Unclear(reply, placed=placed)
        f = _quick(LiveExchange(_Data(c))).lay_at_bsp("1.5", 7, 249.93, "ash10017x")
        assert f.status == ("PENDING" if placed else "UNKNOWN")


def test_a_clean_success_and_a_clean_failure_are_as_before_and_read_nothing():
    for client, side, want in (
            (_Client(), "back", ("SUCCESS", 27.77, "B1", "")),
            (_Client(fill=False), "back", ("FAILURE", 0.0, "B0", "EXPIRED")),
            (_Client(), "lay", ("PENDING", 0.0, "L1", ""))):
        x = LiveExchange(_Data(client))
        f = x.back("1.5", 7, 10.0, 27.77, "ash10017") if side == "back" else x.lay_at_bsp("1.5", 7, 249.93, "a")
        assert (f.status, f.matched, f.bet_id, f.error) == want
        assert not [m for m, _ in client.calls if m == "listCurrentOrders"]
    # a fill-or-kill that Betfair says lapsed, with no bet id: still a clean miss
    lapsed = {"status": "SUCCESS", "instructionReports": [{"status": "SUCCESS", "sizeMatched": 0.0,
                                                           "orderStatus": "EXPIRED"}]}
    c = _Unclear(lapsed, placed=False)
    f = LiveExchange(_Data(c)).back("1.5", 7, 10.0, 27.77, "ash10017")
    assert (f.status, f.error) == ("FAILURE", "EXPIRED") and not [m for m, _ in c.calls if m == "listCurrentOrders"]
    refused = {"status": "FAILURE", "errorCode": "BET_ACTION_ERROR",
               "instructionReports": [{"status": "FAILURE", "errorCode": "MARKET_SUSPENDED"}]}
    for side in ("back", "lay"):
        c = _Unclear(refused, placed=False)
        x = LiveExchange(_Data(c))
        f = x.back("1.5", 7, 10.0, 27.77, "ash10017") if side == "back" else x.lay_at_bsp("1.5", 7, 249.93, "a")
        assert (f.status, f.error) == ("FAILURE", "MARKET_SUSPENDED (BET_ACTION_ERROR)")
        assert not [m for m, _ in c.calls if m == "listCurrentOrders"]
    bare = {"status": "FAILURE", "errorCode": "INSUFFICIENT_FUNDS"}                    # no instruction reports
    c = _Unclear(bare, placed=False)
    assert LiveExchange(_Data(c)).back("1.5", 7, 10.0, 27.77, "ash10017").status == "FAILURE"


def test_a_timeout_on_a_trade_out_never_lays_the_horse_twice():
    """A TIMEOUT on the lay at SP was counted as a refusal and the liability sent again at each poll, up to five
    times: a lay at SP cannot be cancelled, so each copy was a naked liability."""
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    race = lambda: [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])]  # noqa: E731
    sides = lambda c: [p["instructions"][0]["side"] for m, p in c.calls if m == "placeOrders"]             # noqa: E731
    laid = lambda c: sum(o["bspLiability"] for o in c.current if o["side"] == "LAY")                      # noqa: E731
    c = _Unclear(TIMEOUT, which={2}, late=1)                       # the lay is placed; Betfair shows it a read later
    s, clock = _session(c, race())
    _quick(s.x)
    for _ in range(4):
        s.step(clock())
        clock.t += timedelta(minutes=1)
    pos = s.positions[("1.7", 1)]
    assert sides(c) == ["BACK", "LAY"] and pos.hedged and laid(c) == pytest.approx(249.96)
    assert not s.state.stopped
    c = _Unclear(TIMEOUT, which={2}, placed=False)                 # not placed, and never shown: never sent again
    s, clock = _session(c, race())
    _quick(s.x)
    for _ in range(4):
        s.step(clock())
        clock.t += timedelta(minutes=1)
    pos = s.positions[("1.7", 1)]
    assert sides(c) == ["BACK", "LAY"] and not pos.hedged and laid(c) == 0
    assert s.state.stopped.startswith("trade-out state unknown")
    c = _Unclear(TIMEOUT, which={1})                               # the back timed out but was matched
    s, clock = _session(c, race())
    _quick(s.x)
    for _ in range(3):
        s.step(clock())
        clock.t += timedelta(minutes=1)
    assert sides(c) == ["BACK", "LAY"] and s.positions[("1.7", 1)].hedged   # backed once, and laid
    c = _Unclear(TIMEOUT, which={1}, placed=False)                 # the back timed out and is never shown
    s, clock = _session(c, race())
    _quick(s.x)
    for _ in range(3):
        s.step(clock())
        clock.t += timedelta(minutes=1)
    assert sides(c) == ["BACK"] and s.state.stopped.startswith("order state unknown")


# ---------------------------------------------------------------- a live session

class _Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _race(mid, off, backs, ours, traded):
    n = len(backs)
    market = Market(mid, "York", "GB", off, runners={i + 1: f"h{i + 1}" for i in range(n)})
    book = Book(market_id=mid, status="OPEN", inplay=False, total_matched=None, runners={
        i + 1: Quote(i + 1, back=[(backs[i], 500.0)], lay=[(round(backs[i] * 1.04, 2), 500.0)], traded=traded[i])
        for i in range(n)})
    preds = pd.DataFrame({"market_id": [mid] * n, "selection_id": list(range(1, n + 1)), "predicted_bfsp": ours})
    return market, book, preds


def _session(client, races, cfg=None):
    markets = [r[0] for r in races]
    data = _Data(client, markets, {r[0].market_id: r[1] for r in races})
    preds = pd.concat([r[2] for r in races], ignore_index=True)
    clock = _Clock(datetime(2026, 10, 1, 8, 0, tzinfo=UTC))       # 09:00 UK, inside the window
    s = Session(LiveExchange(data), preds, cfg or _live_cfg(), DAY, clock=clock, sleep=lambda _: None)
    s.load_markets()
    return s, clock


def test_a_live_day_backs_the_value_once_and_lays_it_at_the_sp():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Client()
    s, clock = _session(c, [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.step(clock())
    s.step(clock())                                                # the next poll adds nothing
    orders = [p["instructions"][0] for m, p in c.calls if m == "placeOrders"]
    assert [o["side"] for o in orders] == ["BACK", "LAY"]
    assert orders[0]["limitOrder"]["size"] == 41.66                  # to win GBP250 at 7.0, to the penny below
    assert orders[1]["marketOnCloseOrder"]["liability"] == pytest.approx(41.66 * 6.0, abs=0.01)
    rows = [r for r in s.ledger if r["event"] in ("back", "trade_out")]
    assert {r["mode"] for r in rows} == {"live"} and s.positions[("1.7", 1)].hedged


def test_the_days_limit_goes_to_the_best_value_first():
    early, late = datetime(2026, 10, 1, 12, 0, tzinfo=UTC), datetime(2026, 10, 1, 15, 0, tzinfo=UTC)
    small = _race("1.8", early, [6.0, 2.0, 3.2], [4.5, 2.2, 3.5], [500, 900, 800])     # the earlier race, less value
    big = _race("1.9", late, [10.0, 2.0, 2.8], [4.0, 2.4, 3.2], [500, 900, 800])
    c = _Client()
    s, clock = _session(c, [small, big], cfg=_live_cfg(max_daily_turnover=29.0))
    s.step(clock())
    backs = [p for m, p in c.calls if m == "placeOrders" and p["instructions"][0]["side"] == "BACK"]
    assert [p["marketId"] for p in backs] == ["1.9"]               # 27.77 on the best; 1.23 left is under GBP2


def test_a_session_that_starts_again_takes_its_positions_from_betfair():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    held = [{"marketId": "1.7", "selectionId": 1, "side": "BACK", "orderType": "LIMIT", "sizeMatched": 41.66,
             "averagePriceMatched": 7.0, "customerOrderRef": "ash10011"},
            {"marketId": "1.7", "selectionId": 1, "side": "LAY", "orderType": "MARKET_ON_CLOSE",
             "bspLiability": 249.96, "customerOrderRef": "ash10011x"},
            {"marketId": "1.7", "selectionId": 2, "side": "BACK", "orderType": "LIMIT", "sizeMatched": 5.0,
             "averagePriceMatched": 3.0, "customerOrderRef": "someone-else"}]   # not ours: left alone
    c = _Client(orders=held)
    s, clock = _session(c, [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.sync(s.x.orders(["1.7"]))
    assert s.positions[("1.7", 1)].matched == pytest.approx(41.66) and s.positions[("1.7", 1)].hedged
    assert ("1.7", 2) not in s.positions and s.state.turnover == pytest.approx(41.66)
    s.step(clock())
    assert not [p for m, p in c.calls if m == "placeOrders"]        # the horse is not backed a second time


def test_an_order_whose_fate_is_unknown_stops_the_day():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Client(lose_reply=True, orders_fail=True)
    s, clock = _session(c, [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.step(clock())
    assert s.state.stopped.startswith("order state unknown")
    n = sum(1 for m, _ in c.calls if m == "placeOrders")
    s.step(clock())
    assert sum(1 for m, _ in c.calls if m == "placeOrders") == n


def test_a_refused_trade_out_is_sent_again_and_then_left_to_the_result():
    class Refuse(_Client):
        def _api_call(self, method, params):
            if method == "placeOrders" and params["instructions"][0]["orderType"] == "MARKET_ON_CLOSE":
                self.calls.append((method, params))
                return {"status": "FAILURE", "errorCode": "BET_ACTION_ERROR",
                        "instructionReports": [{"status": "FAILURE", "errorCode": "INVALID_BSP_BET"}]}
            return super()._api_call(method, params)
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = Refuse()
    s, clock = _session(c, [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    for _ in range(8):
        s.step(clock())
        clock.t += timedelta(minutes=1)
    lays = [p for m, p in c.calls if m == "placeOrders" and p["instructions"][0]["side"] == "LAY"]
    assert len(lays) == 5 and not s.positions[("1.7", 1)].hedged   # five tries, then left to the result


def test_a_top_up_that_never_reached_betfair_adds_nothing_and_lays_nothing():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Book(part={1: 0.5}, drop={3})        # 1 the back (half matched), 2 its lay, 3 the top-up: never placed
    s, clock = _session(c, [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.step(clock())
    pos = s.positions[("1.7", 1)]
    assert pos.matched == pytest.approx(20.83) and pos.hedged and pos.fills == 1
    clock.t += timedelta(minutes=1)
    s.step(clock())                                                # the top-up: the connection drops
    sides = [p["instructions"][0]["side"] for m, p in c.calls if m == "placeOrders"]
    assert sides == ["BACK", "LAY", "BACK"]                        # no lay for winnings that do not exist
    assert pos.matched == pytest.approx(20.83) and pos.fills == 1 and pos.hedged
    assert s.state.turnover == pytest.approx(20.83)
    row = [r for r in s.ledger if r["event"] == "back"][-1]
    assert row["status"] == "FAILURE" and row["matched"] == 0 and "reply lost" in row["error"]
    assert not s.state.stopped                                     # Betfair's record was read: the day goes on


def test_a_top_ups_lay_that_fails_is_sent_again_at_the_next_poll():
    """A horse laid already kept its 'hedged' flag when a top-up filled, so a top-up's lay that failed (never
    reached Betfair, or refused) was not sent again and the top-up's stake was left to the result (found by the
    review of the 11 Nov fix). The flag now follows the fill; the rule is the first back's: five tries, never twice."""
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    race = lambda: [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])]  # noqa: E731
    sides = lambda c: [p["instructions"][0]["side"] for m, p in c.calls if m == "placeOrders"]             # noqa: E731
    laid = lambda c: sum(o["bspLiability"] for o in c.current if o["side"] == "LAY")                      # noqa: E731
    c = _Book(part={1: 0.5}, drop={4})        # 1 the back (half matched), 2 its lay, 3 the top-up, 4 its lay: never placed
    s, clock = _session(c, race())
    s.step(clock())
    clock.t += timedelta(minutes=1)
    s.step(clock())                                                # the top-up fills; its lay never reaches Betfair
    pos = s.positions[("1.7", 1)]
    assert pos.matched == pytest.approx(41.66) and pos.fills == 2
    assert not pos.hedged and pos.hedge_failures == 1 and pos.hedge_liability == pytest.approx(124.98)
    assert laid(c) == pytest.approx(124.98)                        # Betfair holds half the winnings laid
    clock.t += timedelta(minutes=1)
    s.step(clock())                                                # the next poll sends it again
    assert sides(c) == ["BACK", "LAY", "BACK", "LAY", "LAY"]
    assert pos.hedged and pos.hedge_liability == pytest.approx(249.96) and laid(c) == pytest.approx(249.96)
    clock.t += timedelta(minutes=1)
    s.step(clock())
    assert len(sides(c)) == 5 and not s.state.stopped              # and never a second time
    # the lay did land and only its reply was lost: Betfair's record settles it, and it is not sent again
    c = _Book(part={1: 0.5}, lose={4})
    s, clock = _session(c, race())
    for _ in range(4):
        s.step(clock())
        clock.t += timedelta(minutes=1)
    assert sides(c) == ["BACK", "LAY", "BACK", "LAY"] and s.positions[("1.7", 1)].hedged
    assert laid(c) == pytest.approx(249.96)

    class Refuse(_Book):                                           # Betfair refuses the top-up's lay, with a reply
        def _api_call(self, method, params):
            if method == "placeOrders" and self.n >= 3 and params["instructions"][0]["side"] == "LAY":
                self.calls.append((method, params))
                self.n += 1
                return {"status": "FAILURE", "errorCode": "BET_ACTION_ERROR",
                        "instructionReports": [{"status": "FAILURE", "errorCode": "MARKET_SUSPENDED"}]}
            return super()._api_call(method, params)
    c = Refuse(part={1: 0.5})
    s, clock = _session(c, race())
    for _ in range(10):
        s.step(clock())
        clock.t += timedelta(minutes=1)
    assert sides(c) == ["BACK", "LAY", "BACK"] + ["LAY"] * 5       # five tries, then left to the result
    pos = s.positions[("1.7", 1)]
    assert not pos.hedged and pos.hedge_liability == pytest.approx(124.98) and laid(c) == pytest.approx(124.98)


def test_a_lay_past_its_tries_is_not_sent_again_because_another_horse_in_the_race_is_laid():
    """close_out lays every open position in the race. A horse whose lay was refused five times, or whose lay's
    state is unknown ("never lay it twice"), was laid again as soon as a stablemate in the race needed its own."""
    from trading.session import MAX_HEDGE_TRIES, Position
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Client()
    s, clock = _session(c, [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    a = s.positions.setdefault(("1.7", 1), Position("1.7", 1, "h1", matched=40.0, cost=280.0))
    a.hedge_failures = MAX_HEDGE_TRIES
    b = s.positions.setdefault(("1.7", 2), Position("1.7", 2, "h2", matched=100.0, cost=230.0))
    s.close_out(s.markets["1.7"], clock())
    lays = [p["instructions"][0] for m, p in c.calls if m == "placeOrders"]
    assert [(o["side"], o["selectionId"]) for o in lays] == [("LAY", 2)]
    assert b.hedged and not a.hedged and a.hedge_liability == 0


def test_a_session_that_starts_again_tells_the_exchange_what_betfair_already_holds():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Book(drop={1})                                            # after the restart the top-up never arrives
    c.current = [{"betId": "B0", "marketId": "1.7", "selectionId": 1, "side": "BACK", "orderType": "LIMIT",
                  "sizeMatched": 20.83, "averagePriceMatched": 7.0, "customerOrderRef": "ash10011"},
                 {"betId": "L0", "marketId": "1.7", "selectionId": 1, "side": "LAY", "orderType": "MARKET_ON_CLOSE",
                  "bspLiability": 124.98, "customerOrderRef": "ash10011x"}]
    s, clock = _session(c, [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.sync(s.x.orders(["1.7"]))
    pos = s.positions[("1.7", 1)]
    assert pos.matched == pytest.approx(20.83) and pos.hedged
    s.step(clock())                                                # the top-up: the connection drops
    assert pos.matched == pytest.approx(20.83) and s.state.turnover == pytest.approx(20.83)
    assert [p["instructions"][0]["side"] for m, p in c.calls if m == "placeOrders"] == ["BACK"]


# ---------------------------------------------------------------- the owner's switch

def test_live_trading_needs_the_owners_switch(monkeypatch, tmp_path):
    import auto_trade
    for k in ("BETFAIR_USERNAME", "BETFAIR_PASSWORD", "BETFAIR_APP_KEY"):
        monkeypatch.setenv(k, "x")
    monkeypatch.setenv("TRADING_LIVE", "no")
    monkeypatch.setattr(auto_trade, "BetfairData", lambda: pytest.fail("no Betfair call without the switch"))
    out = auto_trade.main(["--live", "--date", "2026-10-01", "--out", str(tmp_path)])
    assert out["traded"] is False and out["mode"] == "live" and "TRADING_LIVE" in out["reason"]
    assert auto_trade.live_switch_on({"TRADING_LIVE": "yes"}) and not auto_trade.live_switch_on({})


def test_a_horse_backed_already_is_topped_up_only_to_what_is_left_to_win():
    # backed at 7.0 for GBP41.66 (to win 249.96); the price is now 6.0, still value: nothing more to back
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    held = [{"marketId": "1.7", "selectionId": 1, "side": "BACK", "orderType": "LIMIT", "sizeMatched": 41.66,
             "averagePriceMatched": 7.0, "customerOrderRef": "ash10011"},
            {"marketId": "1.7", "selectionId": 1, "side": "LAY", "orderType": "MARKET_ON_CLOSE",
             "bspLiability": 249.96, "customerOrderRef": "ash10011x"}]
    c = _Client(orders=held)
    s, clock = _session(c, [_race("1.7", off, [6.0, 2.3, 3.6, 6.0], [3.5, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.sync(s.x.orders(["1.7"]))
    s.step(clock())
    assert not [p for m, p in c.calls if m == "placeOrders" and p["instructions"][0]["selectionId"] == 1]


def test_the_owners_rule_from_9_oct_reads_every_race_without_volume_and_tops_up_under_the_day_limit():
    """The owner, 9 Oct: "No-volume model, first back only", then, after the replay of 1-7 Oct (research query
    strategy_replay_1009: the no-volume model with top-ups under GBP4,000 a day GBP1,693 CLV x stake, one back a horse
    GBP410), "no-volume model with top-ups on and the GBP4,000 day limit back, at GBP400 to win"."""
    assert LIVE.closing_volume is False and LIVE.topups is True
    assert LIVE.limits.max_daily_turnover == 4000.0 and LIVE.target == 400.0
    thin = _views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [50, 900, 800, 300])   # the live key's feed
    blind = _views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [0, 0, 0, 0])         # the delayed key's
    cfg = _live_cfg()
    cfg.closing_volume = False
    got, same = plan_race(thin, cfg, 4000), plan_race(blind, cfg, 4000)
    assert [d.selection_id for d in got] == [1] and "no-volume model" in got[0].reason   # no GBP100 floor
    assert [(d.selection_id, d.edge, d.p_pool) for d in got] == [(d.selection_id, d.edge, d.p_pool) for d in same]


@pytest.mark.parametrize("topups,more", [(True, True), (False, False)])
def test_with_top_ups_off_a_horse_backed_already_is_not_backed_again(topups, more):
    # backed at 7.0 for GBP20 (to win 120 of 250); the price is now 6.0 and still value
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    held = [{"marketId": "1.7", "selectionId": 1, "side": "BACK", "orderType": "LIMIT", "sizeMatched": 20.0,
             "averagePriceMatched": 7.0, "customerOrderRef": "ash10011"},
            {"marketId": "1.7", "selectionId": 1, "side": "LAY", "orderType": "MARKET_ON_CLOSE",
             "bspLiability": 120.0, "customerOrderRef": "ash10011x"}]
    c = _Client(orders=held)
    cfg = _live_cfg()
    cfg.topups = topups
    s, clock = _session(c, [_race("1.7", off, [6.0, 2.3, 3.6, 6.0], [3.5, 2.6, 4.2, 8.0], [500, 900, 800, 300])],
                        cfg)
    s.sync(s.x.orders(["1.7"]))
    s.step(clock())
    again = [p for m, p in c.calls if m == "placeOrders" and p["instructions"][0]["selectionId"] == 1
             and p["instructions"][0]["side"] == "BACK"]
    assert bool(again) is more


def test_a_lost_session_is_logged_in_again_and_the_order_sent_once_more():
    class Expired(_Client):
        def _api_call(self, method, params):
            if method == "placeOrders" and not any(m == "login" for m, _ in self.calls):
                self.calls.append((method, params))
                raise RuntimeError("400 Client Error: {\"faultcode\":\"Client\",\"detail\":{\"APINGException\":"
                                   "{\"errorCode\":\"INVALID_SESSION_INFORMATION\"}}}")
            return super()._api_call(method, params)
    c = Expired()
    f = LiveExchange(_Data(c)).back("1.5", 7, 7.0, 41.66, "ash10017")
    assert [m for m, _ in c.calls] == ["placeOrders", "login", "placeOrders"] and f.status == "SUCCESS"


def test_the_trader_waits_for_a_late_0600_record(monkeypatch):
    import io as _io
    import auto_trade
    tries = {"n": 0}

    class S3:
        def get_object(self, Bucket, Key):
            tries["n"] += 1
            if tries["n"] < 3:
                raise KeyError("NoSuchKey")
            return {"Body": _io.BytesIO(b"race_time,venue,runner_name,predicted_bfsp\n1:30,York,Alpha,3.5\n")}
    monkeypatch.setattr(auto_trade, "_s3", lambda: S3())
    later = datetime.now(UTC) + timedelta(hours=1)
    df = auto_trade.load_predictions(DAY, None, wait_until=later, sleep=lambda _: None)
    assert tries["n"] == 3 and len(df) == 1


# ---------------------------------------------------------------- settling from Betfair's record

def _settled(mid, sid, side, profit, price, size, ref=None, bet="B"):
    """One bet as listClearedOrders reports it once the market is settled."""
    return {"marketId": mid, "selectionId": sid, "side": side, "betId": f"{bet}{sid}{side[0]}",
            "orderType": "MARKET_ON_CLOSE" if side == "LAY" else "LIMIT", "priceMatched": price,
            "sizeSettled": size, "profit": profit, "customerOrderRef": ref or f"ash1001{sid}{'x' if side == 'LAY' else ''}"}


def _closed(mid, winner, n=4):
    """The market after the race as the delayed feed shows it: results, and no SP."""
    return Book(market_id=mid, status="CLOSED", inplay=False, total_matched=None, runners={
        i: Quote(i, status="WINNER" if i == winner else "LOSER") for i in range(1, n + 1)})


def test_a_live_race_is_settled_from_betfairs_record_and_waits_for_it():
    """30 Sep: the delayed feed carries no SP, so the lays at SP were counted as nothing (+523.80 reported for three
    races whose winners were each laid back at the SP). A live race is settled from what Betfair paid on each bet."""
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Client()
    s, clock = _session(c, [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.step(clock())                                                # backs horse 1 at 7.0, lays GBP249.96 at the SP
    assert s.positions[("1.7", 1)].hedge_liability == pytest.approx(249.96)
    s.x.data._books["1.7"] = _closed("1.7", winner=2)
    clock.t = off + timedelta(minutes=10)
    s.step(clock())                                                # the race is over, Betfair has not settled it
    assert not [r for r in s.ledger if r["event"] == "settle"] and not s.positions[("1.7", 1)].settled
    s.x.data._cleared = [_settled("1.7", 1, "BACK", -41.66, 7.0, 41.66),
                         _settled("1.7", 1, "LAY", 62.49, 5.0, 62.49),       # 249.96 laid at an SP of 5.0
                         _settled("1.7", 2, "BACK", 400.0, 3.0, 200.0, ref="the-owners-own-bet", bet="X")]
    s.step(clock())
    settle = [r for r in s.ledger if r["event"] == "settle"]
    assert len(settle) == 1 and settle[0]["result"] == "LOSER" and settle[0]["reason"] == SETTLED_BY_BETFAIR
    assert settle[0]["pnl_back"] == -41.66 and settle[0]["pnl_lay"] == 62.49 and settle[0]["pnl"] == 20.83
    assert settle[0]["bsp"] == 5.0 and settle[0]["clv"] == pytest.approx(7.0 / 5.0 - 1)
    commission = [r for r in s.ledger if r["event"] == "commission"][0]["commission"]
    assert commission == pytest.approx(0.02 * 20.83, abs=0.01)                # the account's rate
    assert s.summary()["settled_pnl"] == pytest.approx(20.83 - commission, abs=0.01)
    assert s.summary()["stake_weighted_clv"] == pytest.approx(0.4)
    s.step(clock())
    assert len([r for r in s.ledger if r["event"] == "settle"]) == 1     # settled once


def test_a_winner_laid_at_the_sp_nets_nothing_and_a_missing_lay_is_named():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    s, clock = _session(_Client(), [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.step(clock())
    s.x.data._books["1.7"] = _closed("1.7", winner=1)
    s.x.data._cleared = [_settled("1.7", 1, "BACK", 249.96, 7.0, 41.66), _settled("1.7", 1, "LAY", -249.96, 5.0, 62.49)]
    clock.t = off + timedelta(minutes=10)
    s.step(clock())
    settle = [r for r in s.ledger if r["event"] == "settle"][0]
    assert settle["result"] == "WINNER" and settle["pnl"] == 0.0 and settle["error"] == ""
    assert s.summary()["settled_pnl"] == 0.0
    # a back whose lay Betfair never settled stands alone, and the row says so
    s2, clock2 = _session(_Client(), [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s2.step(clock2())
    s2.x.data._books["1.7"] = _closed("1.7", winner=1)
    s2.x.data._cleared = [_settled("1.7", 1, "BACK", 249.96, 7.0, 41.66)]
    clock2.t = off + timedelta(minutes=10)
    s2.step(clock2())
    settle = [r for r in s2.ledger if r["event"] == "settle"][0]
    assert settle["pnl"] == 249.96 and "no lay at SP settled" in settle["error"]


def test_a_back_reduced_for_a_non_runner_is_scored_at_the_price_betfair_settled():
    """1 Oct: a horse withdrawn after our bets made Betfair reduce the prices matched on the others, and the BSP is the
    smaller field's; set against it, the price as matched overstated the day's CLV by about half a point."""
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    s, clock = _session(_Client(), [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.step(clock())                                                # backs horse 1 at 7.0
    s.x.data._books["1.7"] = _closed("1.7", winner=2)
    reduced = {**_settled("1.7", 1, "BACK", -41.66, 6.3, 41.66), "priceReduced": True}   # a 10% reduction factor
    s.x.data._cleared = [reduced, _settled("1.7", 1, "LAY", 56.23, 5.0, 56.23)]
    clock.t = off + timedelta(minutes=10)
    s.step(clock())
    settle = [r for r in s.ledger if r["event"] == "settle"][0]
    assert settle["avg_price"] == 6.3 and settle["clv"] == pytest.approx(6.3 / 5.0 - 1)
    assert "reduced the price for a non-runner" in settle["error"] and "matched at 7.00" in settle["error"]
    assert settle["pnl"] == pytest.approx(-41.66 + 56.23)                       # what Betfair paid, as before
    assert s.summary()["stake_weighted_clv"] == pytest.approx(0.26)


def test_the_owners_commission_stake_and_limits():
    """The owner, 2 Oct. Betfair charges the account 2% of each race's net winnings: on 1 Oct the settled result at 2%
    met the account's balance to the penny (+GBP188.19; 5% gave 178.62). The number of bets is not limited (a cap of
    250 stopped seven backs on 1 Oct). The owner, 7 Oct: GBP400 to win (GBP250 until then), GBP300 a bet, no limit on
    the day's stakes and no stop time: "We should just trade if we think the price is right" (test_the_owners_window_*).
    The owner, 9 Oct: the GBP4,000 day limit back (test_the_owners_rule_from_9_oct_*). The owner, 17 Oct: GBP200 a
    horse (test_the_owners_staking_from_17_oct_*)."""
    assert LIVE.commission == 0.02
    assert LIVE.limits.max_bets_per_day >= 1_000_000
    assert LIVE.limits.max_daily_turnover == 4000.0
    assert LIVE.limits.max_stake == 200.0 and LIVE.target == 400.0          # GBP300 a bet until 17 Oct


def test_a_failed_read_of_the_settled_bets_never_stops_the_day():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    s, clock = _session(_Client(), [_race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.step(clock())
    s.x.data._books["1.7"] = _closed("1.7", winner=2)
    s.x.data.cleared_fail = True
    clock.t = off + timedelta(minutes=10)
    s.step(clock())                                                # no exception: the race waits
    assert s.state.stopped == "" and not s.positions[("1.7", 1)].settled


def _old_rows():
    """The first live day's ledger as the evening job finds it: a back, its lay at SP, and a settlement written from
    the delayed feed, which had no SP, so the lay counted as nothing (strings, as read from the CSV)."""
    base = {k: "" for k in LEDGER_FIELDS}
    common = {"mode": "live", "market_id": "1.263045597", "venue": "Kempton", "off": "19:00", "selection_id": "85907638",
              "runner": "Elan Dor"}
    return [
        {**base, **common, "ts": "2026-09-30T17:31:49Z", "event": "back", "asked": "8.62", "matched": "8.62",
         "avg_price": "30.0", "bet_id": "445070659999", "status": "SUCCESS"},
        {**base, **common, "ts": "2026-09-30T17:31:49Z", "event": "trade_out", "asked": "249.98", "matched": "8.62",
         "avg_price": "30.0", "bet_id": "445070660000", "status": "PENDING", "hedged": "True",
         "hedge_liability": "249.98"},
        {**base, **common, "ts": "2026-09-30T18:08:42Z", "event": "settle", "matched": "8.62", "avg_price": "30.0",
         "hedged": "True", "hedge_liability": "249.98", "result": "WINNER", "pnl_back": "249.98", "pnl_lay": "0.0",
         "pnl": "249.98"},
        {**base, **common, "ts": "2026-09-30T18:08:42Z", "event": "commission", "selection_id": "0", "runner": "",
         "commission": "12.5", "pnl": "-12.5"},
    ]


def _paid(mid="1.263045597"):
    """Betfair's record of that race: the winner's back paid 249.98, its lay at SP (21.0) cost 249.98. The bet ids
    are the ledger's (the references are left off: the ids alone must find them)."""
    return [{"marketId": mid, "selectionId": 85907638, "side": "BACK", "betId": "445070659999", "orderType": "LIMIT",
             "priceMatched": 30.0, "sizeSettled": 8.62, "profit": 249.98},
            {"marketId": mid, "selectionId": 85907638, "side": "LAY", "betId": "445070660000",
             "orderType": "MARKET_ON_CLOSE", "priceMatched": 21.0, "sizeSettled": 12.5, "profit": -249.98}]


def test_a_day_settled_without_its_lays_is_settled_again_from_betfairs_record():
    data = _Data(_Client(), markets=[], books={}, cleared=_paid())       # the closed market is off the catalogue
    s = Session(PaperExchange(data), pd.DataFrame(columns=["market_id", "selection_id", "predicted_bfsp"]),
                _live_cfg(), date(2026, 9, 30), clock=lambda: datetime(2026, 9, 30, 21, 45, tzinfo=UTC))
    s.mode = "live"
    s.restore(_old_rows(), [])
    assert [r["event"] for r in s.ledger] == ["back", "trade_out", "unsettled", "unsettled"]
    assert s.state.settled_pnl == 0.0 and not s.positions[("1.263045597", 85907638)].settled
    assert s.markets["1.263045597"].venue == "Kempton"                  # course and off kept from the ledger
    s.settle_all()
    settle = [r for r in s.ledger if r["event"] == "settle"]
    assert len(settle) == 1 and settle[0]["pnl"] == 0.0 and settle[0]["bsp"] == 21.0 and settle[0]["off"] == "19:00"
    assert settle[0]["clv"] == pytest.approx(30.0 / 21.0 - 1)
    assert s.summary()["settled_pnl"] == 0.0 and s.summary()["races_settled"] == 1
    # the next evening's job takes the day up again: settled from Betfair's record, it stays settled
    again = Session(PaperExchange(data), pd.DataFrame(columns=["market_id", "selection_id", "predicted_bfsp"]),
                    _live_cfg(), date(2026, 9, 30))
    again.mode = "live"
    again.restore([{k: ("" if v is None else v) for k, v in r.items()} for r in s.ledger], [])
    again.settle_all()
    assert len([r for r in again.ledger if r["event"] == "settle"]) == 1 and again.state.settled_pnl == 0.0


def test_the_evening_job_settles_the_live_day_from_betfairs_record(monkeypatch, tmp_path):
    import csv as _csv
    import auto_trade
    for k in ("BETFAIR_USERNAME", "BETFAIR_PASSWORD", "BETFAIR_APP_KEY"):
        monkeypatch.setenv(k, "x")
    ledger = tmp_path / "ledger_live_2026-09-30.csv"
    with ledger.open("w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        w.writeheader()
        w.writerows(_old_rows())
    data = _Data(_Client(), markets=[], books={}, cleared=_paid())
    monkeypatch.setattr(auto_trade, "BetfairData", lambda recorder=None: data)
    sent = []
    monkeypatch.setattr(auto_trade, "publish", lambda *a, **k: None)
    monkeypatch.setattr(auto_trade, "running_totals", lambda mode: None)
    monkeypatch.setattr(auto_trade, "email", lambda summary, races=None, totals=None: sent.append((summary, races)))
    out = auto_trade.main(["--live", "--settle", "--date", "2026-09-30", "--out", str(tmp_path)])
    assert out["settled_pnl"] == 0.0 and out["races_settled"] == 1 and sent and sent[0][0]["settled_pnl"] == 0.0
    assert [(r["off"], r["venue"], r["winner"], r["pnl"]) for r in sent[0][1]] == [("19:00", "Kempton", "Elan Dor", 0.0)]
    with ledger.open() as f:
        events = [r["event"] for r in _csv.DictReader(f)]
    assert events == ["back", "trade_out", "unsettled", "unsettled", "settle", "commission"]


def test_the_settled_bets_are_read_page_by_page_and_only_read():
    class Pages:
        def __init__(self):
            self.calls = []

        def _api_call(self, method, params):
            self.calls.append((method, params))
            if params["fromRecord"] == 0:
                return {"clearedOrders": [{"betId": "1"}], "moreAvailable": True}
            return {"clearedOrders": [{"betId": "2"}], "moreAvailable": False}
    c = Pages()
    got = BetfairData(client=c).cleared(["1.5", "1.6"])
    assert [o["betId"] for o in got] == ["1", "2"]
    assert c.calls[0] == ("listClearedOrders", {"betStatus": "SETTLED", "marketIds": ["1.5", "1.6"],
                                                "fromRecord": 0, "recordCount": 1000})
    with pytest.raises(ValueError):
        BetfairData(client=c)._read("placeOrders", {})


# ---------------------------------------------------------------- the evening email

def test_the_email_shows_each_race_and_the_running_total(monkeypatch):
    import io as _io
    import json as _json
    import auto_trade
    rows = [
        {"event": "settle", "market_id": "1.1", "venue": "Kempton", "off": "19:00", "runner": "A", "matched": "10.0",
         "result": "LOSER", "clv": "0.5", "pnl": "8.0"},
        {"event": "settle", "market_id": "1.1", "venue": "Kempton", "off": "19:00", "runner": "B", "matched": "30.0",
         "result": "WINNER", "clv": "0.1", "pnl": "0.0"},
        {"event": "commission", "market_id": "1.1", "venue": "Kempton", "off": "19:00", "pnl": "-0.4"},
        {"event": "unsettled", "market_id": "1.2", "venue": "Kempton", "off": "19:30", "matched": "9", "pnl": "99"},
        {"event": "settle", "market_id": "1.3", "venue": "Kempton", "off": "20:00", "runner": "C", "matched": "5.0",
         "result": "LOSER", "clv": "", "pnl": "-5.0"},
        {"event": "commission", "market_id": "1.3", "venue": "Kempton", "off": "20:00", "pnl": "0"},
    ]
    races = auto_trade.race_lines(rows)
    assert [(r["off"], r["horses"], r["staked"], r["winner"], r["pnl"]) for r in races] == [
        ("19:00", 2, 40.0, "B", 7.6), ("20:00", 1, 5.0, "", -5.0)]
    assert races[0]["clv"] == pytest.approx((0.5 * 10 + 0.1 * 30) / 40) and races[1]["clv"] is None

    class S3:
        def list_objects_v2(self, **kw):
            return {"Contents": [{"Key": "trading/live/2026-09-30/summary.json"},
                                 {"Key": "trading/live/2026-09-30/ledger.csv"},
                                 {"Key": "trading/live/2026-10-01/summary.json"}], "IsTruncated": False}

        def get_object(self, Bucket, Key):
            day = Key.split("/")[2]
            got = {"2026-09-30": {"bets_matched": 38, "turnover": 548.99, "settled_pnl": 37.47},
                   "2026-10-01": {"bets_matched": 10, "turnover": 100.0, "settled_pnl": -2.5}}[day]
            return {"Body": _io.BytesIO(_json.dumps(got).encode())}
    tot = auto_trade.running_totals("live", s3=S3())
    assert tot == {"since": "2026-09-30", "days": 2, "bets": 48, "staked": pytest.approx(648.99),
                   "pnl": pytest.approx(34.97)}

    sent = []
    import ultra_betting.reporting.daily_report as dr
    monkeypatch.setattr(dr, "send_email_report", lambda html, subject=None: sent.append((html, subject)))
    summary = {"mode": "live", "day": "2026-10-01", "bets_matched": 10, "turnover": 100.0, "races_settled": 2,
               "settled_pnl": -2.5, "stake_weighted_clv": 0.2}
    auto_trade.email(summary, races=races, totals=tot)
    html, subject = sent[0]
    assert "19:00 Kempton" in html and "+7.60" in html and "+20.0%" in html and "Since 2026-09-30: 2 days" in html
    assert subject == "Ashcroft live trading 2026-10-01: settled -2.50 on GBP100.00 (10 bets), CLV +20.0%"
    auto_trade.email({**summary, "stake_weighted_clv": None})       # no CLV yet, no races: still sent
    assert sent[1][1].endswith("CLV n/a")


# ---------------------------------------------------------------- short of funds (1 Oct: the morning's exposure)

class _Short(_Client):
    """Betfair refusing every order as a whole for want of funds while `short`, as it did from 10:19 UK on 1 Oct."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.short = True

    def _api_call(self, method, params):
        if method == "placeOrders" and self.short:
            self.calls.append((method, params))
            return {"status": "FAILURE", "errorCode": "INSUFFICIENT_FUNDS",
                    "instructionReports": [{"status": "FAILURE", "errorCode": "ERROR_IN_ORDER"}]}
        return super()._api_call(method, params)


class _Funded(_Data):
    def __init__(self, *a, funds=None, **kw):
        super().__init__(*a, **kw)
        self.available, self.reads = funds, 0

    def funds(self):
        self.reads += 1
        return None if self.available is None else {"available": self.available, "exposure": -1490.84}


def test_a_refused_order_keeps_betfairs_own_reason():
    x = LiveExchange(_Data(_Short()))
    assert x.back("1.5", 7, 10.0, 20.0, "ash10017").error == "INSUFFICIENT_FUNDS (ERROR_IN_ORDER)"
    assert x.lay_at_bsp("1.5", 7, 250.0, "ash10017x").error == "INSUFFICIENT_FUNDS (ERROR_IN_ORDER)"
    why = LiveExchange._reason
    assert why({"errorCode": "PROCESSED_WITH_ERRORS"}, {"errorCode": "INVALID_BET_SIZE"}, "-") == \
        "INVALID_BET_SIZE (PROCESSED_WITH_ERRORS)"
    assert why({"errorCode": "MARKET_SUSPENDED"}, {}, "-") == "MARKET_SUSPENDED"
    assert why({}, {"errorCode": "ERROR_IN_ORDER"}, "-") == "ERROR_IN_ORDER"
    assert why({}, {}, "EXPIRED") == "EXPIRED"


def _orders(c):
    return [p["instructions"][0] for m, p in c.calls if m == "placeOrders"]


def test_short_of_funds_the_day_holds_and_trades_again_when_the_funds_are_back():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Short()
    market, book, preds = _race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    data = _Funded(c, [market], {"1.7": book}, funds=1.0)
    clock = _Clock(datetime(2026, 10, 1, 8, 0, tzinfo=UTC))
    s = Session(LiveExchange(data), preds, _live_cfg(), DAY, clock=clock, sleep=lambda _: None)
    s.load_markets()
    s.step(clock())                                             # refused: the account's funds are short
    assert len(_orders(c)) == 1 and s.hold_until == clock() + timedelta(minutes=5)
    for minute in range(1, 5):                                  # held: nothing more is sent
        clock.t = datetime(2026, 10, 1, 8, minute, tzinfo=UTC)
        s.step(clock())
    assert len(_orders(c)) == 1
    clock.t = datetime(2026, 10, 1, 8, 5, tzinfo=UTC)          # GBP1 back: still short, held again
    s.step(clock())
    assert len(_orders(c)) == 1 and s.hold_until == clock() + timedelta(minutes=5)
    c.short, data.available = False, 30.0                       # a race run, a deposit: the funds are back
    clock.t = datetime(2026, 10, 1, 8, 10, tzinfo=UTC)
    s.step(clock())
    back, lay = _orders(c)[1:]
    assert back["limitOrder"]["size"] == 30.0                   # no more than the account has
    assert lay["marketOnCloseOrder"]["liability"] == pytest.approx(30.0 * 6.0, abs=0.01)
    clock.t = datetime(2026, 10, 1, 8, 11, tzinfo=UTC)          # the funds read are spent: held, nothing sent
    s.step(clock())
    assert len(_orders(c)) == 3 and s.hold_until is not None
    out = s.summary()
    assert out["backs_refused"] == {"INSUFFICIENT_FUNDS (ERROR_IN_ORDER)": 1} and out["held_for_funds"] == 2
    assert out["horses_held_for_funds"] == 1 and out["horses_held_never_backed"] == 0   # held, then backed
    again = Session(LiveExchange(data), preds, _live_cfg(), DAY, clock=clock, sleep=lambda _: None)
    again.restore(s.ledger, [market])                           # the settling run: it never held, the ledger did
    restored = again.summary()
    assert restored["held_for_funds"] == 0 and restored["horses_held_for_funds"] == 1
    skips = [r["error"] for r in s.ledger if r["event"] == "skip"]
    assert skips and set(skips) == {"held: the account's funds are short"}


def test_funds_too_low_for_a_layable_fill_hold_the_day_rather_than_skip_the_horse():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Short()
    market, book, preds = _race("1.7", off, [4.6, 2.3, 3.6, 6.0], [2.8, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    data = _Funded(c, [market], {"1.7": book}, funds=2.5)      # GBP2.50 at 4.6 wins 9.00: not enough to lay
    clock = _Clock(datetime(2026, 10, 1, 8, 0, tzinfo=UTC))
    s = Session(LiveExchange(data), preds, _live_cfg(), DAY, clock=clock, sleep=lambda _: None)
    s.load_markets()
    s.step(clock())                                             # refused, held
    c.short = False
    clock.t = datetime(2026, 10, 1, 8, 5, tzinfo=UTC)
    s.step(clock())                                             # GBP2.50 back: too little to lay, so held again
    assert len(_orders(c)) == 1 and s.hold_until == clock() + timedelta(minutes=5)
    data.available = 500.0
    clock.t = datetime(2026, 10, 1, 8, 10, tzinfo=UTC)
    s.step(clock())
    assert [o["side"] for o in _orders(c)] == ["BACK", "BACK", "LAY"] and _orders(c)[1]["limitOrder"]["size"] == 69.44


def test_funds_that_cannot_be_read_hold_the_day_for_five_minutes_only():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Short()
    market, book, preds = _race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    data = _Funded(c, [market], {"1.7": book}, funds=None)
    clock = _Clock(datetime(2026, 10, 1, 8, 0, tzinfo=UTC))
    s = Session(LiveExchange(data), preds, _live_cfg(), DAY, clock=clock, sleep=lambda _: None)
    s.load_markets()
    s.step(clock())
    c.short = False
    clock.t = datetime(2026, 10, 1, 8, 5, tzinfo=UTC)
    s.step(clock())                                             # tried again: Betfair's answer decides
    assert [o["side"] for o in _orders(c)] == ["BACK", "BACK", "LAY"] and s.hold_until is None
    assert _orders(c)[1]["limitOrder"]["size"] == 41.66        # the full stake: no funds were read to cap it


def test_a_back_too_small_to_lay_at_the_sp_is_never_sent_and_a_fill_is_always_one_it_can_lay():
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Client()
    s, clock = _session(c, [_race("1.7", off, [4.6, 2.3, 3.6, 6.0], [2.8, 2.6, 4.2, 8.0], [500, 900, 800, 300])])
    s.step(clock())
    back = _orders(c)[0]["limitOrder"]
    assert back["size"] == 69.44 and back["minFillSize"] == 2.78   # GBP2.78 at 4.6 wins GBP10, the least laid at SP
    c2 = _Client()
    market, book, preds = _race("1.7", off, [4.6, 2.3, 3.6, 6.0], [2.8, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    book.runners[1] = Quote(1, back=[(4.6, 2.27)], lay=[(4.8, 500.0)], traded=500)   # GBP2.27 on offer: wins 8.17
    s2, clock2 = _session(c2, [(market, book, preds)])
    s2.step(clock2())
    assert not _orders(c2)
    assert [r["error"] for r in s2.ledger if r["event"] == "skip"] == ["too small to lay at the SP (winnings under GBP10)"]


def test_the_live_summary_carries_the_accounts_funds_at_the_start_and_the_end(monkeypatch, tmp_path):
    import csv as _csv
    import auto_trade
    for k in ("BETFAIR_USERNAME", "BETFAIR_PASSWORD", "BETFAIR_APP_KEY"):
        monkeypatch.setenv(k, "x")
    ledger = tmp_path / "ledger_live_2026-09-30.csv"
    with ledger.open("w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        w.writeheader()
        w.writerows(_old_rows())
    data = _Funded(_Client(), markets=[], books={}, cleared=_paid(), funds=1520.0)
    monkeypatch.setattr(auto_trade, "BetfairData", lambda recorder=None: data)
    monkeypatch.setattr(auto_trade, "publish", lambda *a, **k: None)
    monkeypatch.setattr(auto_trade, "running_totals", lambda mode: None)
    monkeypatch.setattr(auto_trade, "email", lambda summary, races=None, totals=None: None)
    out = auto_trade.main(["--live", "--settle", "--date", "2026-09-30", "--out", str(tmp_path)])
    assert out["funds_start"] == {"available": 1520.0, "exposure": -1490.84}
    assert out["funds_end"] == out["funds_start"] and data.reads == 2


def _public_run(monkeypatch, tmp_path, *argv, **funds):
    """A live run of auto_trade.main on a toy account and a toy S3: (the summary, what went to S3, the summary e-mailed)."""
    import auto_trade
    for k in ("BETFAIR_USERNAME", "BETFAIR_PASSWORD", "BETFAIR_APP_KEY"):
        monkeypatch.setenv(k, "x")
    monkeypatch.setenv("TRADING_LIVE", "yes")
    data, puts, sent = _Funded(_Client(), funds=funds.get("available", 1520.37)), {}, []
    data.recorder = None

    class S3:
        def put_object(self, Bucket, Key, Body):
            puts[Key] = Body.decode()
    monkeypatch.setattr(auto_trade, "_s3", lambda **k: S3())
    monkeypatch.setattr(auto_trade, "BetfairData", lambda recorder=None: data)
    monkeypatch.setattr(auto_trade, "read_ledger", lambda *a, **k: [])
    monkeypatch.setattr(auto_trade, "load_predictions", lambda *a, **k: pd.DataFrame(
        {"market_id": ["1.1"], "selection_id": [1], "predicted_bfsp": [3.0]}))
    monkeypatch.setattr(auto_trade.signal, "signal", lambda *a: None)
    monkeypatch.setattr(auto_trade, "running_totals", lambda mode: None)
    monkeypatch.setattr(auto_trade, "email", lambda summary, races=None, totals=None: sent.append(summary))
    out = auto_trade.main(["--live", "--date", "2026-10-01", "--out", str(tmp_path), *argv])
    return out, puts, sent[0]


@pytest.mark.parametrize("argv", [["--until", "05:00"], ["--settle"]])
def test_the_accounts_amounts_go_to_s3_and_the_email_and_never_to_the_public_log_or_artifact(
        monkeypatch, tmp_path, caplog, capfd, argv):
    """26 Dec 2026: the repository's runs are public, their logs and out/trading/ (live-trade.yml's artifact) with them."""
    caplog.set_level("INFO")
    out, puts, mailed = _public_run(monkeypatch, tmp_path, *argv)
    shown = caplog.text + "".join(capfd.readouterr()) + "".join(f.read_text() for f in tmp_path.rglob("*") if f.is_file())
    assert "Summary:" in shown and list(tmp_path.glob("summary_live_*.json"))
    assert not [x for x in ("1520", "1,520", "1490", "1,490", "funds_start", "funds_end") if x in shown]
    if "--settle" not in argv:
        assert "Account funds: under the day's limit" in shown      # how it stands, in words
    job = "settle" if "--settle" in argv else "trade"
    private = [k for k in puts if k.startswith(f"trading/private/live/2026-10-01/funds_{job}_")]
    assert len(private) == 1 and "1520.37" in puts[private[0]] and "-1490.84" in puts[private[0]]
    day = {k: v for k, v in puts.items() if k.startswith("trading/live/")}      # the evening queries print these files
    assert "trading/live/2026-10-01/summary.json" in day and not [k for k, v in day.items() if "1520" in v or "1490" in v]
    assert mailed["funds_start"]["available"] == mailed["funds_end"]["available"] == out["funds_end"]["available"] == 1520.37


def test_a_trading_run_says_it_has_started_even_when_the_funds_could_not_be_read(monkeypatch):
    import auto_trade
    puts = {}
    monkeypatch.setattr(auto_trade, "_s3", lambda **k: type("S3", (), {"put_object": lambda s, Bucket, Key, Body: puts.update({Key: Body})})())
    for job in ("trade", "settle"):
        auto_trade.keep_funds(date(2027, 1, 16), "live", f"funds_{job}_045012.json", None, None, [])
    assert list(puts) == ["trading/private/live/2027-01-16/funds_trade_045012.json"]     # pipeline/retrained.py started


def test_how_the_account_stands_is_said_in_words():
    import auto_trade
    said = [auto_trade.funds_words(f, LIVE.limits) for f in ({"available": 4000.0}, {"available": 3999.99}, {}, None)]
    assert said[0] == "enough for the day" and "some horses may wait" in said[1] and said[2] == said[3] == "not read"
    assert not any(ch.isdigit() for ch in "".join(said))


def test_a_hold_for_funds_prints_no_amount_and_keeps_what_it_read(caplog):
    caplog.set_level("INFO")
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    c = _Short()
    market, book, preds = _race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    data = _Funded(c, [market], {"1.7": book}, funds=1.37)
    clock = _Clock(datetime(2026, 10, 1, 8, 0, tzinfo=UTC))
    s = Session(LiveExchange(data), preds, _live_cfg(), DAY, clock=clock, sleep=lambda _: None)
    s.load_markets()
    s.step(clock())                                             # refused: held
    c.short, data.available = False, 31.73
    clock.t += timedelta(minutes=5)
    s.step(clock())                                             # the money is back
    assert "Short of funds (INSUFFICIENT_FUNDS" in caplog.text and "Trading again: the account has the funds" in caplog.text
    assert not [x for x in ("1.37", "31.73", "1490") if x in caplog.text]
    assert [f["available"] for f in s.funds_seen][:2] == [1.37, 31.73] and s.funds_seen[0]["at"] == "2026-10-01T08:00:00Z"


# ---------------------------------------------------------------- the kill switch, with real orders (26 Dec 2026)

class _Stop:
    """S3 as the kill switch reads it: "404" (no STOP), "there", or an error code that is no answer."""

    def __init__(self, says="404"):
        self.says = says

    def head_object(self, Bucket, Key):
        from botocore.exceptions import ClientError
        assert Key == "trading/STOP"
        if self.says != "there":
            raise ClientError({"Error": {"Code": self.says, "Message": "toy"}}, "HeadObject")


def _switched(monkeypatch, c, races, says="404"):
    import auto_trade
    s3 = _Stop(says)
    monkeypatch.setattr(auto_trade, "_s3", lambda **k: s3)
    clock = _Clock(datetime(2026, 10, 1, 8, 0, tzinfo=UTC))
    markets, books, preds = zip(*races)
    data = _Data(c, markets, {b.market_id: b for b in books})
    s = Session(LiveExchange(data), pd.concat(preds, ignore_index=True), _live_cfg(), DAY, clock=clock,
                sleep=lambda _: None, kill=auto_trade.kill_switch(None, clock=clock))
    s.load_markets()
    return s, clock, s3


def _value(mid):
    return _race(mid, datetime(2026, 10, 1, 13, 30, tzinfo=UTC), [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0],
                 [500, 900, 800, 300])


def _sent(c):
    return [(p["marketId"], p["instructions"][0]["side"]) for m, p in c.calls if m == "placeOrders"]


def test_no_bet_goes_on_until_the_kill_switch_has_been_read_once(monkeypatch):
    c = _Client()
    s, clock, _ = _switched(monkeypatch, c, [_value("1.7")])            # S3 as on any day: no STOP there
    s.step(clock())
    assert _sent(c) == [("1.7", "BACK"), ("1.7", "LAY")]                # the first minute's bets, as ever
    c = _Client()
    s, clock, s3 = _switched(monkeypatch, c, [_value("1.7")], says="403")
    s.step(clock())
    assert _sent(c) == [] and [r["error"] for r in s.ledger] == ["held: the kill switch cannot be read"]
    s3.says = "404"
    clock.t += timedelta(minutes=1)
    s.step(clock())
    assert _sent(c) == [("1.7", "BACK"), ("1.7", "LAY")] and not s.state.stopped


def test_a_switch_unread_for_three_minutes_holds_new_bets_only_and_the_day_goes_on(monkeypatch, caplog):
    class Lays(_Client):
        refuse = True

        def _api_call(self, method, params):
            if method == "placeOrders" and self.refuse and params["instructions"][0]["side"] == "LAY":
                self.calls.append((method, params))
                return {"status": "FAILURE", "errorCode": "MARKET_SUSPENDED", "instructionReports": [{"status": "FAILURE"}]}
            return super()._api_call(method, params)
    c = Lays()
    s, clock, s3 = _switched(monkeypatch, c, [_value("1.7"), _value("1.8"), _value("1.9")])
    books = s.x.data._books
    books["1.8"].status = books["1.9"].status = "SUSPENDED"

    def minute():
        n = len(_sent(c))
        s.step(clock())
        clock.t += timedelta(minutes=1)
        return _sent(c)[n:]
    assert minute() == [("1.7", "BACK"), ("1.7", "LAY")]                # 08:00: backed, its lay at SP refused
    s3.says, books["1.8"].status = "SlowDown", "OPEN"
    assert minute() == [("1.7", "LAY"), ("1.8", "BACK"), ("1.8", "LAY")]   # 08:01: a blip stops nothing
    minute()                                                            # 08:02
    books["1.9"].status, c.refuse = "OPEN", False
    assert minute() == [("1.7", "LAY"), ("1.8", "LAY")]                 # 08:03: no new back; the open lays at SP still go
    assert all(p.hedged for p in s.positions.values()) and minute() == []
    assert not s.state.stopped
    s3.says = "404"
    assert minute() == [("1.9", "BACK"), ("1.9", "LAY")]                # read again: the day goes on
    assert [caplog.text.count(x) for x in ("could not be read", "New backs and top-ups held", "is read again")] == [1, 1, 1]


def test_the_races_run_are_settled_while_the_switch_cannot_be_read(monkeypatch):
    c = _Client()
    s, clock, s3 = _switched(monkeypatch, c, [_value("1.7")])
    s.step(clock())
    s3.says = "403"
    clock.t = datetime(2026, 10, 1, 13, 40, tzinfo=UTC)
    s.x.data._cleared = [_settled("1.7", 1, "BACK", -41.66, 7.0, 41.66), _settled("1.7", 1, "LAY", 62.49, 5.0, 62.49)]
    s.step(clock())
    assert s.blind and [r["pnl"] for r in s.ledger if r["event"] == "settle"] == [20.83]


def test_a_stop_set_while_the_minutes_orders_go_on_stops_the_rest_of_them(monkeypatch):
    class Slow(_Client):                                                # the owner's STOP lands during the first order
        def _api_call(self, method, params):
            if method == "placeOrders":
                clock.t += timedelta(seconds=40)
                s3.says = "there"
            return super()._api_call(method, params)
    c = Slow()
    s, clock, s3 = _switched(monkeypatch, c, [_value("1.7"), _value("1.8")])
    s.step(clock())
    assert _sent(c) == [("1.7", "BACK"), ("1.7", "LAY")] and s.state.stopped == "kill switch"
    s3.says = "404"                                                     # taken away again: the session's stop stands
    clock.t += timedelta(minutes=2)
    s.step(clock())
    assert len(_sent(c)) == 2


def test_the_summary_scores_the_bets_entered_by_11_apart_from_the_later_ones():
    s = Session(LiveExchange(_Data(_Client())), pd.DataFrame(columns=["market_id", "selection_id", "predicted_bfsp"]),
                _live_cfg(), DAY)
    s.ledger += [
        {"event": "back", "market_id": "1.1", "selection_id": 1, "ts": "2026-10-01T08:30:00Z", "matched": 10.0},
        {"event": "back", "market_id": "1.1", "selection_id": 1, "ts": "2026-10-01T10:30:00Z", "matched": 5.0},
        {"event": "back", "market_id": "1.2", "selection_id": 2, "ts": "2026-10-01T13:00:00Z", "matched": 20.0},
        {"event": "settle", "market_id": "1.1", "selection_id": 1, "matched": 15.0, "clv": 0.10},
        {"event": "settle", "market_id": "1.2", "selection_id": 2, "matched": 20.0, "clv": -0.05},
    ]
    out = s.summary()
    # a horse is scored by its first back: 09:30 UK for the first (topped up at 11:30), 14:00 UK for the second
    assert out["staked_entered_by_11_uk"] == 15.0 and out["clv_entered_by_11_uk"] == 0.10
    assert out["staked_entered_after_11_uk"] == 20.0 and out["clv_entered_after_11_uk"] == -0.05
    assert out["stake_weighted_clv"] == round((15 * 0.10 - 20 * 0.05) / 35, 4)


def test_the_owners_window_runs_to_15_minutes_before_each_off():
    """The owner, 1 Oct, and again 7 Oct ("Let's not stop. We should just trade if we think the price is right"): every
    race until 15 minutes before its off; from 05:15 UK since 5 Nov ("Trade from 05:15", the timing study timing-1104;
    06:15 from 12 Oct, "predictions at 04:00 UTC, trading at 05:15 UTC"; 08:00 until then); and from 5 Nov no new bet
    after 10:00 UK (the owner, 4 Nov: "stop betting after 10am"; ledger live-by-hour-1104)."""
    assert LIVE.trade_from == "05:15" and LIVE.trade_until == "10:00" and LIVE.stop_before_off == 15
    race = [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300]
    off = datetime(2026, 10, 1, 9, 30, tzinfo=UTC)                  # 10:30 UK
    c = _Client()
    s, clock = _session(c, [_race("1.7", off, *race)])
    clock.t = datetime(2026, 10, 1, 8, 14, tzinfo=UTC)              # 09:14 UK, 76 minutes before: on
    s.step(clock())
    assert [o["side"] for o in _orders(c)] == ["BACK", "LAY"]
    c2 = _Client()
    s2, clock2 = _session(c2, [_race("1.7", off, *race)])
    clock2.t = datetime(2026, 10, 1, 9, 15, tzinfo=UTC)             # 15 minutes before: no more bets
    s2.step(clock2())
    assert not _orders(c2)


def test_no_new_bet_after_10_but_the_session_stays_to_lay_and_settle():
    """The owner, 4 Nov 2026: "stop betting after 10am, save this for other strategies" (ledger live-by-hour-1104: from
    10:00 UK the backs closed at about 0% after the non-runners' cuts). A back at 09:59 UK, none at 10:01; the scheduled
    session still runs to 21:35 so a lay at the SP that did not go through is sent again and every race settles."""
    from pathlib import Path
    race = [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300]
    off = datetime(2026, 11, 5, 14, 0, tzinfo=UTC)                   # GMT: UK time is UTC
    for t, want in ((datetime(2026, 11, 5, 9, 59, tzinfo=UTC), ["BACK", "LAY"]),
                    (datetime(2026, 11, 5, 10, 1, tzinfo=UTC), [])):
        c = _Client()
        s, clock = _session(c, [_race("1.7", off, *race)])
        clock.t = t
        s.step(clock())
        assert [o["side"] for o in _orders(c)] == want, t
    wf = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "live-trade.yml").read_text()
    assert "UNTIL=21:35" in wf


def test_the_owners_morning_from_12_oct_predictions_at_0400_and_trading_at_0515_utc():
    """The owner, 12 Oct: "predictions at 04:00 UTC, trading at 05:15 UTC". The session opens its window at 05:15 UK
    from 5 Nov (the owner: "Trade from 05:15"; 06:15 until then): from the session's start in GMT, at 06:17 UK (the
    05:17 UTC start) in summer time; the predictions run first, and the night's price archive leaves the runner free."""
    from pathlib import Path

    import yaml
    wf = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    on = lambda name: (lambda s: s.get("on", s.get(True)))(yaml.safe_load((wf / name).read_text()))
    # 03:00 UTC from 14 Nov (the owner, 13 Nov: "move predictions to 03:00 UTC"; the runners price the card more slowly)
    assert [c["cron"] for c in on("predict.yml")["schedule"]] == ["0 3 * * *"]
    assert [c["cron"] for c in on("live-trade.yml")["schedule"]] == ["15 5 * * *", "25 22 * * *"]   # settle 22:25 from 25 Oct
    assert LIVE.trade_from == "05:15"


def test_the_owners_window_from_5_nov_opens_at_0515_uk():
    """The owner, 4 Nov ("Trade from 05:15"; the timing study, ledger timing-1104: the books before 06:15 closed at
    15.7% after the cuts on the GMT days): a back at 05:16 UK, none at 05:14."""
    assert LIVE.trade_from == "05:15"
    race = [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300]
    off = datetime(2026, 11, 5, 13, 0, tzinfo=UTC)                   # GMT: UK time is UTC
    c = _Client()
    s, clock = _session(c, [_race("1.8", off, *race)])
    clock.t = datetime(2026, 11, 5, 5, 14, tzinfo=UTC)
    s.step(clock())
    assert not _orders(c)
    clock.t = datetime(2026, 11, 5, 5, 16, tzinfo=UTC)
    s.step(clock())
    assert [o["side"] for o in _orders(c)] == ["BACK", "LAY"]


def test_the_owners_staking_from_17_oct_a_floor_and_a_lower_cap():
    """The owner, 17 Oct ("implement these changes"): the review of 30 Sep - 17 Oct and the replay of 1-15 Oct
    (research queries strategy_review_1017, stake_scheme_replay_1017) found the to-win stakes put the most money on the
    short prices, whose CLV is the weakest, and a few pounds on the long prices, the best band; to win GBP400 with a
    GBP15 floor a horse, GBP200 at most, and top-ups to the stake at the price now made GBP5,776 against the rule's
    GBP4,950. So: at least GBP15 a horse, at most GBP200, to win GBP400 between."""
    assert LIVE.stake_floor == 15.0 and LIVE.limits.max_stake == 200.0 and LIVE.target == 400.0
    assert LIVE.topup_to == "stake"
    views = _views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    cfg = _live_cfg()
    cfg.stake_floor, cfg.limits.max_stake = LIVE.stake_floor, LIVE.limits.max_stake
    for target, stake in ((30.0, 15.0), (400.0, 400.0 / 6.0), (2000.0, 200.0)):   # under the floor, between, over the cap
        cfg.target = target
        got = plan_race(views, cfg, 4000)
        assert [d.selection_id for d in got] == [1] and got[0].target == pytest.approx(stake)


@pytest.mark.parametrize("topup_to,ask", [("stake", 8.34), ("winnings", None)])
def test_the_owners_top_ups_from_17_oct_fill_to_the_stake_at_the_price_now(topup_to, ask):
    # backed at 7.0 for GBP41.66 (to win 249.96); the price is now 6.0, still value: to win 250 at 6.0 is GBP50, so
    # the top-up to the stake backs GBP8.34 more, while the top-up to the winnings has nothing left to win
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    held = [{"marketId": "1.7", "selectionId": 1, "side": "BACK", "orderType": "LIMIT", "sizeMatched": 41.66,
             "averagePriceMatched": 7.0, "customerOrderRef": "ash10011"},
            {"marketId": "1.7", "selectionId": 1, "side": "LAY", "orderType": "MARKET_ON_CLOSE",
             "bspLiability": 249.96, "customerOrderRef": "ash10011x"}]
    c = _Client(orders=held)
    cfg = _live_cfg()
    cfg.topup_to = topup_to
    s, clock = _session(c, [_race("1.7", off, [6.0, 2.3, 3.6, 6.0], [3.5, 2.6, 4.2, 8.0], [500, 900, 800, 300])],
                        cfg)
    s.sync(s.x.orders(["1.7"]))
    s.step(clock())
    backs = [p["instructions"][0] for m, p in c.calls if m == "placeOrders"
             and p["instructions"][0]["selectionId"] == 1 and p["instructions"][0]["side"] == "BACK"]
    if ask is None:
        assert not backs
    else:
        assert len(backs) == 1 and backs[0]["limitOrder"]["size"] == pytest.approx(ask, abs=0.01)


def test_the_config_refuses_an_unknown_top_up_mode():
    with pytest.raises(ValueError):
        tc.load_config("trading/config_live.json", env={}, overrides={"topup_to": "result"})


def test_the_owners_guard_from_20_oct_never_backs_under_the_predicted_bfsp():
    """The owner, 20 Oct ("implement the guard now"): never back, first back or top-up, where the best back is under
    the model's own predicted BFSP (min_move 0: ln(best back / predicted BFSP) >= 0). Research query below_model_1020:
    2% of the money of 10-19 Oct went in under the model's price, the top-ups among it at -1.8% CLV, those after a
    thin top price at -29%."""
    assert LIVE.min_move == 0.0
    views = _views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    cfg = _live_cfg()
    assert [d.selection_id for d in plan_race(views, cfg, 4000)] == [1]            # 7.0 over the model's 4.0: backed
    cfg.min_move = 0.0
    assert [d.selection_id for d in plan_race(views, cfg, 4000)] == [1]            # still over the model's price
    cfg.min_move = float(np.log(7.0 / 4.0)) + 0.01                                 # a bar the 7.0 does not reach
    assert plan_race(views, cfg, 4000) == []
    under = _views([7.0, 2.3, 3.6, 6.0], [7.5, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    cfg.min_move = 0.0
    assert 1 not in [d.selection_id for d in plan_race(under, cfg, 4000)]             # 7.0 under the 7.5: never


def _ladder_session(cfg, levels):
    """A race whose value horse (1: our price 4.0, the best back 7.0) offers `levels` to back."""
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    market, book, preds = _race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    book.runners[1].back = list(levels)
    c = _Client()
    s, clock = _session(c, [(market, book, preds)], cfg)
    s.step(clock())
    backs = [p["instructions"][0] for m, p in c.calls if m == "placeOrders"
             and p["instructions"][0]["side"] == "BACK" and p["instructions"][0]["selectionId"] == 1]
    return backs, s


def _ladder_prices(cfg):
    views = _views([7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300],
                   lays=[round(b * 1.04, 2) for b in [7.0, 2.3, 3.6, 6.0]])
    d = plan_race(views, cfg, 4000)[0]
    p2, p3 = round(1.06 / d.p_pool, 2), round(0.99 / d.p_pool, 2)   # expected CLV +6% and -1% at their own prices
    assert 4.0 < p3 < p2 < 7.0
    return p2, p3


def test_the_owners_ladder_from_21_oct_takes_the_levels_still_at_the_bar():
    """The owner, 20 Oct ("implement the ladder"): one order takes the levels below the best back while they are still
    at expected CLV >= the bar at their own price and over the guard. Replayed through this code 12-18 Oct
    (blend-ladder-replay-1020): CLV x stake GBP2,388 against GBP2,131 at the best back only, ahead on every day."""
    assert LIVE.ladder is True and LIVE.clv_bar == 0.03 and LIVE.min_move == 0.0
    cfg = _live_cfg()
    cfg.ladder = True
    p2, p3 = _ladder_prices(cfg)
    backs, s = _ladder_session(cfg, [(7.0, 10.0), (p2, 15.0), (p3, 500.0)])
    assert len(backs) == 1
    assert backs[0]["limitOrder"]["price"] == p2                       # down to the last level at the bar, no further
    assert backs[0]["limitOrder"]["size"] == pytest.approx(25.0)       # the money on the two levels taken
    row = [r for r in s.ledger if r["event"] == "back" and r["selection_id"] == 1][0]
    assert row["best_back"] == 7.0 and f"ladder to {p2:g}" in row["reason"]


def test_without_the_ladder_the_order_is_at_the_best_back_and_its_money():
    cfg = _live_cfg()
    p2, p3 = _ladder_prices(cfg)
    backs, _ = _ladder_session(cfg, [(7.0, 10.0), (p2, 15.0), (p3, 500.0)])
    assert len(backs) == 1 and backs[0]["limitOrder"]["price"] == 7.0 and backs[0]["limitOrder"]["size"] == 10.0


def test_the_ladder_stops_at_the_owners_guard():
    cfg = _live_cfg()
    cfg.ladder = True
    p2, p3 = _ladder_prices(cfg)
    cfg.min_move = float(np.log(p2 / 4.0)) + 0.01                      # the second level under the guard, 7.0 over it
    backs, _ = _ladder_session(cfg, [(7.0, 10.0), (p2, 15.0), (p3, 500.0)])
    assert len(backs) == 1 and backs[0]["limitOrder"]["price"] == 7.0 and backs[0]["limitOrder"]["size"] == 10.0


def test_the_owners_max_price_from_21_oct_is_200():
    """The owner, 20 Oct ("set the max price to 200", after research query longshots_1020, ledger longshots-1020):
    nothing backed over 200. 30 Sep - 19 Oct the 200-1000 band was 8 horses, GBP29 at -5.1% CLV, and a back's lay at the
    SP there can outrun the SP's money: GBP15 at 1000 lays GBP14,985 of liability, and on 19 Oct only GBP5,239 of SP lay
    liability was matched in that market. 21-200 made +GBP933 at +9.5% to +26.7%."""
    import copy
    assert LIVE.limits.max_price == 200.0
    views = _views([250.0, 2.0, 3.0, 6.0], [100.0, 2.1, 3.0, 6.0], [0, 0, 0, 0])
    wide = copy.deepcopy(LIVE)
    wide.limits.max_price = 1000.0
    assert 1 in [d.selection_id for d in plan_race(views, wide, 4000)]          # value at 250 under the old cap
    assert 1 not in [d.selection_id for d in plan_race(views, LIVE, 4000)]      # never over 200


@pytest.mark.parametrize("fills, topped_up", [(3, True), (4, False)])
def test_the_owners_max_topups_from_22_nov_is_3(fills, topped_up):
    """The owner, 21 Nov 2026 ("Cap 3 top ups per horse", after ledger phase5-reductions-1119: after the non-runners'
    reductions the 1st top-up made +6.07%, the 2nd +3.88%, the 3rd +1.94%, the 4th +0.43%, the 5th -1.46%): a horse
    takes its first back and at most 3 top-ups (5 from 22 Oct, "cap the top-ups at 5"). The count comes from
    Betfair's own record of the day's orders, so a session that starts again keeps it."""
    assert LIVE.max_topups == 3
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    each = round(41.66 / fills, 2)
    held = [{"marketId": "1.7", "selectionId": 1, "side": "BACK", "orderType": "LIMIT", "sizeMatched": each,
             "averagePriceMatched": 7.0, "customerOrderRef": "ash10011"} for _ in range(fills)]
    held.append({"marketId": "1.7", "selectionId": 1, "side": "LAY", "orderType": "MARKET_ON_CLOSE",
                 "bspLiability": round(each * fills * 6.0, 2), "customerOrderRef": "ash10011x"})
    c = _Client(orders=held)
    cfg = _live_cfg()
    cfg.topup_to, cfg.max_topups = "stake", 3
    s, clock = _session(c, [_race("1.7", off, [6.0, 2.3, 3.6, 6.0], [3.5, 2.6, 4.2, 8.0], [500, 900, 800, 300])],
                        cfg)
    s.sync(s.x.orders(["1.7"]))
    assert s.positions[("1.7", 1)].fills == fills
    s.step(clock())
    backs = [p["instructions"][0] for m, p in c.calls if m == "placeOrders"
             and p["instructions"][0]["selectionId"] == 1 and p["instructions"][0]["side"] == "BACK"]
    assert bool(backs) is topped_up


def test_a_restarted_session_counts_the_fills_from_its_ledger():
    cfg = _live_cfg()
    off = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)
    race = _race("1.7", off, [7.0, 2.3, 3.6, 6.0], [4.0, 2.6, 4.2, 8.0], [500, 900, 800, 300])
    s, clock = _session(_Client(), [race], cfg)
    s.step(clock())
    assert s.positions[("1.7", 1)].fills == 1
    again, _ = _session(_Client(), [race], cfg)
    again.restore([dict(r) for r in s.ledger] * 3, [race[0]])                  # the same back read three times over
    assert again.positions[("1.7", 1)].fills == 3


def test_the_config_refuses_a_negative_top_up_cap():
    with pytest.raises(ValueError):
        tc.load_config("trading/config_live.json", env={}, overrides={"max_topups": -1})

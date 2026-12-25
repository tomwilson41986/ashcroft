"""The lay book's trader (desk/live_lay_book.py) on made-up books, a made-up day (tests/test_strategy_arms.py's
fixture) and a stand-in for Betfair: these check the code. Nothing here reaches the exchange or S3, and nothing is
evaluated on these numbers."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from desk import live_lay_book as L
from desk import envelope, registry
from desk.algos.lay_book import LayBook
from desk.risk import Intent, RiskKernel, _open_worst
from desk.session import DeskSession
from research.arms import core
from tests.test_strategy_arms import A, B, DAY, MID, _book, day  # noqa: F401  (the fixture)
from trading.exchange import Book, Market, Quote

UTC = timezone.utc
T0 = datetime(2026, 11, 2, 6, 20, tzinfo=UTC)                          # 06:20 UK, the off at 13:00
ENV = {"LAY_BOOK_LIVE": "yes", "LAY_BOOK_LIABILITY": "40", "LAY_BOOK_DAY_LIABILITY": "400",
       "LAY_BOOK_DAILY_LOSS": "200", "LAY_BOOK_FUNDS_RESERVE": "1000",
       # made up, wide enough to bind nowhere: the owner has set none (desk/envelope.py)
       "DESK_BANKROLL": "20000", "DESK_DAILY_LOSS": "10000", "DESK_SPORT_SHARE": "horse_racing=1.0", "DESK_RESERVE": "0",
       "DESK_PILOT_BUDGET": "10000", "DESK_MAX_MARKET_EXPOSURE": "10000"}


def _reg(stage="paper", **limits):
    s = L.strategy()
    return registry._strategy({**s.raw, "stage": stage, "limits": {**s.raw["limits"], **limits},
                               "approved": {**s.raw["approved"], "stage": stage}})


class Missing(Exception):
    response = {"Error": {"Code": "404"}}


class S3:
    def __init__(self):
        self.objects, self.down = {}, False

    def head_object(self, Bucket, Key):
        if self.down:
            raise ConnectionError("S3 unreachable")
        if Key not in self.objects:
            raise Missing()

    def get_object(self, Bucket, Key):
        import io
        self.head_object(Bucket, Key)
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket, Key, Body):
        self.objects[Key] = Body


class Betfair:
    """Its own record of the orders, and the replies it is told to give. ``script``: what to do with each order in
    turn: "ok", "partial:<size>", "expired", "refuse:<code>", "timeout" / "drop" (the reply is unclear / never comes;
    the order is held), "timeout-none" / "drop-none" (and the order is not held)."""

    def __init__(self, script=(), funds=5000.0):
        self.script, self.held, self.placed, self.settled = list(script), [], [], []
        self.funds, self.read_fails, self.n = funds, False, 0

    def login(self):
        pass

    def account_funds(self):
        return {"availableToBetBalance": self.funds}

    def _api_call(self, method, params):
        if method == "listCurrentOrders":
            if self.read_fails:
                raise ConnectionError("no route")
            refs = params.get("customerOrderRefs")
            got = [o for o in self.held if o["marketId"] in params["marketIds"]
                   and (not refs or o["customerOrderRef"] in refs)]
            return {"currentOrders": [dict(o) for o in got], "moreAvailable": False}
        assert method == "placeOrders", method
        ins = params["instructions"][0]
        assert len(params["instructions"]) == 1
        self.placed.append(ins)
        self.n += 1
        do = self.script.pop(0) if self.script else "ok"
        limit = ins["orderType"] == "LIMIT"
        if do.startswith("refuse"):
            return {"status": "FAILURE", "errorCode": "ERROR_IN_ORDER", "instructionReports": [
                {"status": "FAILURE", "errorCode": do.split(":")[1]}]}
        if do == "expired":
            return {"status": "SUCCESS", "instructionReports": [
                {"status": "SUCCESS", "sizeMatched": 0.0, "orderStatus": "EXPIRED"}]}
        size = float(do.split(":")[1]) if do.startswith("partial") else (ins["limitOrder"]["size"] if limit else 0.0)
        bet = f"BET{self.n}"
        if not do.endswith("-none"):
            self.held.append({"betId": bet, "marketId": params["marketId"], "selectionId": ins["selectionId"],
                              "side": ins["side"], "orderType": ins["orderType"], "sizeMatched": size,
                              "customerOrderRef": ins["customerOrderRef"],
                              "averagePriceMatched": ins["limitOrder"]["price"] if limit else 0.0,
                              "bspLiability": 0.0 if limit else ins["marketOnCloseOrder"]["liability"]})
        if do.startswith("drop"):
            raise TimeoutError("read timed out")
        if do.startswith("timeout"):
            return {"status": "TIMEOUT", "instructionReports": [{"status": "TIMEOUT"}]}
        rep = {"status": "SUCCESS", "betId": bet, "sizeMatched": size}
        if limit:
            rep["averagePriceMatched"] = ins["limitOrder"]["price"]
        return {"status": "SUCCESS", "instructionReports": [rep]}


class Data:
    def __init__(self, bf, D, books=None):
        self.client, self.D, self._b = bf, D, books or {MID: _book(0)}
        self.cleared_rows = []

    def login(self):
        pass

    def markets(self, *a, **k):
        return list(self.D.markets)

    def books(self, ids, with_sp=False):
        return {i: self._b[i] for i in ids if i in self._b}

    def funds(self):
        return {"available": self.client.funds}

    def cleared(self, ids):
        return list(self.cleared_rows)


class Rig:
    def __init__(self, D, bf=None, env=ENV, stage="pilot", start=T0, s3=None, books=None, **k):
        self.bf, self.s3 = bf or Betfair(), s3 or S3()
        self.t = start
        core.set_plan_cfg(core.make_cfg(clv_draws=2000), reset=True)
        self.x = L.LiveLayExchange(Data(self.bf, D, books))
        self.x._reread_waits = ()
        self.mail = []
        store = L.Store(self.s3)
        self.s = L.LayBookSession(self.x, D.preds, core.make_cfg(clv_draws=2000), D.day, reg=_reg(stage),
                                  limits=L.limits_from_env(env)[0], desk=envelope.from_env(env)[0], stop=L.stop_switch(store, every=0),
                                  clock=lambda: self.t, sleep=self._sleep, alert=lambda a, b: self.mail.append(a), **k)
        self.s.load_markets()

    def _sleep(self, _):
        self.t += timedelta(minutes=1)

    def step(self, n=1):
        for _ in range(n):
            self.s.step(self.t)
            self.t += timedelta(minutes=1)

    def sides(self):
        return [i["side"] for i in self.bf.placed]


# ------------------------------------------------------------------------------------------------- the switches

def test_real_orders_need_the_switch_every_limit_and_the_stage():
    pilot, paper = _reg("pilot"), _reg("paper")
    assert L.real_orders(ENV, pilot) == (True, "")
    assert not L.real_orders(ENV, paper)[0] and "stage paper" in L.real_orders(ENV, paper)[1]
    assert not L.real_orders({**ENV, "LAY_BOOK_LIVE": "no"}, pilot)[0]
    for v in L.LIMIT_VARS.values():
        for bad in ("", "abc", "nan", "inf", "-5", "£40", None):
            assert not L.real_orders({**ENV, v: bad}, pilot)[0], (v, bad)
    assert L.limits_from_env({**ENV, "LAY_BOOK_FUNDS_RESERVE": "0"})[0].reserve == 0
    assert L.limits_from_env({**ENV, "LAY_BOOK_LIABILITY": "0"})[0] is None
    assert L.limits_from_env({**ENV, "LAY_BOOK_LIABILITY": "401", "LAY_BOOK_DAILY_LOSS": "500"})[0] is None
    assert L.limits_from_env({**ENV, "LAY_BOOK_DAILY_LOSS": "39"})[0] is None


def test_as_shipped_it_is_on_paper():
    assert L.strategy().stage == "paper" and not L.real_orders(ENV)[0]
    s = L.strategy()
    assert s.live_switch == L.SWITCH and set(L.STOP_KEYS) == set(s.stop_keys)
    assert L.real_orders({})[0] is False


def test_real_orders_never_run_on_a_paper_kernel(day):
    with pytest.raises(ValueError):
        Rig(day, stage="paper")
    with pytest.raises(ValueError):
        Rig(day, env={})
    r = Rig(day)
    assert r.s.kernel.paper is False and r.s.kernel.envelope.reserve == 1000
    assert isinstance(r.s.kernel, RiskKernel)


def test_the_floor_and_cap_scale_with_the_owners_liability(day):
    reg = _reg().params
    p = L.limits_from_env(ENV)[0].params(reg)
    assert p["stake_floor"] == pytest.approx(1.5) and p["max_stake"] == pytest.approx(20) and p["min_stake"] == 2
    full = L.limits_from_env({**ENV, "LAY_BOOK_LIABILITY": "400", "LAY_BOOK_DAY_LIABILITY": "4000",
                              "LAY_BOOK_DAILY_LOSS": "4000"})[0]
    assert full.params(reg) == reg
    # GBP30 a horse at 20.0: the stake would be GBP1.58, under Betfair's GBP2, so the horse is dropped, not rounded up
    small = LayBook(**L.Limits(30, 300, 300, 0).params(reg))
    target = min(max(30 / 19, small.p["stake_floor"]), small.p["max_stake"])
    assert target < small.p["min_stake"]


# ------------------------------------------------------------------------------------------------------ the orders

def test_a_lay_is_fill_or_kill_and_each_fill_is_closed_at_the_sp(day):
    r = Rig(day)
    r.step()
    lay, back = r.bf.placed
    assert lay["side"] == "LAY" and lay["orderType"] == "LIMIT" and lay["selectionId"] == B
    assert lay["limitOrder"]["timeInForce"] == "FILL_OR_KILL" and lay["limitOrder"]["minFillSize"] >= 2
    size = lay["limitOrder"]["size"]
    assert size * (lay["limitOrder"]["price"] - 1) <= 40 + 1e-9 and size <= 20
    assert back == {"selectionId": B, "handicap": 0, "side": "BACK", "orderType": "MARKET_ON_CLOSE",
                    "customerOrderRef": back["customerOrderRef"], "marketOnCloseOrder": {"liability": size}}
    refs = [i["customerOrderRef"] for i in r.bf.placed]
    assert len(set(refs)) == 2 and all(x.startswith("dlb1102-") and not x.startswith("ash") for x in refs)
    r.step(3)                                                          # the horse is full: nothing more
    assert len(r.bf.placed) == 2 and not r.s.unclosed() and not r.s.alarms


def test_a_partial_fill_is_closed_for_what_matched_and_topped_up(day):
    r = Rig(day, Betfair(["partial:5.5"]))
    r.step()
    assert r.bf.placed[1]["marketOnCloseOrder"]["liability"] == 5.5
    r.step()
    assert r.sides() == ["LAY", "BACK"] * 2
    laid = 5.5 + r.bf.placed[2]["limitOrder"]["size"]
    assert laid == pytest.approx(20) and not r.s.unclosed()


def test_an_expired_lay_leaves_nothing_and_is_not_a_lost_reply(day):
    r = Rig(day, Betfair(["expired"]))
    r.step()
    assert r.sides() == ["LAY"] and not r.s.halted and not r.s.lays


@pytest.mark.parametrize("how", ["timeout", "drop"])
def test_a_lost_reply_to_a_lay_is_settled_from_betfairs_record(day, how):
    r = Rig(day, Betfair([how]))
    r.step(3)
    assert r.sides() == ["LAY", "BACK"] and not r.s.unclosed() and not r.s.halted
    assert r.bf.placed[1]["marketOnCloseOrder"]["liability"] == r.bf.placed[0]["limitOrder"]["size"]


def test_an_unknown_lay_stops_the_day_and_is_closed_if_it_turns_up(day):
    bf = Betfair(["timeout-none"])
    r = Rig(day, bf)
    r.step(3)
    assert r.sides() == ["LAY"] and r.s.halted and r.mail               # never sent twice
    ins = bf.placed[0]                                                 # Betfair shows it minutes later
    bf.held.append({"betId": "LATE", "marketId": MID, "selectionId": B, "side": "LAY", "orderType": "LIMIT",
                    "sizeMatched": 7.0, "averagePriceMatched": 2.02, "customerOrderRef": ins["customerOrderRef"]})
    r.step(2)
    assert r.sides() == ["LAY", "BACK"] and bf.placed[1]["marketOnCloseOrder"]["liability"] == 7.0


def test_a_lay_with_no_reply_and_an_unreadable_record_is_unknown(day):
    r = Rig(day, Betfair(["drop"]))
    real = r.x.orders
    r.x.orders = lambda ids, refs=None: real(ids) if refs is None else (_ for _ in ()).throw(ConnectionError("x"))
    r.step()
    assert r.s.halted and r.sides() == ["LAY"]
    r.step()                                                           # the next read of the record finds and closes it
    assert r.sides() == ["LAY", "BACK"]


def test_a_refused_close_is_retried_each_minute_with_an_alarm_and_no_new_lay(day):
    r = Rig(day, Betfair(["partial:5", "refuse:INSUFFICIENT_FUNDS", "refuse:INSUFFICIENT_FUNDS", "ok"]))
    r.step()
    assert r.mail and "close refused" in r.mail[0] and r.s.unclosed() == {(MID, B): 5.0}
    r.step()
    assert r.sides() == ["LAY", "BACK", "BACK"]                         # the close alone, no lay
    r.step()
    assert r.sides()[:4] == ["LAY", "BACK", "BACK", "BACK"] and not r.s.to_close(r.t)
    assert len(r.mail) == 1 and any(x["event"] == "alarm_cleared" for x in r.s.rows)


def test_a_close_of_unknown_state_is_not_sent_again_at_once(day):
    r = Rig(day, Betfair(["ok", "timeout-none"]))
    r.step(4)
    assert r.sides() == ["LAY", "BACK"] and r.s.halted and "close unknown" in r.mail[0]
    assert r.s.summary()["unclosed"] and r.s.summary()["close_unknown"]


@pytest.mark.parametrize("how", ["timeout", "drop"])
def test_a_lost_reply_to_a_close_is_settled_from_betfairs_record(day, how):
    r = Rig(day, Betfair(["ok", how]))
    r.step(3)
    assert r.sides() == ["LAY", "BACK"] and not r.s.unclosed() and not r.s.halted


def test_a_refused_close_is_retried_until_the_off_and_then_told(day):
    r = Rig(day, Betfair(["ok"] + ["refuse:BET_ACTION_ERROR"] * 1000))
    out = r.s.run(datetime(2026, 11, 2, 20, 0, tzinfo=UTC))
    n = r.sides().count("BACK")
    assert n == int((datetime(2026, 11, 2, 13, 0, tzinfo=UTC) - T0).total_seconds() / 60)   # 06:20 to 12:59
    assert r.sides().count("LAY") == 1 and out["unclosed"] and any("left unclosed" in m for m in r.mail)


# --------------------------------------------------------------------------------------------- STOP, funds, record

@pytest.mark.parametrize("key", L.STOP_KEYS)
def test_each_stop_object_stops_new_lays(day, key):
    s3 = S3()
    s3.objects[key] = b"x"
    r = Rig(day, s3=s3)
    r.step(2)
    assert not r.bf.placed
    del s3.objects[key]
    r.step()
    assert r.sides() == ["LAY", "BACK"]


def test_an_unreadable_stop_means_no_new_lay_but_never_stops_a_close(day):
    s3 = S3()
    r = Rig(day, Betfair(["partial:5", "refuse:X", "ok"]), s3=s3)
    r.step()
    s3.down = True
    r.step(3)
    assert r.sides() == ["LAY", "BACK", "BACK"] and not r.s.unclosed()
    assert any("could not be read" in x["reason"] for x in r.s.rows if x["event"] == "stopped")


def test_the_funds_reserve_is_left_for_the_live_trader(day):
    r = Rig(day, Betfair(funds=1000.0))
    r.step()
    assert not r.bf.placed
    r = Rig(day, Betfair(funds=1010.0))                                # GBP10 free, for the lay and its close
    r.step()
    lay = r.bf.placed[0]["limitOrder"]
    assert 0 < lay["size"] * lay["price"] <= 10
    r = Rig(day)
    r.x.data.funds = lambda: None                                      # not read: no order
    r.step()
    assert not r.bf.placed


def test_the_daily_loss_caps_the_open_lays(day):
    r = Rig(day, env={**ENV, "LAY_BOOK_LIABILITY": "10", "LAY_BOOK_DAY_LIABILITY": "100", "LAY_BOOK_DAILY_LOSS": "14"})
    r.s.lays["old"] = {"mid": "1.800", "sid": 5, "size": 4.0, "price": 3.0, "ref": "dlb1102-x", "settled": True,
                       "profit": -8.0}
    r.step()
    lay = r.bf.placed[0]["limitOrder"]
    assert lay["size"] * (lay["price"] - 1) <= 6 + 1e-9                 # GBP14 a day, GBP8 of it lost


def test_no_order_while_betfairs_record_cannot_be_read(day):
    bf = Betfair()
    bf.read_fails = True
    r = Rig(day, bf)
    r.step(4)
    assert not bf.placed and any("record unread" in m for m in r.mail)
    bf.read_fails = False
    r.step()
    assert r.sides() == ["LAY", "BACK"]


def test_a_restart_takes_the_positions_from_betfair_and_does_not_lay_again(day):
    bf = Betfair()
    first = Rig(day, bf)
    first.step()
    again = Rig(day, bf, start=T0 + timedelta(minutes=5))
    again.step(3)
    assert len(bf.placed) == 2 and not again.s.unclosed()
    assert again.s.algo.fills == {(MID, B): 1} and again.s.algo.matched[(MID, B)] == pytest.approx(20)
    assert again.s.algo.day_liability_used == pytest.approx(first.s.algo.day_liability_used)
    assert again.s.kernel.state.positions["horse-lay-book"]


def test_a_restart_closes_a_lay_the_last_session_left_open(day):
    bf = Betfair(["partial:5"])
    Rig(day, bf).step()
    bf.held.pop()                                                      # it died before its close
    r = Rig(day, bf, start=T0 + timedelta(minutes=5))
    r.step()
    assert bf.placed[2]["side"] == "BACK" and bf.placed[2]["marketOnCloseOrder"]["liability"] == 5
    refs = [i["customerOrderRef"] for i in bf.placed]
    assert len(set(refs)) == len(refs)                                 # a reference is never used twice


def test_a_restart_after_an_unknown_order_stays_stopped(day):
    bf = Betfair(["timeout-none"])
    first = Rig(day, bf)
    first.step()
    rows = L.read_rows(L.ledger_bytes(first.s.rows))
    r = Rig(day, bf, start=T0 + timedelta(minutes=5))
    r.s.restore(rows)
    r.step(3)
    assert len(bf.placed) == 1 and r.s.halted


def test_settled_lays_count_against_the_day_after_a_restart(day):
    r = Rig(day)
    r.x.data.cleared_rows = [
        {"betId": "1", "marketId": MID, "selectionId": B, "side": "LAY", "sizeSettled": 20.0, "priceMatched": 2.02,
         "profit": -20.4, "customerOrderRef": "dlb1102-1.900-12-1"}]
    r.step()
    assert not r.bf.placed and r.s.settled_net == pytest.approx(-20.4)
    assert r.s.kernel.state.settled["horse-lay-book"] == pytest.approx(-20.4)


def test_the_live_traders_horse_is_never_laid(day):
    bf = Betfair()
    bf.held.append({"betId": "9", "marketId": MID, "selectionId": B, "side": "BACK", "sizeMatched": 40.0,
                    "averagePriceMatched": 2.0, "customerOrderRef": f"ash1102{B}"})
    r = Rig(day, bf)
    r.step(3)
    assert not bf.placed and r.s.summary()["not_laid_live_trader_backed"] == 1
    assert not r.s.lays and not r.s.closes                             # and its orders are never taken for ours


def test_nothing_is_laid_outside_the_window_or_near_the_release(day):
    for start in (datetime(2026, 11, 2, 5, 0, tzinfo=UTC), datetime(2026, 11, 2, 10, 1, tzinfo=UTC)):
        r = Rig(day, start=start)
        r.step()
        assert not r.bf.placed
    r = Rig(day, release=T0 + timedelta(minutes=10))
    r.step()
    assert not r.bf.placed
    day.markets[0].start = T0 + timedelta(minutes=14)                   # 15 minutes before the off at the latest
    r = Rig(day)
    r.step()
    assert not r.bf.placed


def test_the_session_ends_by_the_release_time(day):
    r = Rig(day, release=T0 + timedelta(minutes=30), bf=Betfair(["ok"] + ["refuse:X"] * 100))
    r.s.run(datetime(2026, 11, 2, 21, 30, tzinfo=UTC))
    assert r.t <= T0 + timedelta(minutes=30) and any("left unclosed" in m for m in r.mail)


# ----------------------------------------------------------------------------------------------------------- paper

def _paper(D, s3=None):
    cfg = core.make_cfg(clv_draws=2000)
    core.set_plan_cfg(core.make_cfg(clv_draws=2000), reset=True)
    data = core.ReplayData(D)
    x, t = L.PaperLayExchange(data), [core.session_start(D, "win")]
    s = L.LayBookSession(x, D.preds, cfg, D.day, reg=_reg(), clock=lambda: t[0], sleep=lambda _: None,
                         alert=lambda *a: None)
    with core.shared_plans():
        s.load_markets()
        while t[0] <= D.starts[MID] + timedelta(minutes=5):
            data.now = t[0]
            s.step(t[0])
            t[0] += timedelta(minutes=1)
    return s


def test_the_paper_choices_are_the_desk_sessions(day):
    core.set_plan_cfg(core.make_cfg(clv_draws=2000), reset=True)
    policy = {"algos": [LayBook(**_reg().params)], "registry": [_reg()], "envelope": None, "_D": day}
    _, desk, _ = core.run_session(day, DeskSession, core.make_cfg(clv_draws=2000), policy, core.session_start(day, "win"))
    want = [(r["market_id"], r["selection_id"], r["matched"], r["avg_price"]) for r in desk.desk_rows
            if r["event"] == "intent" and (r.get("matched") or 0) > 0]
    s = _paper(day)
    got = [(r["market_id"], r["selection_id"], r["matched"], r["avg_price"]) for r in s.rows
           if r["event"] == "lay" and r["matched"] > 0]
    assert want and got == want
    assert not s.unclosed() and s.mode == "paper" and s.kernel.paper is True


def test_the_paper_lay_keeps_what_it_took_taken(day):
    x = L.PaperLayExchange(Data(Betfair(), day))
    x.books([MID])
    f = x.lay(MID, B, 2.04, 400, "dlb1102-a")
    assert (f.matched, f.avg_price) == (400, pytest.approx((300 * 2.02 + 100 * 2.04) / 400, abs=1e-4))
    x.data._b = {MID: _book(0)}                                        # the same offer in the next book
    assert x.books([MID])[MID].runners[B].lay == [(2.04, 100.0)]
    assert not hasattr(x, "_place")


# ------------------------------------------------------------------------------------------------------ settlement

def _closed(result, bsp=2.5):
    return {MID: Book(MID, "CLOSED", False, None, {B: Quote(B, status=result, bsp=bsp)}, True)}


def _rows(day, closed_too=True):
    rows = [{"ts": "t", "mode": "paper", "event": "lay", "market_id": MID, "selection_id": B, "side": "LAY",
             "matched": 20.0, "avg_price": 2.02, "bet_id": "p1", "status": "SUCCESS", "ref": "dlb1102-a-1"}]
    if closed_too:
        rows.append({"event": "close", "market_id": MID, "selection_id": B, "side": "BACK", "asked": 20.0,
                     "status": "PENDING", "bet_id": "p2", "ref": "dlb1102-a-2c"})
    return rows


@pytest.mark.parametrize("result,want", [("WINNER", 0.98 * 20 * (2.5 - 2.02)), ("LOSER", 0.0), ("REMOVED", 0.0)])
def test_the_paper_settlement_pays_stake_times_bsp_less_the_lay_price(day, result, want):
    x = L.PaperLayExchange(Data(Betfair(), day, _closed(result)))
    rows, s = L.settle_rows(_rows(day), x, DAY, "paper", 0.02, T0)
    assert s["net"] == pytest.approx(want, abs=0.011) and not s["left_unclosed"]
    if result != "REMOVED":
        assert s["clv"] == pytest.approx(1 - 2.02 / 2.5, abs=1e-4)
    assert L.settle_rows(L.read_rows(L.ledger_bytes(rows)), x, DAY, "paper", 0.02, T0)[1] == s      # safe to rerun


def test_the_live_settlement_is_betfairs_and_flags_a_lay_left_unclosed(day):
    data = Data(Betfair(), day, _closed("LOSER"))
    data.cleared_rows = [{"betId": "1", "marketId": MID, "selectionId": B, "side": "LAY", "sizeSettled": 20.0,
                          "priceMatched": 2.02, "profit": 20.0, "customerOrderRef": "dlb1102-a-1"},
                         {"betId": "7", "marketId": MID, "selectionId": B, "side": "BACK", "sizeSettled": 40.0,
                          "priceMatched": 2.0, "profit": -40.0, "customerOrderRef": f"ash1102{B}"}]
    x = L.PaperLayExchange(data)
    rows, s = L.settle_rows(_rows(day, closed_too=False), x, DAY, "live", 0.02, T0)
    assert s["net"] == pytest.approx(19.6) and len(s["left_unclosed"]) == 1      # the ash bet is not ours
    data.cleared_rows.append({"betId": "2", "marketId": MID, "selectionId": B, "side": "BACK", "sizeSettled": 20.0,
                              "priceMatched": 2.5, "profit": -20.0, "customerOrderRef": "dlb1102-a-2c"})
    _, s = L.settle_rows(_rows(day), x, DAY, "live", 0.02, T0)
    assert s["net"] == 0 and not s["left_unclosed"] and s["clv"] == pytest.approx(1 - 2.02 / 2.5, abs=1e-4)


def test_the_settlement_is_written_beside_the_ledger(day, monkeypatch):
    s3 = S3()
    store = L.Store(s3)
    key = f"lay_book/paper/{DAY}/"
    s3.objects[key + "ledger.csv"] = L.ledger_bytes(_rows(day))
    out = L.settle(DAY, "paper", store, L.PaperLayExchange(Data(Betfair(), day, _closed("WINNER"))), 0.02, T0)
    assert json.loads(s3.objects[key + "summary.json"])["settled"]["net"] == out["settled"]["net"]
    assert "no data found" in L.settle(DAY, "live", store, None, 0.02, T0)["note"]


def test_the_close_step_says_so_when_it_cannot_send(day, monkeypatch, capsys):
    s3 = S3()
    s3.objects[f"lay_book/live/{DAY}/ledger.csv"] = L.ledger_bytes(_rows(day, closed_too=False))
    monkeypatch.setattr(L, "Store", lambda: type("S", (), {"get": lambda _, k: s3.objects.get(k)})())
    sent = []
    monkeypatch.setattr(L, "send_email", lambda *a: sent.append(a))
    monkeypatch.delenv("LAY_BOOK_LIVE", raising=False)
    assert L.main(["--close", "--date", str(DAY)]) == 2 and sent and "::error::" in capsys.readouterr().out
    s3.objects.clear()
    assert L.main(["--close", "--date", str(DAY)]) == 0


def test_the_trade_step_end_to_end_on_paper_and_live(day, monkeypatch):
    """main's own path (predictions, markets, ledger, summary) with Betfair and S3 stood in."""
    import trading.exchange as te
    s3, bf = S3(), Betfair()
    real_store = L.Store
    monkeypatch.setattr(L, "Store", lambda: real_store(s3))
    monkeypatch.setattr(te, "BetfairData", lambda **k: Data(bf, day))
    import auto_trade
    monkeypatch.setattr(auto_trade, "load_predictions", lambda *a, **k: day.preds.copy())
    monkeypatch.setattr(L, "send_email", lambda *a: None)
    clock = [T0]
    init = L.LayBookSession.__init__

    def timed(self, *a, **k):
        init(self, *a, **{**k, "clock": lambda: clock[0],
                          "sleep": lambda s: clock.__setitem__(0, clock[0] + timedelta(minutes=20))})
    monkeypatch.setattr(L.LayBookSession, "__init__", timed)
    store = real_store(s3)
    out = L.trade(DAY, False, store, "21:30", None, True, None)
    assert out["mode"] == "paper" and out["lays_matched"] >= 1 and not bf.placed
    assert f"lay_book/paper/{DAY}/ledger.csv" in s3.objects and f"lay_book/paper/{DAY}/summary.json" in s3.objects
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    pilot = _reg("pilot")
    monkeypatch.setattr(L, "strategy", lambda: pilot)
    clock[0] = T0
    out = L.trade(DAY, True, store, "21:30", None, True, None)
    assert out["mode"] == "live" and [i["side"] for i in bf.placed] == ["LAY", "BACK"] and not out["unclosed"]


def test_no_order_route_but_the_kernels():
    """The module sends a lay in one place, after the kernel's check, and imports no other trader's orders."""
    src = open(L.__file__).read()
    assert src.count("self.x.lay(") == 1 and src.count("self.x.back_at_sp(") == 1
    assert src.index("self.kernel.check(") < src.index("self.x.lay(")
    assert "cancelOrders" not in src


# ------------------------------------------------------------- the review's findings, 25 Dec 2026 (made-up books)

BIG = {**ENV, "LAY_BOOK_LIABILITY": "100", "LAY_BOOK_DAY_LIABILITY": "4000", "LAY_BOOK_DAILY_LOSS": "400",
       "LAY_BOOK_FUNDS_RESERVE": "0"}


def _lay_many(r, races, prices):
    """Each horse of each race offered to the real send(), as step() does within one minute."""
    s, off, lp = r.s, r.s.markets[MID].start, r.s.algo.p
    for i in range(races):
        mid = f"1.20000000{i}"
        s.markets[mid] = Market(mid, "Made up", "GB", off, "", {1: "a", 2: "b", 3: "c"})
        for sid, price in enumerate(prices, 1):
            size = min(lp["liability"] / (price - 1), lp["max_stake"])
            s.algo.plan[(mid, sid)] = {"target": size, "offered": 1e4, "limit": price}
            s.send(s.algo, s.markets[mid], Intent("horse-lay-book", mid, sid, "LAY", price, size, price, 0.0, price, .05),
                   r.t)


@pytest.mark.parametrize("prices", [(3.0, 3.0, 3.0), (4.0, 6.0, 9.0)])
def test_the_daily_loss_holds_with_several_horses_laid_in_each_race(day, prices):
    r = Rig(day, Betfair(funds=1e5), env=BIG)
    r.s._tally()
    r.s.kernel.state.funds_available = 1e5
    _lay_many(r, 5, prices)
    lays = list(r.s.lays.values())
    assert len(lays) >= 4 and len(r.s.closes) == len(lays) and not r.s.unclosed()
    assert 390 < r.s.open_liability() <= 400 + 1e-6                     # every open lay at its full liability
    worst = {}
    for o in lays:
        worst[o["mid"]] = max(worst.get(o["mid"], 0), o["size"] * (o["price"] - 1))
    assert _open_worst(r.s.kernel.state.positions["horse-lay-book"]) == pytest.approx(-sum(worst.values()))


def test_a_loss_already_settled_leaves_less_for_the_open_lays(day):
    r = Rig(day, Betfair(funds=1e5), env=BIG)
    r.s.lays["old"] = {"mid": "1.800", "sid": 5, "size": 150.0, "price": 3.0, "ref": "dlb1102-x", "settled": True,
                       "profit": -300.0}
    r.s._tally()
    r.s.kernel.state.funds_available = 1e5
    _lay_many(r, 2, (3.0, 3.0, 3.0))
    assert r.s.open_liability() == pytest.approx(100)


def _kept(day, bf=None, script=()):
    """A session that writes its ledger, and the ledger as the next one reads it."""
    puts = {}
    r = Rig(day, bf or Betfair(script), put=lambda n, b: puts.__setitem__(n, b))
    return r, puts, lambda: L.read_rows(puts["ledger.csv"])


def test_a_restarted_ledger_counts_each_order_once(day):
    first, _, ledger = _kept(day)
    first.step()
    again, _, ledger2 = _kept(day, first.bf)
    again.t = T0 + timedelta(minutes=5)
    again.s.restore(ledger())
    again.s.step(again.t, lay=False)
    again.s.flush()
    rows = ledger2()
    assert [r["event"] for r in rows] == ["lay", "close"] and not L.open_lays(rows) and not again.s.unclosed()
    again.x.data.cleared_rows = [{**o, "sizeSettled": 20.0, "priceMatched": p, "profit": v} for o, p, v in
                                 zip(first.bf.held, (2.02, 2.5), (20.0, -20.0))]
    again.x.data._b = _closed("LOSER")
    out, res = L.settle_rows(rows, again.x, DAY, "live", 0.02, T0)
    assert not res["left_unclosed"] and [r["error"] for r in out if r["event"] == "settle"] == [""]
    # a ledger written before the fix, with the "sync" row beside the lay's own
    old = rows + [{**rows[0], "event": "sync"}]
    assert not L.open_lays(old) and not L.settle_rows(old, again.x, DAY, "live", 0.02, T0)[1]["left_unclosed"]


def test_an_order_only_betfair_knows_of_is_written_once_each_way(day):
    first, _, _ = _kept(day)
    first.step()
    again, _, ledger = _kept(day, first.bf)                            # its ledger was lost
    again.t = T0 + timedelta(minutes=5)
    for _ in range(3):
        again.s.step(again.t, lay=False)
    again.s.flush()
    assert [(r["event"], r["side"]) for r in ledger()] == [("sync", "LAY"), ("sync", "BACK")]
    assert not L.open_lays(ledger())


def test_a_cancelled_run_closes_the_lay_it_is_in_before_it_stops(day):
    r, puts, ledger = _kept(day)
    lay = r.x.lay

    def cancelled(*a, **k):
        f = lay(*a, **k)
        r.s.interrupt("signal 2")                                      # as the handler does, between the two orders
        r.s.interrupt("signal 15")
        return f
    r.x.lay = cancelled
    with pytest.raises(SystemExit):
        r.s.run(T0 + timedelta(hours=1))
    assert r.sides() == ["LAY", "BACK"] and not r.s.unclosed() and not r.mail
    assert [x["event"] for x in ledger()] == ["lay", "close"]


def test_a_run_cancelled_with_a_lay_open_says_so(day):
    r, puts, ledger = _kept(day, script=["ok", "refuse:X", "refuse:X"])

    def sleep(_):
        r.s.interrupt("signal 15")                                     # idle: it stops at once
    r.s.sleep = sleep
    with pytest.raises(SystemExit):
        r.s.run(T0 + timedelta(hours=1))
    assert any("left unclosed" in m for m in r.mail) and "alarm.json" in puts
    r, puts, _ = _kept(day)                                            # any other way out of the order path too
    r.x.back_at_sp = lambda *a: (_ for _ in ()).throw(SystemExit("killed"))
    with pytest.raises(SystemExit):
        r.s.run(T0 + timedelta(hours=1))
    assert any("left unclosed" in m for m in r.mail)


def test_the_closing_alarm_is_sent_on_the_spot(day, monkeypatch):
    sent = []
    monkeypatch.setattr(L, "send_email", lambda *a: sent.append(a))
    r = Rig(day)
    r.s.alert = L.notify
    monkeypatch.setattr(L.threading, "Thread", lambda **k: pytest.fail("on a thread"))
    r.s.alarm(T0, "left unclosed", "made up", MID, B, direct=True)
    assert len(sent) == 1


def test_a_close_betfair_never_shows_is_sent_again_after_five_minutes(day):
    r, _, ledger = _kept(day, script=["ok", "timeout-none"])
    r.step(6)                                                          # unknown at 06:20; first read since, 06:21
    assert r.sides() == ["LAY", "BACK"]
    r.step()
    assert r.sides() == ["LAY", "BACK", "BACK"] and not r.s.unclosed()
    refs = [i["customerOrderRef"] for i in r.bf.placed]
    assert len(set(refs)) == 3
    r.step(5)
    assert len(r.bf.placed) == 3 and r.s.halted and not r.s.summary()["close_unknown"]
    r.s.flush()
    assert not L.unknown_orders(ledger()) and not L.open_lays(ledger())


def test_a_close_is_not_sent_again_while_the_record_cannot_be_read(day):
    r = Rig(day, Betfair(["ok", "timeout-none"]))
    r.step()
    r.bf.read_fails = True
    r.step(20)
    assert r.sides() == ["LAY", "BACK"]
    r.bf.read_fails = False
    r.step(5)
    assert r.sides() == ["LAY", "BACK"]                                 # five minutes of reads, not of silence
    r.step()
    assert r.sides() == ["LAY", "BACK", "BACK"]


def test_a_close_that_turns_up_late_is_known_again(day):
    r, _, ledger = _kept(day, script=["ok", "timeout-none"])
    r.step()
    ins = r.bf.placed[1]
    r.bf.held.append({"betId": "LATE", "marketId": MID, "selectionId": B, "side": "BACK", "orderType": "MARKET_ON_CLOSE",
                      "sizeMatched": 0.0, "bspLiability": 20.0, "customerOrderRef": ins["customerOrderRef"]})
    r.step(10)
    out = r.s.summary()
    assert r.sides() == ["LAY", "BACK"] and not out["unclosed"] and not out["close_unknown"]
    r.s.flush()
    assert not L.open_lays(ledger()) and not L.unknown_orders(ledger())


def test_a_close_betfair_holds_without_its_stake_is_never_sent_twice(day):
    r = Rig(day, Betfair(["ok", "timeout"]))
    r.x._confirm = lambda fill, ref, answered: (setattr(fill, "status", "UNKNOWN"), fill)[1]
    r.step()
    r.bf.held[1]["bspLiability"] = 0.0
    r.step(12)
    assert r.sides() == ["LAY", "BACK"] and r.s.summary()["close_unknown"]


def test_the_session_waits_for_a_close_of_unknown_state_and_a_restart_resends_it(day):
    bf = Betfair(["ok", "timeout-none"])
    r, _, ledger = _kept(day, bf)
    r.s.release = T0 + timedelta(minutes=12)                           # its last lay was two minutes in
    r.s.run(datetime(2026, 11, 2, 21, 30, tzinfo=UTC))
    assert r.sides() == ["LAY", "BACK", "BACK"] and not r.s.unclosed()
    bf = Betfair(["ok", "timeout-none"])
    r, _, ledger = _kept(day, bf)
    r.step()
    again = Rig(day, bf, start=T0 + timedelta(hours=4))
    again.s.restore(ledger())
    out = again.s.run(datetime(2026, 11, 2, 21, 30, tzinfo=UTC), lay=False)
    assert again.sides() == ["LAY", "BACK", "BACK"] and not out["unclosed"] and out["sent_this_run"] == 1


def test_the_close_step_names_an_order_of_unknown_state_when_it_cannot_send(day, monkeypatch, capsys):
    s3, sent = S3(), []
    r, _, ledger = _kept(day, script=["timeout-none"])
    r.step()
    rows = ledger()
    monkeypatch.setattr(L, "send_email", lambda *a: sent.append(a))
    monkeypatch.setattr(L, "LEDGER_RETRY_WAIT", 0)
    real = L.Store
    monkeypatch.setattr(L, "Store", lambda: real(s3))
    monkeypatch.delenv("LAY_BOOK_LIVE", raising=False)
    s3.objects[f"lay_book/live/{DAY}/ledger.csv"] = L.ledger_bytes(rows)
    assert L.main(["--close", "--date", str(DAY)]) == 2
    out = capsys.readouterr().out
    assert MID in out and str(B) in out and "unknown state" in out and "20.00" in out and len(sent) == 1
    s3.down = True                                                      # an unreadable ledger is not "nothing open"
    assert L.main(["--close", "--date", str(DAY)]) == 2 and "could not be read" in capsys.readouterr().out
    s3.down = False
    monkeypatch.setattr(L, "strategy", lambda: (_ for _ in ()).throw(SystemExit("not in the registry")))
    monkeypatch.setenv("LAY_BOOK_LIVE", "yes")
    assert L.main(["--close", "--date", str(DAY)]) == 2 and "not in the registry" in capsys.readouterr().out


def test_a_start_that_fails_is_tried_again_and_told():
    t, told, calls = [T0], [], []

    def sleep(s):
        t[0] += timedelta(seconds=s)

    def flaky():
        calls.append(1)
        if len(calls) < 5:
            raise ConnectionError("no route")
        return "in"
    assert L.insist(flaky, "login", T0 + timedelta(hours=1), told.append, lambda: t[0], sleep) == "in"
    assert len(told) == 1 and "still trying" in told[0]
    calls.clear()
    with pytest.raises(ConnectionError):
        L.insist(lambda: (_ for _ in ()).throw(ConnectionError("x")), "login", T0 + timedelta(hours=2), told.append,
                 lambda: t[0], sleep)
    assert "given up" in told[-1] and t[0] <= T0 + timedelta(hours=2)
    assert max(L.RETRY_WAITS) == L.RETRY_WAITS[-1] >= 300                # the account's login is shared


def test_how_long_to_try_goes_by_the_open_lays():
    end = datetime(2026, 11, 2, 21, 30, tzinfo=UTC)
    lay = {"event": "lay", "side": "LAY", "market_id": MID, "selection_id": B, "matched": 5.0, "ref": "a", "off": "13:00",
           "status": "SUCCESS"}
    assert L.start_deadline([lay], DAY, end, T0) == datetime(2026, 11, 2, 13, 0, tzinfo=UTC)
    assert L.start_deadline([], DAY, end, T0) == T0 + L.RETRY_FOR
    assert L.start_deadline(None, DAY, end, T0) == end


def _stand_in(day, monkeypatch, s3, bf, start=T0):
    """trade()'s own path with Betfair, S3, the predictions and the clock stood in."""
    import auto_trade
    import trading.exchange as te
    pilot, clock, init, sent = _reg("pilot"), [start], L.LayBookSession.__init__, []

    def timed(self, *a, **k):
        init(self, *a, **{**k, "clock": lambda: clock[0],
                          "sleep": lambda s: clock.__setitem__(0, clock[0] + timedelta(minutes=20))})
    monkeypatch.setattr(te, "BetfairData", lambda **k: Data(bf, day))
    monkeypatch.setattr(auto_trade, "load_predictions", lambda *a, **k: day.preds.copy())
    monkeypatch.setattr(L.LayBookSession, "__init__", timed)
    monkeypatch.setattr(L, "strategy", lambda: pilot)
    monkeypatch.setattr(L, "send_email", lambda *a: sent.append(a))
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    return clock, sent


def test_a_close_step_that_cannot_start_names_the_open_lays(day, monkeypatch):
    s3, bf = S3(), Betfair()
    s3.objects[f"lay_book/live/{DAY}/ledger.csv"] = L.ledger_bytes(_rows(day, closed_too=False))
    _, sent = _stand_in(day, monkeypatch, s3, bf)
    bf.login = lambda: (_ for _ in ()).throw(ConnectionError("no route"))
    monkeypatch.setattr(Data, "login", lambda self: self.client.login())
    with pytest.raises(ConnectionError):
        L.trade(DAY, True, L.Store(s3), "21:30", None, False, None)
    assert len(sent) == 1 and f"GBP20.00 laid on {MID} {B}" in sent[0][1]


def test_the_close_step_leaves_the_mornings_summary_alone(day, monkeypatch):
    s3, bf = S3(), Betfair()
    bf.held.append({"betId": "9", "marketId": MID, "selectionId": B, "side": "BACK", "sizeMatched": 40.0,
                    "averagePriceMatched": 2.0, "customerOrderRef": f"ash1102{B}"})
    clock, sent = _stand_in(day, monkeypatch, s3, bf)
    store, at = L.Store(s3), f"lay_book/live/{DAY}/"
    L.trade(DAY, True, store, "21:30", None, True, None)
    morning = s3.objects[at + "summary.json"]
    assert json.loads(morning)["not_laid_live_trader_backed"] == 1
    clock[0], bf.funds = T0 + timedelta(hours=4), 77.0
    out = L.trade(DAY, True, store, "21:30", None, False, None)
    assert s3.objects[at + "summary.json"] == morning and out["not_laid_live_trader_backed"] == 1
    assert json.loads(s3.objects[at + "summary_close.json"])["funds_start"]["available"] == 77.0 and not sent
    clock[0] = T0 + timedelta(minutes=30)                              # a second trade session keeps the first funds
    out = L.trade(DAY, True, store, "21:30", None, True, None)
    assert out["funds_start"]["available"] == 5000.0 and out["not_laid_live_trader_backed"] == 1


def test_a_restored_session_keeps_the_earlier_alarms(day):
    r, _, ledger = _kept(day, script=["ok", "refuse:X"])
    r.step()
    again = Rig(day, r.bf, start=T0 + timedelta(hours=4))
    again.s.restore(ledger())
    out = again.s.run(datetime(2026, 11, 2, 12, 0, tzinfo=UTC), lay=False)
    assert len(out["alarms"]) == 1 and "refused" in out["alarms"][0] and out["alarms_this_run"] == 0
    assert out["sent_this_run"] == 1 and not out["unclosed"]


@pytest.mark.parametrize("result,want", [("WINNER", 0.98 * 200 * (2.5 - 2.02)), ("LOSER", 0.0)])
def test_the_settlement_gives_the_registered_figure_beside_what_was_made(day, result, want):
    """tests/test_strategy_arms.py's lay: 200 at 2.02, BSP 2.5. The test scores +37.63 either way; the trader's close
    makes GBP94.08 or nothing."""
    data = Data(Betfair(), day, _closed(result))
    data._read = lambda method, params: [{"marketId": MID, "runners": []}]
    rows = _rows(day)
    rows[0].update(matched=200.0, ts="2026-11-02T06:20:00Z")
    rows[1].update(asked=200.0)
    _, s = L.settle_rows(rows, L.PaperLayExchange(data), DAY, "paper", 0.02, T0)
    assert s["registered_result_reduced"] == pytest.approx(37.63, abs=0.011) and s["registered_note"] == ""
    assert s["net"] == pytest.approx(want, abs=0.011) and s["registered_horses"] == 1


def test_the_reduction_factors_cut_both_figures(day):
    data = Data(Betfair(), day, _closed("WINNER"))

    def read(method, params):
        assert method == "listMarketBook" and set(params) == {"marketIds"}
        return [{"marketId": MID, "runners": [
            {"selectionId": A, "status": "REMOVED", "adjustmentFactor": 10.0, "removalDate": "2026-11-02T09:00:00Z"},
            {"selectionId": 99, "status": "REMOVED", "adjustmentFactor": 50.0, "removalDate": "2026-11-02T05:00:00Z"}]}]
    data._read = read
    rows = _rows(day)
    rows[0]["ts"] = "2026-11-02T06:20:00Z"
    _, s = L.settle_rows(rows, L.PaperLayExchange(data), DAY, "paper", 0.02, T0)
    assert s["net"] == pytest.approx(0.98 * 20 * (2.5 - 1.818), abs=0.011)     # 2.02 x 0.9; the earlier one not applied
    assert s["registered_result_reduced"] == pytest.approx(0.98 * 20 * (1 - 1.818 / 2.5), abs=0.011)
    del data._read
    assert "not read" in L.settle_rows(rows, L.PaperLayExchange(data), DAY, "paper", 0.02, T0)[1]["registered_note"]


def test_real_orders_need_the_desks_envelope_and_run_on_the_tighter_figure(day):
    pilot = _reg("pilot")
    for v in envelope.VARS:
        ok, why = L.real_orders({**ENV, v: ""}, pilot)
        assert not ok and v in why
    ok, why = L.real_orders({**ENV, "DESK_SPORT_SHARE": "greyhounds=1.0"}, pilot)
    assert not ok and "nothing" in why
    lim = L.limits_from_env(ENV)[0]
    desk = envelope.from_env({**ENV, "DESK_BANKROLL": "500", "DESK_DAILY_LOSS": "100", "DESK_RESERVE": "3000",
                              "DESK_SPORT_SHARE": "horse_racing=0.5", "DESK_PILOT_BUDGET": "60",
                              "DESK_MAX_MARKET_EXPOSURE": "30"})[0]
    e = lim.envelope(desk)
    assert (e.bankroll, e.daily_loss, e.reserve, e.pilot_budget, e.max_market_exposure) == (250, 50, 3000, 60, 30)
    assert e.sport_daily_loss("horse_racing") == 50
    wide = lim.envelope(envelope.from_env(ENV)[0])
    assert (wide.bankroll, wide.daily_loss, wide.reserve) == (400, 200, 1000)
    r = Rig(day, env={**ENV, "DESK_DAILY_LOSS": "10"})
    r.step()
    lay = r.bf.placed[0]["limitOrder"]
    assert lay["size"] * (lay["price"] - 1) <= 10 + 1e-9
    r = Rig(day, env={**ENV, "DESK_RESERVE": "4990"})                  # the larger of the two reserves
    r.step()
    lay = r.bf.placed[0]["limitOrder"]
    assert lay["size"] * lay["price"] <= 10
    with pytest.raises(ValueError):
        Rig(day, env={**ENV, "DESK_BANKROLL": ""})


def test_real_orders_need_an_approval_of_the_stage():
    raw = _reg("pilot").raw
    for bad in (None, {}, {**raw["approved"], "stage": "paper"}, {**raw["approved"], "source": ""},
                {**raw["approved"], "by": None}):
        ok, why = L.real_orders(ENV, registry._strategy({**raw, "approved": bad}))
        assert not ok and "approval" in why and "gate desk-lay-book-paper-1112" in why


def test_the_gates_reading_is_shown(tmp_path):
    f = tmp_path / "ledger.jsonl"
    f.write_text(json.dumps({"tag": "desk-lay-book-paper-1112", "kind": "trial"}) + "\n")
    assert "no reading" in L.gate_status(_reg(), f)
    with f.open("a") as h:
        h.write(json.dumps({"tag": "desk-lay-book-paper-1112", "when": "2026-01-01", "verdict": "made up"}) + "\n")
    assert "read 2026-01-01, made up" in L.gate_status(_reg(), f)
    assert "could not be read" in L.gate_status(_reg(), tmp_path / "none")

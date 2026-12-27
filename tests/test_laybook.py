"""The lay book as a trader (laybook/; the owner, 25 Dec 2026: "Bring all profitable strategies live"): paper unless
switched on, the live trader's money and horses first, no lay left without its back at the SP. A stand-in for Betfair
that keeps its own record of the orders: nothing here reaches the exchange or S3, and nothing is evaluated on these
numbers."""

import io
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from desk import registry
from laybook import live as LB
from laybook.exchange import LiveLays, PaperLays, sp_stake
from trading.config import load_config
from trading.exchange import BetfairData, Market
from trading.strategy import RunnerView
from tests.test_strategy_arms import B as BRAVO, MID, day as arms_day  # noqa: F401  (the arms' made-up day)

ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc
DAY = date(2026, 12, 27)                                   # GMT: UK time is UTC
OPEN = datetime(2026, 12, 27, 5, 15, tzinfo=UTC)
M1, M2 = "1.101", "1.102"
A, B, C, D = 11, 12, 21, 22
CFG = LB.load_settings()
WHOLE = {"live_reserve_per_runner": None, "spare": 0.0}         # the live trader's whole day limit kept back, as most of these tests have it
CLOSING = LB.closing                                       # the real one: the sessions here run on a stand-in (_model)
#: what the stand-in closing model expects of each horse's SP: A, B, C and D drift, the rest do not
EXPECTED = {A: 6.0, B: 6.0, C: 6.0, D: 12.0}


class Account:
    """Betfair with one account: the books, the funds and its own record of every order. ``trouble``: the number of the
    placeOrders call -> "refuse" | "withdrawn" | "no_funds" | "timeout" (placed, reply unclear) | "timeout_not_placed" |
    "lost" (placed, no reply). ``reads``: what the next reads of one reference's orders give, "hide" or "raise", then the truth."""

    def __init__(self, bank=5000.0, limit=-5000.0, trouble=None):
        self.bank, self.limit, self.trouble, self.placed, self.orders = bank, limit, trouble or {}, 0, []
        self.books = {M1: {A: [(5.0, 500.0)], B: [(5.0, 500.0)]}, M2: {C: [(5.0, 500.0)], D: [(9.0, 500.0)]}}
        self.closed: dict = {}                             # selection -> closed runner fields
        self.sent, self.cleared, self.reads, self.no_sp = [], [], [], set()
        self.hidden, self.blind, self.no_funds = False, False, False

    def login(self):
        pass

    def account_funds(self):
        if self.no_funds:
            raise ConnectionError("no route")
        risk = sum(o["risk"] for o in self.orders)
        return {"availableToBetBalance": self.bank - risk, "exposure": -risk, "exposureLimit": self.limit}

    def live_back(self, mid, sid, stake):
        self.orders.append({"betId": f"live{len(self.orders)}", "marketId": mid, "selectionId": sid, "side": "BACK",
                            "orderType": "LIMIT", "customerOrderRef": f"ash{DAY:%m%d}{sid}", "sizeMatched": stake,
                            "averagePriceMatched": 5.0, "risk": stake})

    def _place(self, p):
        self.placed += 1
        ins, how = p["instructions"][0], self.trouble.get(self.placed)
        self.sent.append(ins)
        if how in ("refuse", "no_funds", "withdrawn"):
            why = {"refuse": "INVALID_BET_SIZE", "no_funds": "INSUFFICIENT_FUNDS", "withdrawn": "RUNNER_REMOVED"}[how]
            return {"status": "FAILURE", "errorCode": "BET_ACTION_ERROR",
                    "instructionReports": [{"status": "FAILURE", "errorCode": why}]}
        o = {"betId": f"b{self.placed}", "marketId": p["marketId"], **{k: ins[k] for k in (
            "selectionId", "side", "orderType", "customerOrderRef")}, "sizeMatched": 0.0, "risk": 0.0,
             "status": "EXECUTION_COMPLETE"}
        if ins["orderType"] == "MARKET_ON_CLOSE":
            # it waits for the off, and Betfair marks it EXECUTION_COMPLETE all the same (27 Dec 2026)
            o["bspLiability"] = ins["marketOnCloseOrder"]["liability"]
        else:
            lo, left, cost = ins["limitOrder"], ins["limitOrder"]["size"], 0.0
            for price, size in self.books[p["marketId"]][ins["selectionId"]]:
                if price <= lo["price"] + 1e-9 and left > 0:
                    take = min(size, left)
                    left, cost, o["sizeMatched"] = left - take, cost + take * price, o["sizeMatched"] + take
            if o["sizeMatched"] < lo["minFillSize"]:
                return {"status": "SUCCESS", "instructionReports": [{"status": "SUCCESS", "sizeMatched": 0.0,
                                                                     "orderStatus": "EXPIRED"}]}
            o["averagePriceMatched"] = cost / o["sizeMatched"]
            o["risk"] = cost - o["sizeMatched"]
        if how != "timeout_not_placed":
            self.orders.append(o)
        if how == "lost":
            raise TimeoutError("read timed out")
        if str(how).startswith("timeout"):
            return {"status": "TIMEOUT", "instructionReports": [{"status": "TIMEOUT"}]}
        return {"status": "SUCCESS", "instructionReports": [{"status": "SUCCESS", **{k: o.get(k) for k in (
            "betId", "sizeMatched", "averagePriceMatched")}}]}

    def _api_call(self, method, params):
        if method == "placeOrders":
            return self._place(params)
        if method == "listCurrentOrders":
            if self.blind:
                raise ConnectionError("no route")
            refs = params.get("customerOrderRefs")
            how = self.reads.pop(0) if refs and self.reads else ""
            if how == "raise":
                raise ConnectionError("no route")
            got = [] if self.hidden or how == "hide" else [o for o in self.orders if o["marketId"] in params["marketIds"]
                                          and (not refs or o["customerOrderRef"] in refs)]
            return {"currentOrders": got, "moreAvailable": False}
        if method == "listMarketBook":
            return [{"marketId": mid, "status": "CLOSED" if self.closed else "OPEN", "inplay": False, "runners": [
                {"selectionId": sid, "status": "ACTIVE", "ex": {
                    "availableToBack": [{"price": round(lay[0][0] * 0.96, 2), "size": 100.0}],
                    "availableToLay": [{"price": p, "size": s} for p, s in lay]}, **self.closed.get(sid, {})}
                for sid, lay in self.books[mid].items()]} for mid in params["marketIds"]]
        if method == "listClearedOrders":
            return {"clearedOrders": self.cleared, "moreAvailable": False}
        if method == "listMarketCatalogue":                # only the SP question reaches here (markets() is a stand-in)
            assert params["filter"]["bspOnly"] is True
            return [{"marketId": m} for m in (M1, M2) if m not in self.no_sp]
        raise AssertionError(method)

    def ours(self, side):
        return [o for o in self.orders if o["side"] == side and (o.get("customerOrderRef") or "").startswith("dlb")]


def _markets(off=OPEN + timedelta(hours=8)):
    return [Market(M1, "Kempton", "GB", off, runners={A: "Alpha", B: "Bravo"}),
            Market(M2, "Southwell", "GB", off, runners={C: "Charlie", D: "Delta"})]


def _session(acct, live=True, now=OPEN, ledger=None, stopped=lambda: "", reserve=4000.0, cfg=None, bank=None, **over):
    """A session on the stand-in at ``now``; ``s.at`` moves its clock."""
    x = (LiveLays if live else PaperLays)(BetfairData(acct))
    x._reread_waits = ()
    at = {"t": now}
    s = LB.LaySession(x, DAY, {k: 50.0 for k in ((M1, A), (M1, B), (M2, C), (M2, D))}, _markets(),
                      {**CFG, **WHOLE, "params": {**CFG["params"], **over}, **(cfg or {})}, reserve=reserve, model="", clock=lambda: at["t"],
                      live_ledger=ledger or (lambda: None), stopped=stopped)
    s.at = at
    return s


def _step(s, minutes=1):
    s.step()
    s.at["t"] += timedelta(minutes=minutes)


@pytest.fixture(autouse=True)
def _model(monkeypatch):
    monkeypatch.setattr(LB, "closing", lambda views, path, n: (None,) * 4 + (
        np.array([[1 / EXPECTED[v.selection_id] for v in views]]),))
    monkeypatch.setattr(LB, "_s3", lambda: pytest.fail("a test reached S3"))


def _ledger_rows(s):
    """The session's ledger as the next run reads it."""
    return list(LB.csv.DictReader(io.StringIO(LB.ledger_bytes(s.rows).decode())))


def _events(s):
    return [r["event"] for r in s.rows]


def _held_by_backs(acct):
    """Every horse laid is backed at the SP for the same stake, on Betfair's own record."""
    laid, backed = {}, {}
    for o in acct.ours("LAY"):
        laid[o["selectionId"]] = laid.get(o["selectionId"], 0.0) + o["sizeMatched"]
    for o in acct.ours("BACK"):
        backed[o["selectionId"]] = backed.get(o["selectionId"], 0.0) + o["bspLiability"]
    return laid and {k: round(v, 2) for k, v in laid.items()} == {k: round(v, 2) for k, v in backed.items()}


# ---------------------------------------------------------------------------------------------------- the rule

def test_the_settings_are_the_registered_rule_but_for_the_days_liability():
    entry = next(s for s in registry.load()[0] if s.id == "horse-lay-book")
    assert {k: v for k, v in CFG["params"].items() if k != "day_liability"} == \
        {k: v for k, v in entry.params.items() if k != "day_liability"}
    assert CFG["params"]["day_liability"] == 1000.0 and CFG["market_liability"] == 500.0 and CFG["day_loss"] == 1000.0
    assert (CFG["from"], CFG["until"], CFG["live_reserve"], CFG["max_unclosed"]) == ("05:15", "07:30", None, 2)
    assert entry.stop_keys == LB.STOP_KEYS == ("laybook/STOP", "desk/STOP", "trading/STOP")
    assert entry.order_ref_prefix == LB.REF == "dlb" and entry.live_switch == "LAY_BOOK_LIVE" and entry.bucket == "pred"
    assert LB.ref(DAY, A) == f"dlb1227{A}" and LB.ref(DAY, A, sp=True) == f"dlb1227{A}x"


def test_the_race_is_read_as_the_tested_arm_read_it():
    """laybook/live.py closing against research/arms/sessions.py ArmSession.closing, on the closing model the live trader
    reads: the same numbers to the last bit."""
    from research.arms.sessions import ArmSession
    cfg = load_config(str(ROOT / "trading" / "config_live.json"), env={})
    views = [RunnerView(100 + i, str(i), m, b, 50.0, b * 1.04, None) for i, (m, b) in enumerate(
        ((3.1, 2.5), (4.2, 5.0), (9.0, 8.0), (15.0, 21.0)))]
    mine = CLOSING(views, cfg.closing_model_novol, 2000)
    arm = ArmSession.closing(SimpleNamespace(cfg=cfg), views, 2000)
    assert np.array_equal(mine[4].mean(axis=0), arm[4].mean(axis=0)) and np.array_equal(mine[2], arm[2])
    views[1].model_price = None
    assert CLOSING(views, cfg.closing_model_novol, 2000) is None


def _paper_on_the_replay(D, monkeypatch, **cfg):
    """The paper trader on the recorded books of the arms' day, minute by minute, on the closing model itself."""
    from research.arms import core
    from research.arms.core import ReplayData
    monkeypatch.setattr(LB, "closing", CLOSING)
    tcfg, data = core.make_cfg(clv_draws=2000), ReplayData(D)
    at = {"t": core.session_start(D, "win")}
    s = LB.LaySession(PaperLays(data), D.day, {(r.market_id, int(r.selection_id)): float(r.predicted_bfsp)
                                               for r in D.preds.itertuples()}, D.markets,
                      {**CFG, **WHOLE, "max_book_age_s": 360, "market_liability": 4000.0, "day_loss": 4000.0, **cfg}, reserve=4000.0,
                      model=tcfg.closing_model_novol, draws=2000, clock=lambda: at["t"])
    while at["t"] <= D.markets[0].start:
        data.now = at["t"]
        s.step()
        at["t"] += timedelta(minutes=1)
    return s


def test_the_paper_trader_lays_what_the_tested_book_laid(arms_day, monkeypatch):
    """The same day through the replay the tests ran (research/arms, desk/session.py) and through this trader on paper:
    the same lays at the same prices, and the same pounds after the non-runners' cuts and commission."""
    from research.arms import core, sessions
    from trading.exchange import Quote
    lays = ([(2.02, 40.0), (2.04, 30.0)], [(2.02, 90.0), (2.04, 30.0)], [(2.04, 80.0), (2.06, 30.0)])
    for (_, b), lay in zip(arms_day.polls[MID], lays):
        b.runners[BRAVO] = Quote(BRAVO, back=[(2.0, 300.0)], lay=lay, last_traded=2.0)
    arms_day.removed = pd.DataFrame({"market_id": [MID], "selection_id": [99], "af": [10.0],
                                     "rt": [pd.Timestamp("2026-11-02T09:00:00Z")]})
    core.set_plan_cfg(core.make_cfg(clv_draws=2000), reset=True)
    _, arm, _ = core.run_session(arms_day, sessions.LaySession, core.make_cfg(clv_draws=2000),
                                 {"lay_bar": 0.03, "max_lay_price": 20.0, "lay_day_liability": 1000.0, "_D": arms_day},
                                 core.session_start(arms_day, "win"))
    s = _paper_on_the_replay(arms_day, monkeypatch)
    want = [(r["selection_id"], r["matched"], r["avg_price"]) for r in arm.lay_rows if r["event"] == "lay" and r["matched"] > 0]
    got = [(r["selection_id"], r["matched"], r["avg_price"]) for r in s.rows if r["event"] == "lay"]
    assert got == want and len(got) >= 3
    fills = [(q * 0.9, m) for _, m, q in got]                  # Betfair's cut for the 10% withdrawal
    res = LB.horse_result([(m, p) for p, m in fills], s.held[(MID, BRAVO)].closed, "LOSER", 2.5)
    tested = core.score_side(arm.lay_positions_frame(), arms_day, "arm", side="lay")["result_reduced"]
    assert LB.after_commission({(MID, BRAVO): res}, "locked", 0.02) == pytest.approx(tested, abs=0.02)


def test_each_lay_is_backed_at_the_sp_for_its_stake_before_the_next():
    acct = Account()
    s = _session(acct)
    _step(s)
    kinds = [(i["side"], i["orderType"]) for i in acct.sent]
    assert kinds and kinds == [("LAY", "LIMIT"), ("BACK", "MARKET_ON_CLOSE")] * (len(kinds) // 2)
    assert _held_by_backs(acct) and not s.unclosed()
    lay, back = acct.sent[:2]
    assert lay["selectionId"] == D                         # the longest drift expected goes first
    assert lay["limitOrder"] == {"size": 50.0, "price": 9.0, "persistenceType": "LAPSE", "timeInForce": "FILL_OR_KILL",
                                 "minFillSize": 2.0}       # GBP400 of liability at 9.0
    assert back["marketOnCloseOrder"] == {"liability": 50.0} and back["selectionId"] == lay["selectionId"]
    assert back["customerOrderRef"] == lay["customerOrderRef"] + "x"
    assert all(i["customerOrderRef"].startswith("dlb1227") for i in acct.sent)


def test_the_days_and_a_races_liability_are_capped():
    acct = Account()
    s = _session(acct)
    for _ in range(4):
        _step(s)
    risk = {}
    for o in acct.ours("LAY"):
        risk[o["marketId"]] = risk.get(o["marketId"], 0.0) + o["risk"]
    assert risk == {M1: pytest.approx(500.0), M2: pytest.approx(500.0)}      # GBP400 and GBP100 in each race: GBP1,000
    assert s.full() and s.finished() and _held_by_backs(acct)


def test_a_day_loss_limit_under_the_days_liability_binds_on_the_worst_case():
    acct = Account()
    s = _session(acct, cfg={"day_loss": 300.0})
    _step(s)
    assert sum(o["risk"] for o in acct.ours("LAY")) <= 300.0 + 1e-6
    assert any("day loss" in str(r.get("error")) for r in s.rows)


def test_nothing_is_sent_before_or_after_the_window_and_the_window_is_uk_time():
    for t in (OPEN - timedelta(minutes=1), OPEN + timedelta(hours=2, minutes=16)):
        acct = Account()
        _step(_session(acct, now=t))
        assert acct.sent == []
    s = _session(Account())
    assert (s.open, s.until, s.last) == (OPEN, OPEN.replace(hour=7, minute=30), OPEN.replace(hour=7, minute=40))
    summer = LB.uk_time_on(date(2026, 7, 1), CFG["from"])
    assert summer == datetime(2026, 7, 1, 4, 15, tzinfo=UTC)


# ---------------------------------------------------------------------------------------------------- the live trader first

def _ledger(rows):
    return pd.DataFrame(rows, columns=["event", "market_id", "selection_id", "matched"]).to_csv(index=False).encode()


def test_the_live_traders_day_limit_is_kept_back_and_the_log_says_so(caplog):
    acct = Account(bank=3412.0)                            # the bank of 23 Dec: under the live trader's GBP4,000
    s = _session(acct)
    _step(s)
    assert acct.sent == [] and "FUNDS, not the market" in caplog.text
    assert "3,412" not in caplog.text and "588" not in caplog.text              # the runs are public: the figures go to S3
    short = s.summary()["funds_short"]
    assert "GBP3,412.00 available" in short["why"] and "GBP4,000.00 kept for the live trader" in short["why"]
    assert (short["minutes"], short["horses"], short["lowest_room"]) == (1, 4, -588.0) and not s.faulty()
    # what it stakes comes off its limit and off the bank alike: the lays are no nearer
    acct.live_back("1.999", 5, 1500.0)
    s.live_ledger = lambda: _ledger([("back", "1.999", 5, 1500.0)])
    _step(s)
    assert acct.sent == [] and s.summary()["funds_short"]["lowest_room"] == -588.0


def test_the_lays_take_only_what_is_over_the_live_traders_limit():
    acct = Account(bank=4250.0)
    s = _session(acct)
    _step(s)
    assert 240 < sum(o["risk"] for o in acct.ours("LAY")) <= 250.0 + 1e-6 and _held_by_backs(acct)
    assert s.funds["minutes"] == 1


def test_the_backs_money_is_kept_by_the_size_of_the_card():
    """The owner, 26 Dec 2026: "Just work with the money we have": GBP7.50 a priced runner for the backs, GBP150 for the
    small bets, the rest for lays; never more than the live trader's day limit."""
    assert (CFG["live_reserve_per_runner"], CFG["spare"], CFG["live_reserve"]) == (7.5, 150.0, None)
    mine = {k: CFG[k] for k in WHOLE}

    def laid(runners, bank, live=None):
        acct = Account(bank=bank)
        s = _session(acct, ledger=live, cfg={**mine, "market_liability": 4000.0})
        s.prices.update({("1.900", n): 50.0 for n in range(runners - len(s.prices))})
        for _ in range(3):
            _step(s)
        return s, sum(o["risk"] for o in acct.ours("LAY"))
    s, risk = laid(350, 3500.0)
    assert s.backs_need() == 2625.0 and 700 < risk <= 725.0 + 1e-6 and _held_by_backs(s.x.data.client)
    s, risk = laid(723, 3500.0)                             # Boxing Day's card: the backs have it all
    assert s.backs_need() == 4000.0 and risk == 0.0 and s.why_room and not s.faulty()
    s, risk = laid(350, 2500.0, live=lambda: _ledger([("back", "1.999", 5, 1000.0)]))      # 1,000 of 3,500 staked already
    assert 700 < risk <= 725.0 + 1e-6
    s, risk = laid(20, 3500.0)                              # a small card: the lay book's own day is the limit
    assert 900 < risk <= 1000.0 + 1e-6


def test_betfairs_own_refusal_for_funds_is_said_and_ends_the_minute(caplog):
    acct = Account(trouble={1: "no_funds"})
    s = _session(acct)
    _step(s)
    assert acct.placed == 1 and "FUNDS, not the market" in caplog.text and "INSUFFICIENT_FUNDS" in caplog.text
    _step(s)
    assert s.held


def test_the_account_stays_under_its_exposure_limit():
    acct = Account(bank=20000.0, limit=-5000.0)            # money enough: the limit less the live trader's room binds
    s = _session(acct, day_liability=4000.0, cfg={"day_loss": 4000.0, "market_liability": 4000.0})
    for _ in range(3):
        _step(s)
    assert 990 < sum(o["risk"] for o in acct.orders) <= 1000.0 + 1e-6


def test_no_lay_when_the_funds_the_limit_or_the_live_ledger_cannot_be_read():
    acct = Account()
    acct.no_funds = True
    _step(_session(acct))
    nolimit = Account(limit=None)
    _step(_session(nolimit))
    ledger = Account()

    def unread():
        raise ConnectionError("no route")
    _step(_session(ledger, ledger=unread))
    torn = Account()
    _step(_session(torn, ledger=lambda: b"half a led"))
    assert acct.sent == nolimit.sent == ledger.sent == torn.sent == []


def test_never_a_horse_the_live_trader_has_backed():
    s = _session(Account(), ledger=lambda: _ledger([("back", M1, A, 12.5), ("back", M1, B, 0.0), ("skip", M2, C, 9.0)]))
    _step(s)
    assert (M1, A) not in s.held and {(M1, B), (M2, C)} <= set(s.held)
    assert [r["error"] for r in s.rows if r["selection_id"] == A] == ["the live trader has backed it"]
    acct = Account(bank=9000.0, limit=-9000.0)             # not in its ledger yet, but on Betfair's record
    acct.live_back(M1, A, 10.0)
    s = _session(acct)
    _step(s)
    assert (M1, A) not in s.held and s.held


def test_a_horse_the_live_trader_backs_during_the_minute_is_seen_on_betfairs_record():
    """Its ledger reaches S3 after the back and its lay at the SP: until then only Betfair's record has the back."""
    acct = Account(bank=9000.0, limit=-9000.0)
    s, lay = _session(acct), LiveLays.lay

    def first(x, *a, **k):                                 # the moment our first lay goes, the trader backs Alpha
        f = lay(x, *a, **k)
        if len(acct.ours("LAY")) == 1:
            acct.live_back(M1, A, 10.0)
        return f
    s.x.lay = first.__get__(s.x)
    _step(s)
    assert (M1, A) not in s.held and len(s.held) >= 2


def test_the_live_traders_ledger_is_read_as_its_session_keeps_it():
    assert LB.live_trader(None) == (0.0, set())
    raw = _ledger([("back", M1, A, 10.0), ("back", M1, A, 5.0), ("trade_out", M1, A, 15.0), ("sync", M2, C, 30.0),
                   ("sync", M2, C, 30.0), ("back", M2, C, 4.0), ("skip", M2, D, None)])
    assert LB.live_trader(raw) == (45.0, {(M1, A), (M2, C)})
    with pytest.raises(ValueError):
        LB.live_trader(b"nothing like it")


# ---------------------------------------------------------------------------------------------------- the stops

class _S3Error(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


def _head(there=(), broken=()):
    def head(key):
        if key in broken:
            raise _S3Error("503")
        if key not in there:
            raise _S3Error("404")
    return head


@pytest.mark.parametrize("key", LB.STOP_KEYS)
def test_a_stop_object_or_an_unreadable_one_stops_new_lays(key):
    at = {"t": OPEN}
    for kw in ({"there": (key,)}, {"broken": (key,)}):
        why = LB.stop_switch(lambda: at["t"], _head(**kw))
        acct = Account()
        s = _session(acct, stopped=why)
        _step(s)
        assert acct.sent == [] and key in why() and "stopped" in _events(s)


def test_an_unreadable_stop_clears_on_a_clean_read_and_a_stop_object_holds():
    at, broken, there = {"t": OPEN}, ["desk/STOP"], []
    why = LB.stop_switch(lambda: at["t"], lambda key: _head(there, broken)(key))
    assert "could not be read" in why()
    broken.clear()
    at["t"] += timedelta(minutes=1)
    assert why() == ""
    there.append("laybook/STOP")
    at["t"] += timedelta(minutes=1)
    assert why() == "laybook/STOP is there"
    there.clear()
    at["t"] += timedelta(minutes=1)
    assert why() == "laybook/STOP is there"               # held for the run, as the live trader holds its own


def test_a_cancelled_job_sends_no_more_lays():
    acct = Account()
    s = _session(acct)
    s.ended = True
    _step(s)
    assert acct.sent == [] and s.finished()


# ---------------------------------------------------------------------------------------------------- no lay without its back

def test_a_refused_back_is_sent_again_each_minute_stop_or_not():
    acct, on = Account(trouble={2: "refuse"}), {"why": ""}
    s = _session(acct, stopped=lambda: on["why"], day_liability=400.0)
    _step(s)
    assert _events(s)[:2] == ["lay", "close_failed"] and s.unclosed() and LB.unclosed_code(s) == 1
    on["why"] = "laybook/STOP is there"
    _step(s)
    assert not s.unclosed() and _held_by_backs(acct) and LB.unclosed_code(s) == 0


def test_two_lays_without_their_back_stop_the_new_ones(caplog):
    acct = Account(trouble={2: "refuse", 4: "refuse", 5: "refuse", 6: "refuse"})
    s = _session(acct)
    _step(s)
    assert len(acct.ours("LAY")) == 2 and len(s.unclosed()) == 2 and "NOT CLOSED" in caplog.text
    _step(s)                                               # both tried again and refused: nothing new
    assert len(acct.ours("LAY")) == 2
    _step(s)
    assert _held_by_backs(acct) and len(acct.ours("LAY")) == 2 and "2 lays without" in s.halt


def test_an_unclear_back_is_never_doubled():
    acct = Account(trouble={2: "timeout"})                 # placed, and shown by the record at once
    s = _session(acct, day_liability=400.0)
    _step(s)
    assert _held_by_backs(acct) and not s.unclosed()
    acct = Account(trouble={2: "timeout"})                 # placed, but the record is slow to show it
    s = _session(acct, day_liability=400.0)
    acct.hidden = True
    _step(s)
    assert s.unclosed()
    acct.hidden = False
    _step(s)
    assert _held_by_backs(acct) and not s.unclosed() and "sync_close" in _events(s)
    acct = Account(trouble={2: "timeout_not_placed"})      # never placed: sent again once three minutes have shown nothing
    s = _session(acct, day_liability=400.0)
    for _ in range(3):
        _step(s)
        assert acct.ours("BACK") == [] and s.unclosed()
    _step(s)
    assert _held_by_backs(acct) and len(acct.ours("BACK")) == 1


def test_a_run_started_again_still_waits_for_an_unclear_back():
    acct = Account(trouble={2: "timeout"})
    s = _session(acct, day_liability=400.0)
    acct.hidden = True
    _step(s)
    again = _session(acct, day_liability=400.0, now=OPEN + timedelta(minutes=1))
    again.restore(_ledger_rows(s))
    _step(again)                                           # the record still blind to it: not sent a second time
    assert len(acct.ours("BACK")) == 1 and again.unclosed() and again.began == "05:15"
    acct.hidden = False
    _step(again)
    assert _held_by_backs(acct) and not again.unclosed()


def test_a_horse_whose_back_is_not_confirmed_is_not_laid_again():
    acct = Account(trouble={2: "refuse", 4: "refuse"})
    acct.books = {M1: {A: [(5.0, 10.0)]}, M2: {C: [(5.0, 10.0)]}}               # more is wanted on both next minute
    s = _session(acct, cfg={"max_unclosed": 99})
    acct.trouble.update({n: "refuse" for n in (5, 6)})
    _step(s)
    _step(s)
    assert len(s.unclosed()) == 2 and len(acct.ours("LAY")) == 2
    _step(s)
    assert not s.unclosed() and len(acct.ours("LAY")) == 4 and _held_by_backs(acct)


def test_an_earlier_runs_lay_is_never_taken_for_one_whose_reply_was_lost():
    acct = Account()
    acct.books = {M1: {A: [(5.0, 10.0)]}, M2: {}}
    _step(_session(acct))
    again = _session(acct, now=OPEN + timedelta(minutes=3))                     # a new run: Betfair's record alone
    acct.trouble = {3: "timeout_not_placed"}
    _step(again)
    assert again.held[(M1, A)].laid == 10.0 and "unknown" in again.halt


def test_a_back_that_landed_twice_stops_the_new_lays(capsys):
    acct = Account()
    s = _session(acct, day_liability=400.0)
    _step(s)
    acct.orders.append({**acct.ours("BACK")[0], "betId": "again"})
    _step(s)
    assert "more backed at the SP than laid" in s.halt and LB.unclosed_code(s) == 1
    assert "::error::BACKED TWICE: GBP50.00" in capsys.readouterr().out
    again = _session(acct, day_liability=1000.0)           # and after a restart from its own ledger
    again.restore(_ledger_rows(s))
    _step(again)
    assert "more backed at the SP than laid" in again.halt and len(acct.ours("LAY")) == 1


def test_a_lay_whose_reply_is_lost_is_taken_from_betfairs_record():
    acct = Account(trouble={1: "lost"})
    s = _session(acct, day_liability=400.0)
    _step(s)
    assert _held_by_backs(acct) and s.algo.day_liability_used == pytest.approx(400.0)
    acct = Account(trouble={1: "timeout"})                 # unclear, and the record blind to it: no more lays today
    s = _session(acct)
    acct.hidden = True
    _step(s)
    assert s.halt and not s.held
    acct.hidden = False
    _step(s)                                               # it shows after all: taken up and closed
    assert "sync" in _events(s) and _held_by_backs(acct) and len(acct.ours("LAY")) == 1


def test_a_lost_reply_is_looked_for_as_long_as_betfair_can_take_to_show_it():
    """Betfair: "allow up to 15 seconds for a timed out order to appear" (Betting Enums, 14 Dec 2026). A lay taken for "not
    placed" at the first look would be laid again, and stand without its back until the next minute."""
    for reads in (["hide", "hide"], ["raise", "raise"]):
        acct = Account(trouble={1: "lost", 3: "lost"})
        s = _session(acct, day_liability=400.0)
        s.x._reread_waits, acct.reads = (0.0, 0.0, 0.0), list(reads)
        _step(s)
        assert len(acct.ours("LAY")) == 1 and _held_by_backs(acct) and not s.halt and not s.unclosed()


def test_a_lost_lay_that_does_not_show_keeps_the_day_waiting_three_minutes():
    """Lost and not on the record in 15 s, then there two minutes on: the day's liability is not laid again over it."""
    acct = Account(trouble={1: "lost"})
    s = _session(acct)
    acct.hidden = True
    _step(s)
    cut = _session(acct, now=OPEN + timedelta(minutes=1))
    cut.restore(_ledger_rows(s))
    for x in (s, cut):
        _step(x)
        assert x.held == {} and len(acct.ours("LAY")) == 1 and "may still show" in x.rows[-1]["error"] and not x.halt
    acct.hidden = False
    for _ in range(4):
        _step(s)
    assert s.held and _held_by_backs(acct) and sum(o["risk"] for o in acct.ours("LAY")) <= 1000.0 + 1e-6


def test_a_back_refused_by_betfair_is_sent_again_though_its_record_cannot_be_read():
    acct = Account(trouble={2: "refuse"})
    s = _session(acct, day_liability=400.0)
    _step(s)
    acct.blind = True
    _step(s)
    assert _held_by_backs(acct) and not s.unclosed()       # Betfair's own no: the second cannot be a double
    acct = Account(trouble={2: "timeout"})                 # unclear: without the record it waits
    s = _session(acct, day_liability=400.0)
    acct.hidden = True
    _step(s)
    acct.blind = True
    for _ in range(5):
        _step(s)
    assert len(acct.ours("BACK")) == 1 and s.unclosed()


def test_a_back_that_lapsed_closes_nothing_and_one_without_its_size_is_never_doubled():
    acct = Account()
    _step(_session(acct, day_liability=400.0))
    acct.ours("BACK")[0].update(sizeLapsed=1.0)                                 # lapsed: nothing of it waits, nothing matched
    again = _session(acct, day_liability=400.0, now=OPEN + timedelta(minutes=5))
    again.sync()
    assert again.unclosed()
    acct = Account()
    _step(_session(acct, day_liability=400.0))
    del acct.ours("BACK")[0]["bspLiability"]               # Betfair lists it, how much cannot be told
    again = _session(acct, now=OPEN + timedelta(minutes=5))
    _step(again)
    assert len(acct.ours("BACK")) == 1 and "without its size" in again.halt and len(acct.ours("LAY")) == 1


def test_a_back_that_waits_is_read_as_closing_its_lay_whatever_its_status(capsys):
    """27 Dec 2026, the first live morning: Betfair lists an order at the SP as EXECUTION_COMPLETE from the moment it is
    placed; read as closing nothing, both runs were red and a back whose reply was lost would have been sent twice."""
    waits = {"side": "BACK", "orderType": "MARKET_ON_CLOSE", "priceSize": {"price": 0.0, "size": 0.0}, "bspLiability": 19.72,
             "sizeMatched": 0.0, "sizeRemaining": 0.0, "sizeLapsed": 0.0, "sizeCancelled": 0.0, "sizeVoided": 0.0}
    for status in ("EXECUTION_COMPLETE", "EXECUTABLE"):
        assert sp_stake({**waits, "status": status}) == 19.72
        assert sp_stake({**waits, "status": status, "sizeMatched": 19.72}) == 19.72
        assert all(sp_stake({**waits, "status": status, k: 19.72}) == 0.0 for k in ("sizeLapsed", "sizeCancelled", "sizeVoided"))
    acct = Account()
    s = _session(acct, day_liability=400.0)
    _step(s)
    assert {o["status"] for o in acct.ours("BACK")} == {"EXECUTION_COMPLETE"} and LB.unclosed_code(s) == 0
    assert LB.look(DAY, acct.orders) == 0 and "without its back: none" in capsys.readouterr().out
    n = len(acct.sent)
    acct.orders = [o for o in acct.orders if o["side"] == "LAY"]
    assert LB.look(DAY, acct.orders) == 1 and len(acct.sent) == n   # it says so, and sends nothing


def test_a_horse_withdrawn_before_its_back_owes_nothing():
    acct = Account(trouble={2: "withdrawn"})
    s = _session(acct, day_liability=400.0)
    _step(s)
    acct.orders.clear()                                    # its lay is void: off Betfair's record
    assert "void" in _events(s) and not s.unclosed() and LB.unclosed_code(s) == 0
    again = _session(acct, day_liability=400.0)
    again.restore(_ledger_rows(s))
    assert not again.unclosed()


def test_a_penny_that_no_back_can_carry_is_not_a_lay_left_open():
    s = _session(Account())
    s.held[(M1, A)] = LB.Held("Alpha", 20.0, 100.0, 19.99)
    assert not s.unclosed()
    s.close((M1, A))
    assert s.x.data.client.sent == []


def test_betfairs_record_has_the_last_word_on_whether_a_lay_is_closed(monkeypatch, capsys):
    """Each back was answered SUCCESS, and Betfair's record at the end shows none of them: the run is red."""
    slept, acct = [], Account()
    monkeypatch.setattr(LB._time, "sleep", slept.append)
    s = _session(acct, day_liability=400.0)
    _step(s)
    assert LB.unclosed_code(s) == 0 and slept == []
    backs = acct.ours("BACK")
    acct.orders = [o for o in acct.orders if o not in backs]
    assert LB.unclosed_code(s) == 1 and slept == [20]
    assert "::error::NOT CLOSED: GBP50.00 laid on Delta has no back at the SP on Betfair (our notes" in capsys.readouterr().out


def test_a_lay_betfair_lists_without_its_average_price_counts_for_what_it_can_risk():
    acct = Account()
    _step(_session(acct, day_liability=400.0))
    acct.ours("LAY")[0].update(averagePriceMatched=0.0, priceSize={"price": 9.0, "size": 50.0})
    again = _session(acct)
    again.sync()
    assert again.algo.day_liability_used == pytest.approx(400.0)
    del acct.ours("LAY")[0]["priceSize"]
    again = _session(acct)
    again.sync()
    assert again.algo.day_liability_used == pytest.approx(50.0 * 19.0)


def test_nothing_is_sent_while_betfairs_record_cannot_be_read():
    acct = Account()
    acct.blind = True
    _step(_session(acct))
    assert acct.sent == []


def test_the_exchange_takes_an_expired_lay_for_a_miss_and_a_refusal_for_its_reason():
    acct = Account()
    x = LiveLays(BetfairData(acct))
    miss = x.lay(M1, A, 4.0, 10.0, "dlb122711")
    assert (miss.status, miss.error, miss.matched) == ("FAILURE", "EXPIRED", 0.0)
    acct.trouble = {2: "refuse"}
    assert x.back_at_bsp(M1, A, 10.0, "dlb122711x").error.startswith("INVALID_BET_SIZE")


def test_an_earlier_lay_of_the_horse_is_never_taken_for_one_whose_reply_was_lost():
    acct = Account(trouble={2: "timeout_not_placed"})
    x = LiveLays(BetfairData(acct))
    x._reread_waits = ()
    assert x.lay(M1, A, 5.0, 10.0, "dlb122711").status == "SUCCESS"
    assert x.lay(M1, A, 5.0, 10.0, "dlb122711").status == "UNKNOWN"


# ---------------------------------------------------------------------------------------------------- started again

def test_a_restart_takes_up_the_day_and_closes_what_the_last_run_left():
    acct = Account(trouble={4: "refuse"})
    s = _session(acct)
    _step(s)
    rows = list(LB.csv.DictReader(io.StringIO(LB.ledger_bytes(s.rows[:-1]).decode())))
    used, laid = s.algo.day_liability_used, len(acct.ours("LAY"))
    again = _session(acct)
    again.restore(rows)
    assert again.algo.day_liability_used == pytest.approx(used) and again.held.keys() == s.held.keys()
    blank = _session(acct)                                 # no ledger at all: Betfair's record alone gives the day back
    assert blank.sync() and blank.algo.day_liability_used == pytest.approx(used)
    for _ in range(3):
        _step(again)
    assert _held_by_backs(acct) and again.algo.day_liability_used <= 1000.0 + 1e-6
    assert sum(o["risk"] for o in acct.ours("LAY")) <= 1000.0 + 1e-6 and laid >= 1


def test_a_market_the_catalogue_no_longer_lists_is_still_closed():
    acct = Account(trouble={2: "refuse"})
    s = _session(acct, day_liability=400.0)
    _step(s)
    again = _session(acct, day_liability=400.0, now=OPEN + timedelta(minutes=5))
    again.markets = {}
    again.restore(_ledger_rows(s))
    _step(again)
    assert _held_by_backs(acct) and not again.unclosed()


def test_the_live_ledger_unreadable_at_the_start_is_not_written_over(monkeypatch, tmp_path):
    puts = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(LB, "read_ledger", lambda *a: (_ for _ in ()).throw(ConnectionError("no route")))
    monkeypatch.setattr(LB, "s3_put", lambda k, body: puts.append(k))
    monkeypatch.setattr(LB, "BetfairData", lambda: BetfairData(Account()))
    monkeypatch.setattr(BetfairData, "markets", lambda self, *a: _markets())
    tcfg = load_config(str(ROOT / "trading" / "config_live.json"), env={})
    s = LB.session(DAY, True, {}, CFG, tcfg, lambda: OPEN)
    s.write([])
    assert s.halt and puts == ["laybook/live/2026-12-27/ledger_unrestored_051500.csv"] and s.reserve == 4000.0
    with pytest.raises(ConnectionError):                   # paper has no other record of the day: tried again (opened)
        LB.session(DAY, False, {}, CFG, tcfg, lambda: OPEN)


def test_the_run_ends_when_the_days_liability_is_laid_or_the_window_is_over():
    s = _session(Account())
    s.run(sleep=lambda x: s.at.__setitem__("t", s.at["t"] + timedelta(seconds=x)))
    assert s.full() and s.at["t"] < OPEN + timedelta(minutes=5)
    s = _session(Account(bank=100.0), now=OPEN - timedelta(minutes=2))       # the funds stop every lay
    s.run(sleep=lambda x: s.at.__setitem__("t", s.at["t"] + timedelta(seconds=max(x, 20))))
    assert OPEN.replace(hour=7, minute=30) < s.at["t"] < OPEN.replace(hour=7, minute=33)
    assert s.summary()["whole_window"] and s.summary()["first_minute"] == "05:15" and s.summary()["horses"] == 0


# ---------------------------------------------------------------------------------------------------- paper

def test_paper_sends_nothing_and_an_offer_taken_stays_taken():
    acct = Account(bank=3412.0)
    acct.books = {M1: {A: [(5.0, 30.0)]}, M2: {}}
    s = _session(acct, live=False)
    _step(s)
    first = s.held[(M1, A)].laid
    assert acct.sent == [] and first == pytest.approx(30.0) and s.held[(M1, A)].owed == 0.0
    _step(s)
    assert s.held[(M1, A)].laid == first                    # the same GBP30 on the book: ours already
    acct.books[M1][A] = [(5.0, 50.0)]                       # GBP20 more
    _step(s)
    assert s.held[(M1, A)].laid == pytest.approx(first + 20.0)
    acct.books[M1][A] = [(4.8, 5.0)]                        # that price gone, then back: new money
    _step(s)
    acct.books[M1][A] = [(5.0, 10.0)]
    _step(s)
    assert s.held[(M1, A)].laid == pytest.approx(first + 35.0)


def test_paper_started_again_does_not_take_the_same_offer_twice():
    acct = Account()
    acct.books = {M1: {A: [(5.0, 30.0)]}, M2: {}}
    s = _session(acct, live=False)
    _step(s)
    again = _session(acct, live=False, now=OPEN + timedelta(minutes=5))
    again.restore(_ledger_rows(s))
    _step(again)
    assert again.held[(M1, A)].laid == 30.0


def test_paper_is_not_held_back_by_the_funds_but_says_what_they_would_have_stopped(caplog):
    s = _session(Account(bank=3412.0), live=False)
    _step(s)
    assert s.held and "would have stopped" in caplog.text and s.summary()["funds_short"]["horses"] == len(s.held)


# ---------------------------------------------------------------------------------------------------- the results

def _rows(*held):
    ts, out = OPEN.isoformat(), []
    for mid, sid, name, stake, price, backed in held:
        base = {"ts": ts, "mode": "paper", "market_id": mid, "selection_id": sid, "runner": name}
        out.append({**base, "event": "lay", "matched": stake, "avg_price": price})
        out.append({**base, "event": "close", "asked": backed})
    return out


def _settle(monkeypatch, mode, rows, acct):
    store = {f"laybook/{mode}/2026-12-27/ledger.csv": LB.ledger_bytes(rows)}
    monkeypatch.setattr(LB, "s3_read", lambda key, **k: store.get(key))
    monkeypatch.setattr(LB, "s3_put", lambda key, body: store.__setitem__(key, body))
    out = LB.settle(DAY, mode, BetfairData(acct), CFG)["settled"]
    return out, list(LB.csv.DictReader(io.StringIO(store[f"laybook/{mode}/2026-12-27/ledger.csv"].decode()))), store


def test_paper_is_settled_at_the_sp_after_the_non_runners_cuts(monkeypatch):
    acct = Account()
    acct.books[M1][13] = [(9.0, 1.0)]
    acct.closed = {A: {"status": "WINNER", "sp": {"actualSP": 6.0}}, B: {"status": "LOSER", "sp": {"actualSP": 10.0}},
                   13: {"status": "REMOVED", "adjustmentFactor": 10.0, "removalDate": "2026-12-27T09:00:00.000Z"},
                   C: {"status": "REMOVED", "adjustmentFactor": 20.0, "removalDate": "2026-12-27T04:00:00.000Z"},
                   D: {"status": "LOSER", "sp": {"actualSP": 12.0}}}
    rows = _rows((M1, A, "Alpha", 100.0, 5.0, 100.0), (M1, B, "Bravo", 20.0, 5.0, 20.0), (M2, C, "Charlie", 10.0, 5.0, 10.0),
                 (M2, D, "Delta", 10.0, 9.0, 0.0))
    out, led, _ = _settle(monkeypatch, "paper", rows, acct)
    got = {int(r["selection_id"]): r for r in led if r["event"] == "settle"}
    # 5.0 cut by 10% to 4.5: Alpha won at an SP of 6.0, Bravo lost at 10.0
    assert float(got[A]["settled_price"]) == 4.5 and float(got[A]["locked"]) == 25.0 and float(got[A]["pnl"]) == 150.0
    assert float(got[B]["locked"]) == 11.0 and float(got[B]["pnl"]) == 0.0
    # Charlie did not run; that withdrawal came before Delta's lay, whose price stands. Delta had no back at the SP
    assert got[C]["result"] == "REMOVED" and float(got[D]["settled_price"]) == 9.0 and float(got[D]["pnl"]) == 10.0
    assert out["horses"] == 3 and out["void"] == 1 and out["unsettled"] == 0
    assert out["locked"] == 38.5 and out["locked_after_commission"] == pytest.approx(38.5 * 0.98)
    assert out["pnl_after_commission"] == pytest.approx(160.0 * 0.98)
    again, led2, _ = _settle(monkeypatch, "paper", led, acct)
    assert again == out and len(led2) == len(led)          # settled again from its own rows: the same


def test_a_dead_heat_pays_half_the_stake_as_betfair_settles_it(monkeypatch):
    acct = Account()
    acct.closed = {A: {"status": "WINNER", "sp": {"actualSP": 6.0}}, B: {"status": "WINNER", "sp": {"actualSP": 10.0}}}
    out, led, _ = _settle(monkeypatch, "paper", _rows((M1, A, "Alpha", 100.0, 5.0, 100.0), (M1, B, "Bravo", 10.0, 5.0, 0.0)), acct)
    pnl = {int(r["selection_id"]): float(r["pnl"]) for r in led if r["event"] == "settle"}
    assert pnl == {A: 50.0, B: -15.0}                      # half of 100 x (6 - 5); half of -40 and half of the +10 kept
    assert LB.horse_result([(100.0, 5.0)], 100.0, "WINNER", 6.0)["pnl"] == 100.0


def test_paper_takes_the_price_file_for_a_runner_whose_book_has_no_sp(monkeypatch):
    acct = Account()
    acct.closed = {A: {"status": "LOSER", "sp": {"actualSP": "NaN"}}}
    monkeypatch.setattr(LB, "price_file_sps", lambda day: {})
    out, *_ = _settle(monkeypatch, "paper", _rows((M1, A, "Alpha", 100.0, 5.0, 100.0)), acct)
    assert out["unsettled"] == 1 and out["horses"] == 0
    monkeypatch.setattr(LB, "price_file_sps", lambda day: {"alpha": ("LOSER", 8.0)})
    out, *_ = _settle(monkeypatch, "paper", _rows((M1, A, "Alpha", 100.0, 5.0, 100.0)), acct)
    assert out["unsettled"] == 0 and out["locked"] == 37.5


def test_live_is_settled_from_what_betfair_paid_under_our_references(monkeypatch):
    acct = Account()
    acct.closed = {A: {"status": "WINNER", "sp": {"actualSP": 6.0}}, B: {"status": "LOSER"}, D: {"status": "REMOVED"}}
    base = {"marketId": M1, "selectionId": A, "sizeSettled": 100.0}
    acct.cleared = [{**base, "side": "LAY", "customerOrderRef": f"dlb1227{A}", "priceMatched": 4.5, "profit": -350.0},
                    {**base, "side": "BACK", "customerOrderRef": f"dlb1227{A}x", "priceMatched": 6.0, "profit": 500.0},
                    {**base, "side": "BACK", "customerOrderRef": f"ash1227{A}", "priceMatched": 9.0, "profit": 800.0}]
    rows = _rows((M1, A, "Alpha", 100.0, 5.0, 100.0), (M1, B, "Bravo", 20.0, 5.0, 20.0), (M2, D, "Delta", 10.0, 9.0, 10.0))
    out, *_ = _settle(monkeypatch, "live", rows, acct)
    assert out["pnl"] == 150.0 and out["locked"] == 25.0 and out["winners"] == 1
    assert out["unsettled"] == 1 and out["void"] == 1      # Bravo is not on Betfair's record yet: read again tomorrow
    assert out["not_closed"] == 0
    acct.closed[A]["status"], acct.cleared[0]["profit"] = "WINNER", 5.0          # a dead heat at a short price: the lay won money
    _, led, _ = _settle(monkeypatch, "live", rows, acct)
    assert next(r for r in led if r["event"] == "settle" and int(r["selection_id"]) == A)["result"] == "WINNER"


# ---------------------------------------------------------------------------------------------------- the jobs

@pytest.fixture
def world(monkeypatch, tmp_path):
    """The jobs end to end on the stand-in: a store for S3, a clock that sleeping moves, the served prices."""
    acct, store, at = Account(bank=9000.0, limit=-9000.0), {}, {"t": OPEN - timedelta(minutes=100)}

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at["t"]

    class S3:
        def get_object(self, Bucket, Key):
            if world.s3_down:
                raise _S3Error("503")
            if Key not in store:
                raise _S3Error("NoSuchKey")
            return {"Body": io.BytesIO(store[Key])}

        def head_object(self, Bucket, Key):
            self.get_object(Bucket, Key)

        def put_object(self, Bucket, Key, Body):
            store[Key] = Body
    world = SimpleNamespace(acct=acct, store=store, at=at, s3_down=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(LB, "datetime", Clock)
    monkeypatch.setattr(LB, "uk_today", lambda: DAY)
    monkeypatch.setattr(LB, "_s3", S3)
    monkeypatch.setattr(LB._time, "sleep", lambda x: at.__setitem__("t", at["t"] + timedelta(seconds=x)))
    monkeypatch.setattr(LB.signal, "signal", lambda *a: None)
    monkeypatch.setattr(LB, "BetfairData", lambda: BetfairData(acct))
    monkeypatch.setattr(BetfairData, "markets", lambda self, *a: _markets())
    world.preds, world.read_at = _preds(), []
    monkeypatch.setattr(LB, "load_predictions", lambda day, path: world.read_at.append(at["t"]) or world.preds)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "page.md"))
    world.page = lambda: (tmp_path / "page.md").read_text()
    world.summary = lambda mode="paper": json.loads(store[f"laybook/{mode}/2026-12-27/summary.json"])
    world.cfg = load_config(str(ROOT / "trading" / "config_live.json"), env={})
    return world


def _preds(**kw):
    """predictions/<day>.csv as the served job writes it: no market ids (Betfair refuses GitHub's runners), the day's own date."""
    return pd.DataFrame({"date": str(DAY), "venue": ["Kempton", "Kempton", "Southwell", "Southwell"], "race_time": "1:15",
                         "market_id": float("nan"), "selection_id": 0,
                         "runner_name": ["Alpha (IRE)", "Bravo", "Charlie", "Delta"], "predicted_bfsp": 50.0, **kw})


def _served(world, monkeypatch):
    """The prices read from the stand-in's S3, as the live trader's own code reads them."""
    monkeypatch.setattr(LB, "load_predictions", LB.auto_trade.load_predictions)
    monkeypatch.setattr(LB.auto_trade, "_s3", LB._s3)


def test_the_paper_morning_end_to_end(world):
    assert LB.trade(DAY, live=False) == 0
    led = list(LB.csv.DictReader(io.StringIO(world.store["laybook/paper/2026-12-27/ledger.csv"].decode())))
    out = json.loads(world.store["laybook/paper/2026-12-27/summary.json"])
    assert world.acct.sent == [] and led[0]["ts"] == "2026-12-27T05:15:00+00:00"
    assert OPEN - timedelta(minutes=1) <= world.read_at[0] < OPEN                # not at 03:35: the file the live trader reads
    assert out["liability"] == pytest.approx(1000.0, abs=1) and out["whole_window"] and not out["unclosed"]
    page, before = world.page(), dict(world.store)
    assert "### Lay book, Sunday 27 December 2026: on paper, no order sent" in page and "- 4 horses laid for GBP" in page
    assert "GBP1,000.00 of liability" in page and "- At work from 05:15 UK, looking for lays in" in page
    assert not any(n in page for n in ("Alpha", "Bravo", "Charlie", "Delta", "9,000"))    # public: no horse, no balance
    for t in (world.at["t"] + timedelta(minutes=10), OPEN.replace(hour=8)):     # the second schedule finds the day done
        world.at["t"] = t
        assert LB.trade(DAY, live=False) == 0 and world.store == before and "Nothing left to do" in world.page()
    assert LB.trade(DAY - timedelta(days=1), live=False) == 0 and world.store == before           # another day: nothing


def test_the_nights_page_says_what_came_of_the_day(world):
    assert LB.trade(DAY, live=False) == 0
    n, world.at["t"] = len(world.page()), OPEN.replace(hour=23, minute=5)
    assert LB.settle_days(DAY, 1, live=False) == 0         # the books not settled yet: said, and read again tomorrow
    assert "- 4 not settled yet" in world.page()[n:] and world.summary()["settled"]["unsettled"] == 4
    world.acct.closed = {A: {"status": "WINNER", "sp": {"actualSP": 6.0}}, B: {"status": "LOSER", "sp": {"actualSP": 6.0}},
                         C: {"status": "REMOVED"}, D: {"status": "LOSER", "sp": {"actualSP": 9.0}}}
    n = len(world.page())
    assert LB.settle_days(DAY + timedelta(days=1), 3, live=False) == 0 and world.acct.sent == []
    page, r = world.page()[n:], world.summary()["settled"]
    assert f"Result after commission: +GBP{r['locked_after_commission']:,.2f} with every lay closed evenly at the SP" in page
    assert "3 ran, 1 won, 1 did not run." in page and "2026-12-28: no run on record" in page and "tonight" not in page
    assert not any(h in page for h in ("Alpha", "Bravo", "Charlie", "Delta"))
    again = dict(world.store)
    assert LB.settle_days(DAY + timedelta(days=2), 3, live=False) == 0 and world.store == again   # settled once


def test_a_day_killed_before_its_summary_is_still_settled_with_its_totals(world):
    assert LB.trade(DAY, live=False) == 0
    whole = world.summary()
    del world.store["laybook/paper/2026-12-27/summary.json"]
    world.at["t"] = OPEN.replace(hour=23)
    assert LB.settle_days(DAY, 1, live=False) == 0
    assert {k: world.summary()[k] for k in ("horses", "staked", "liability")} == {k: whole[k] for k in ("horses", "staked", "liability")}


def test_a_live_run_that_dies_unclosed_goes_red_and_settle_closes_it(world, capsys):
    world.acct.trouble = {n: "refuse" for n in range(2, 2000)}               # no back at the SP is ever taken
    assert LB.trade(DAY, live=True) == 1
    assert "::error::NOT CLOSED" in capsys.readouterr().out
    assert len(world.acct.ours("LAY")) == 1 and world.at["t"] == OPEN.replace(hour=7, minute=40)
    world.acct.trouble = {}
    assert "NOT CLOSED: 1 lay without" in world.page() and "real orders" in world.page()
    n = len(world.page())
    assert LB.settle_days(DAY, 1, live=True) == 0 and _held_by_backs(world.acct) and "NOT CLOSED" not in world.page()[n:]
    assert not any(k.startswith("laybook/paper") for k in world.store)


def test_settle_leaves_the_day_to_the_trade_step_while_it_may_be_at_work(world):
    """Run by hand at 05:20 with the trade step still retrying, it would have backed the same lay a second time."""
    world.acct.trouble = {2: "refuse"}
    world.at["t"] = OPEN
    s = LB.session(DAY, True, {}, CFG, world.cfg, lambda: world.at["t"])
    s.prices.update({(M1, A): 50.0, (M1, B): 50.0})
    s.step()
    sent = len(world.acct.sent)
    assert s.unclosed()
    assert LB.settle_days(DAY, 1, live=True) == 0 and len(world.acct.sent) == sent
    assert not any("settled" in v.decode() for k, v in world.store.items() if k.endswith("summary.json"))


def test_settle_goes_red_when_it_cannot_say_or_do(world, capsys):
    world.acct.trouble = {n: "refuse" for n in range(2, 2000)}
    assert LB.trade(DAY, live=True) == 1
    capsys.readouterr()
    assert LB.settle_days(DAY, 1, live=False) == 1         # the switch turned off: it can only say so
    assert "LAY_BOOK_LIVE=yes" in capsys.readouterr().out and world.acct.ours("BACK") == []
    world.acct.trouble, world.acct.blind = {}, True
    assert LB.settle_days(DAY, 1, live=True) == 1 and world.acct.ours("BACK") == []
    assert "was not read" in capsys.readouterr().out
    world.store.clear()                                    # nothing known to be open, and nothing that could say so
    world.acct.orders.clear()
    assert LB.settle_days(DAY, 1, live=True) == 1
    world.at["t"] = OPEN.replace(hour=23)                  # the night's settle: every race is off
    assert LB.settle_days(DAY, 1, live=True) == 0


@pytest.mark.parametrize("how", ["refuse", "timeout_not_placed"])
def test_an_earlier_runs_open_lay_is_closed_while_the_prices_are_waited_for(world, monkeypatch, how):
    """Refused: known not to be placed, at once. Unclear: once three minutes of the record have not shown it."""
    world.acct.trouble = {2: how}
    world.at["t"] = OPEN
    LB.session(DAY, True, {(M1, A): 50.0, (M1, B): 50.0}, CFG, world.cfg, lambda: world.at["t"]).step()
    _served(world, monkeypatch)
    closed, mend = [], LB.LaySession.mend
    monkeypatch.setattr(LB.LaySession, "mend", lambda s: mend(s) and (s.unclosed() or closed.append(world.at["t"]) or True))
    assert LB.trade(DAY, live=True) == 1                   # red: the prices never came
    assert _held_by_backs(world.acct) and len(world.acct.ours("BACK")) == len(world.acct.ours("LAY")) == 2
    assert closed[0] <= OPEN + timedelta(minutes=4)


@pytest.mark.parametrize("late", [(7, 32), (9, 0)])
def test_a_run_started_after_the_window_still_closes_what_was_left(world, late):
    world.acct.trouble = {n: "refuse" for n in range(2, 2000)}
    world.at["t"] = OPEN
    LB.session(DAY, True, {(M1, A): 50.0, (M1, B): 50.0}, CFG, world.cfg, lambda: world.at["t"]).step()     # and its runner is lost
    world.at["t"], world.preds = OPEN.replace(hour=late[0], minute=late[1]), None
    world.acct.trouble = {n: "refuse" for n in range(world.acct.placed + 1, world.acct.placed + 3)}
    assert LB.trade(DAY, live=True) == 0 and _held_by_backs(world.acct) and world.read_at == []
    assert world.summary("live")["horses"] == 1 and "- 1 horse laid" in world.page()           # the day it could not write up


@pytest.mark.parametrize("how", ["lost", "timeout"])
def test_a_lay_lost_in_the_last_minute_is_waited_for(how):
    acct = Account(trouble={1: how})
    s = _session(acct, now=OPEN.replace(hour=7, minute=30), day_liability=400.0)
    acct.hidden = True

    def sleep(x):
        s.at["t"] += timedelta(seconds=x)
        acct.hidden = s.at["t"] < OPEN.replace(hour=7, minute=32)
    s.run(sleep=sleep)
    assert len(acct.ours("LAY")) == 1 and _held_by_backs(acct)


def test_a_lay_found_on_the_record_by_a_new_run_waits_for_its_back_to_show():
    """The run before died after the lay and its back, its ledger lost and the back slow to show: not backed again."""
    acct = Account()
    _step(_session(acct, day_liability=400.0))
    back = acct.ours("BACK")[0]
    acct.orders.remove(back)
    again = _session(acct, day_liability=400.0, now=OPEN + timedelta(minutes=1))
    _step(again)
    assert acct.ours("BACK") == [] and again.unclosed()
    acct.orders.append(back)
    _step(again)
    assert _held_by_backs(acct) and not again.unclosed()
    acct.orders.remove(back)                               # it never went: backed after the three minutes
    lost = _session(acct, day_liability=400.0)
    for _ in range(4):
        _step(lost)
    assert _held_by_backs(acct) and not lost.unclosed()
    cut = _session(acct, day_liability=400.0)              # the ledger's last line the lay: the same wait
    cut.restore([r for r in _ledger_rows(lost) if r["event"] == "sync"])
    assert cut.held[(M2, D)].unclear is not None


def test_only_races_betfair_bets_at_the_sp_are_laid(world):
    world.acct.no_sp = {M2}
    assert LB.trade(DAY, live=True) == 0
    assert {o["marketId"] for o in world.acct.ours("LAY")} == {M1}


def _blank(monkeypatch):
    monkeypatch.setattr(BetfairData, "markets", lambda self, *a: [])
    monkeypatch.setattr(Account, "_api_call", lambda self, method, params: [])


@pytest.mark.parametrize("card", [True, False])
def test_a_day_with_no_racing_is_no_error(world, monkeypatch, card):
    """23 to 25 Dec 2026: no market on Betfair, the served file holding another day's card on two of the days (723 runners on
    Christmas Day) and never written on the third."""
    _blank(monkeypatch)
    _served(world, monkeypatch)
    if card:
        world.store[f"predictions/{DAY}.csv"] = _preds().to_csv(index=False).encode()
    assert LB.trade(DAY, live=False) == 0 and world.at["t"] < OPEN              # said at once, nothing waited for
    assert "Nothing was laid: no UK or Irish racing today." in world.page() and "tonight" not in world.page()
    assert "laybook/paper/2026-12-27/ledger.csv" not in world.store             # not a day worked: the forward test skips it
    world.at["t"] = OPEN.replace(hour=23)
    assert LB.settle_days(DAY, 3, live=False) == 0
    assert world.page().count("no UK or Irish racing today") == 2 and "2026-12-26: no run on record" in world.page()


def test_prices_that_never_come_turn_the_run_red_in_words(world, monkeypatch, capsys):
    """24 Dec 2026: the predictions job failed and nothing was written."""
    _served(world, monkeypatch)
    assert LB.trade(DAY, live=False) == 1 and OPEN.replace(hour=7, minute=30) <= world.at["t"] < OPEN.replace(hour=7, minute=36)
    assert "Nothing was laid: no prices: predictions/2026-12-27.csv could not be read" in world.page()
    assert "::error::The lay book's morning was not worked" in capsys.readouterr().out
    assert "laybook/paper/2026-12-27/ledger.csv" not in world.store


def test_prices_that_land_late_or_are_served_again_are_taken_up(world, monkeypatch):
    """First no file, then another day's card under the day's name, then the day's own: the run is still there for it."""
    _served(world, monkeypatch)
    another, own = _preds(runner_name=["Echo", "Foxtrot", "Golf", "Hotel"]), _preds()

    def sleep(x):
        world.at["t"] += timedelta(seconds=x)
        for minute, card in ((5, another), (10, own)):
            if world.at["t"] >= OPEN + timedelta(minutes=minute):
                world.store[f"predictions/{DAY}.csv"] = card.to_csv(index=False).encode()
    monkeypatch.setattr(LB._time, "sleep", sleep)
    assert LB.trade(DAY, live=False) == 0
    out = world.summary()
    assert out["horses"] == 4 and "05:24" <= out["first_minute"] <= "05:26"


def test_a_closing_model_that_cannot_be_read_turns_the_run_red_at_once(world, monkeypatch):
    monkeypatch.setattr(LB, "_closing_model", lambda path: (_ for _ in ()).throw(FileNotFoundError(path)))
    assert LB.trade(DAY, live=False) == 1 and world.at["t"] < OPEN and world.read_at == []
    assert "the closing model could not be read" in world.page()


@pytest.mark.parametrize("what", ["stop", "ledger", "steps"])
def test_a_morning_that_could_not_be_worked_is_red_and_one_the_owner_stopped_is_not(world, monkeypatch, what):
    S3 = LB._s3

    class Broken(S3):
        def get_object(self, Bucket, Key):
            if what == "ledger" and Key.startswith("trading/live"):
                raise _S3Error("AccessDenied")
            return super().get_object(Bucket, Key)

        def head_object(self, Bucket, Key):
            if what == "stop":
                raise _S3Error("403")
            super().head_object(Bucket, Key)
    monkeypatch.setattr(LB, "_s3", Broken)
    if what == "steps":
        monkeypatch.setattr(PaperLays, "books", lambda *a: (_ for _ in ()).throw(RuntimeError("no books")))
    assert LB.trade(DAY, live=False) == 1 and "New lays stopped: " in world.page()
    assert world.summary()["minutes_looked"] == 0 and world.summary()["why_not"]
    monkeypatch.setattr(LB, "_s3", S3)
    world.store.clear()
    world.at["t"], world.store["laybook/STOP"] = OPEN, b""
    assert LB.trade(DAY, live=False) == 0 and "New lays stopped: laybook/STOP is there." in world.page()


def test_a_cancelled_run_keeps_its_day_and_the_second_takes_the_morning_up(world, monkeypatch):
    """Which is why a cancel is no stop (lay-book.yml says so): a STOP object is."""
    told = {}
    monkeypatch.setattr(LB.signal, "signal", told.__setitem__)
    world.acct.books = {M1: {A: [(5.0, 30.0)]}, M2: {C: [(5.0, 30.0)]}}
    world.preds = world.preds[world.preds["runner_name"].isin(["Alpha (IRE)", "Charlie"])]
    close = LB.LaySession.close
    monkeypatch.setattr(LB.LaySession, "close", lambda s, key: told[LB.signal.SIGINT]() or close(s, key))
    assert LB.trade(DAY, live=True) == 0                   # told in the middle of an order: it is backed, and no other goes
    assert len(world.acct.ours("LAY")) == 1 and _held_by_backs(world.acct) and world.summary("live")["horses"] == 1
    monkeypatch.setattr(LB.LaySession, "close", close)
    assert LB.trade(DAY, live=True) == 0 and len(world.acct.ours("LAY")) > 1 and _held_by_backs(world.acct)
    world.store["laybook/STOP"], n = b"", len(world.acct.sent)
    world.at["t"] = OPEN.replace(hour=6)
    assert LB.trade(DAY, live=True) == 0 and len(world.acct.sent) == n


def test_a_morning_no_run_worked_is_said_by_the_one_that_starts_late(world):
    """The runner offline from 03:35 to 09:00 UK: green runs that say nothing would hide a lost day."""
    world.at["t"] = OPEN.replace(hour=9)
    assert LB.trade(DAY, live=False) == 1 and "no run was at work between 05:15 and 07:30 UK" in world.page()
    assert world.read_at == [] and "laybook/paper/2026-12-27/ledger.csv" not in world.store


def test_a_dropped_connection_at_the_start_is_tried_again_and_a_refused_login_never(world, monkeypatch, capsys):
    tries = []

    def login(self):
        tries.append(world.at["t"])
        if len(tries) < 3:
            raise ConnectionError("no route")
    monkeypatch.setattr(Account, "login", login)
    assert LB.trade(DAY, live=False) == 0 and len(tries) == 3 and world.summary()["horses"] == 4
    tries.clear()
    world.store.clear()
    world.at["t"] = OPEN
    monkeypatch.setattr(Account, "login", lambda self: tries.append(1) or (_ for _ in ()).throw(
        LB.BetfairAPIError("Betfair login failed: INVALID_USERNAME_OR_PASSWORD")))
    monkeypatch.setenv("BETFAIR_APP_KEY", "delayed")
    assert LB.main(["--trade"]) == 1 and len(tries) == 1   # Betfair locks an account after refused logins: the live trader's
    assert "::error::The lay book's trade step did not finish (BetfairAPIError" in capsys.readouterr().out


def test_a_record_that_does_not_reach_s3_turns_the_run_red(world, monkeypatch, capsys):
    monkeypatch.setattr(LB, "s3_put", lambda *a: (_ for _ in ()).throw(_S3Error("503")))
    assert LB.trade(DAY, live=False) == 1 and "::error::The day's record was not written to S3" in capsys.readouterr().out


def test_a_full_disk_does_not_end_the_morning(world, monkeypatch):
    monkeypatch.setattr(Path, "write_bytes", lambda self, b: (_ for _ in ()).throw(OSError("No space left on device")))
    assert LB.trade(DAY, live=True) == 0 and _held_by_backs(world.acct)
    assert "laybook/live/2026-12-27/ledger.csv" in world.store


def test_a_missing_back_is_placed_at_settle_even_with_s3_down(world):
    world.acct.trouble = {n: "refuse" for n in range(2, 2000)}
    assert LB.trade(DAY, live=True) == 1
    world.acct.trouble, world.s3_down = {}, True
    assert LB.settle_days(DAY, 1, live=True) == 1          # the results wait for S3; the lay does not
    assert _held_by_backs(world.acct)


def test_a_day_whose_runners_are_not_on_betfair_is_an_error(world):
    world.preds = _preds(runner_name=["Echo", "Foxtrot", "Golf", "Hotel"])
    assert LB.trade(DAY, live=False) == 1 and "is on Betfair's 2 markets" in world.page()


# ---------------------------------------------------------------------------------------------------- the switches

def test_real_orders_need_the_switch_the_flag_and_the_live_key(monkeypatch):
    on = {"LAY_BOOK_LIVE": "yes", "BETFAIR_LIVE_APP_KEY": "k", "BETFAIR_APP_KEY": "k"}
    assert LB.live_allowed(on)
    for off in ({"LAY_BOOK_LIVE": "no"}, {"BETFAIR_APP_KEY": "delayed"}, {"BETFAIR_LIVE_APP_KEY": ""}):
        assert not LB.live_allowed({**on, **off})
    assert not LB.live_allowed({"TRADING_LIVE": "yes", "MORNING_LIVE": "yes"})
    ran = []
    monkeypatch.setattr(LB, "trade", lambda day, live: ran.append(live) or 0)
    for k, v in on.items():
        monkeypatch.setenv(k, v)
    assert LB.main(["--trade", "--live"]) == 0 and ran == [True]
    assert LB.main(["--trade"]) == 1 and ran == [True]     # paper never reads the live key
    monkeypatch.setenv("BETFAIR_APP_KEY", "delayed")
    assert LB.main(["--trade", "--live"]) == 0 and ran == [True, False]


#: a clock and a timeout for the workflow's shell: the hour is $NOW, and the trader is named, not run
SHIMS = {"date": '''#!/bin/bash
if [ "$*" = "+%s" ]; then echo "$NOW"
elif [ "$1" = -d ] && [ "$2" = 07:43 ]; then /bin/date -d "$(/bin/date -d "@$NOW" +%F) 07:43" +%s
else exec /bin/date "$@"; fi
''', "timeout": '''#!/bin/bash
echo "RAN key=$BETFAIR_APP_KEY $*"
'''}


@pytest.mark.skipif(not Path("/bin/date").exists(), reason="needs bash and GNU date")
@pytest.mark.parametrize("now,step,kw,want", [
    ("2026-12-27T03:44", "trade", {}, "14340 --trade"),                            # winter, on time: to 07:43 UK
    ("2026-07-01T03:44", "trade", {}, "10740 --trade"),                            # summer
    ("2026-12-27T07:41", "trade", {}, "300 --trade"),                              # late: only a lay left open is looked for
    ("2026-07-01T16:00", "trade", {}, "300 --trade"),
    ("2026-12-27T23:06", "settle", {}, "600 --settle --date 2026-12-27"),
    ("2026-07-01T23:06", "settle", {}, "600 --settle --date 2026-07-01"),          # past midnight in the UK
    ("2026-12-28T04:30", "settle", {}, "600 --settle --date 2026-12-27"),          # held behind another job overnight
    ("2026-12-27T07:50", "settle", {"EVENT": "workflow_dispatch"}, "600 --settle"),
    ("2026-12-27T07:50", "settle", {"EVENT": "workflow_dispatch", "DAY": "2026-12-26"}, "600 --settle --date 2026-12-26"),
    ("2026-12-27T03:44", "trade", {"LAY_BOOK_LIVE": "yes"}, "14340 --trade --live"),
    ("2026-12-27T03:44", "trade", {"LAY_BOOK_LIVE": "yes", "BETFAIR_LIVE_APP_KEY": ""}, "14340 --trade"),
    ("2026-12-27T07:50", "look", {"EVENT": "workflow_dispatch", "LAY_BOOK_LIVE": "yes"}, "600 --look"),   # the delayed key, never --live
    ("2026-12-27T03:44", "trade", {"DAY": "27/12/2026; id"}, None)])
def test_the_jobs_shell_gives_the_trader_its_day_its_time_and_its_key(tmp_path, now, step, kw, want):
    import subprocess
    import yaml
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "lay-book.yml").read_text())["jobs"]["lay-book"]
    run = next(s["run"] for s in job["steps"] if s.get("name", "").startswith("Trade or settle"))
    for name, text in SHIMS.items():
        (tmp_path / name).write_text(text)
        (tmp_path / name).chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "NOW": str(int(datetime.fromisoformat(now).replace(tzinfo=UTC).timestamp())),
           "STEP": step, "EVENT": "schedule", "DAY": "", "LAY_BOOK_LIVE": "no", "BETFAIR_APP_KEY": "delayed",
           "BETFAIR_LIVE_APP_KEY": "real", **kw}
    got = subprocess.run(["bash", "-e", "-c", run], env=env, capture_output=True, text=True)
    if want is None:
        assert got.returncode == 1 and "RAN" not in got.stdout
        return
    secs, args = want.split(" ", 1)
    key = "real" if "--live" in args else "delayed"
    assert got.returncode == 0 and got.stdout.splitlines()[-1] == \
        f"RAN key={key} -s INT -k 60 {secs} nice -n 10 python -m laybook.live {args}", got.stdout + got.stderr
    assert ("real orders on" in got.stdout) == (key == "real") and ("::warning::" in got.stdout) == (
        kw.get("BETFAIR_LIVE_APP_KEY") == "")


def test_only_a_live_session_can_send_an_order():
    src = (ROOT / "laybook" / "live.py").read_text()
    assert src.count("LiveLays") == 3 and "(LiveLays if live else PaperLays)(BetfairData())" in src
    assert "placeOrders" not in src
    assert not hasattr(PaperLays, "orders") and not hasattr(PaperLays, "_place")


def test_the_live_trader_knows_nothing_of_the_lay_book():
    paths = [ROOT / "auto_trade.py", ROOT / "betfair_recorder.py", *(ROOT / "trading").glob("*.py"),
             *(ROOT / "morning").glob("*.py")]
    for p in paths:
        assert not re.search(r"laybook", p.read_text()), p
    assert json.loads((ROOT / "laybook" / "config.json").read_text()) == CFG


# ---------------------------------------------------------------------------------- the review of 26 Dec 2026
def _at_risk(acct, sid):
    return sum(o["risk"] for o in acct.ours("LAY") if o["selectionId"] == sid)


def test_a_horse_never_passes_its_own_liability_when_its_price_shortens_or_down_the_ladder():
    acct = Account()
    acct.books = {M1: {A: [(5.0, 500.0)], B: [(900.0, 1.0)]}, M2: {C: [(5.0, 2.0), (5.1, 3.0), (5.2, 500.0)], D: [(900.0, 1.0)]}}
    s = _session(acct)
    _step(s)
    assert _at_risk(acct, A) > 399 and _at_risk(acct, C) > 380
    acct.books[M1][A] = [(3.0, 500.0)]                     # the rule by stake would now want GBP100 more at 3.0
    _step(s)
    assert _at_risk(acct, A) <= 400.0 + 1e-6 and _at_risk(acct, C) <= 400.0 + 1e-6 and _held_by_backs(acct)


def test_a_missing_lay_is_taken_up_at_its_own_price_not_the_horses_average():
    acct = Account()
    s = _session(acct)
    s._took((M1, A), 55.0, 2.0)
    s.held[(M1, A)].closed = 55.0
    for stake, price in ((55.0, 2.0), (45.0, 5.0)):
        acct.orders.append({"betId": f"x{price}", "marketId": M1, "selectionId": A, "side": "LAY", "orderType": "LIMIT",
                            "customerOrderRef": LB.ref(DAY, A), "sizeMatched": stake, "averagePriceMatched": price,
                            "risk": stake * (price - 1), "status": "EXECUTION_COMPLETE"})
    assert s.sync() and s.held[(M1, A)].liability == pytest.approx(235.0)
    assert s.algo.day_liability_used == pytest.approx(235.0)


@pytest.mark.parametrize("kind", ["MARKET_ON_CLOSE", "LIMIT"])
def test_a_back_placed_by_hand_closes_the_lay_and_is_never_doubled(kind):
    acct = Account(trouble={2: "refuse"})
    s = _session(acct, day_liability=400.0)
    _step(s)
    (key,), owed = s.unclosed(), s.held[s.unclosed()[0]].owed
    hand = {"betId": "hand", "marketId": key[0], "selectionId": key[1], "side": "BACK", "orderType": kind, "risk": 0.0}
    acct.orders.append({**hand, "status": "EXECUTABLE", "bspLiability": owed, "sizeMatched": 0.0} if kind != "LIMIT" else
                       {**hand, "status": "EXECUTION_COMPLETE", "sizeMatched": owed + 30.0, "averagePriceMatched": 5.0})
    _step(s)
    again = _session(acct, now=s.at["t"], day_liability=400.0)          # and the next run, from Betfair's record alone
    again.restore(_ledger_rows(s))
    _step(again)
    assert acct.ours("BACK") == [] and not s.unclosed() and not again.unclosed() and not s.over() and not s.halt
    assert LB.unclosed_code(again) == 0


def test_a_hand_back_still_waiting_for_a_price_closes_nothing():
    acct = Account(trouble={2: "refuse"})
    s = _session(acct, day_liability=400.0)
    _step(s)
    key = s.unclosed()[0]
    acct.orders.append({"betId": "hand", "marketId": key[0], "selectionId": key[1], "side": "BACK", "orderType": "LIMIT",
                        "risk": 0.0, "status": "EXECUTABLE", "sizeMatched": 0.0, "priceSize": {"price": 20.0, "size": 50.0}})
    _step(s)
    assert len(acct.ours("BACK")) == 1 and _held_by_backs(acct)


def test_a_hand_back_cashed_out_closes_nothing():
    acct = Account(trouble={2: "refuse"})
    s = _session(acct, day_liability=400.0)
    _step(s)
    key = s.unclosed()[0]
    for side in ("BACK", "LAY"):
        acct.orders.append({"betId": f"hand{side}", "marketId": key[0], "selectionId": key[1], "side": side, "risk": 0.0,
                            "orderType": "LIMIT", "status": "EXECUTION_COMPLETE", "sizeMatched": 50.0, "averagePriceMatched": 9.0})
    _step(s)
    assert len(acct.ours("BACK")) == 1 and _held_by_backs(acct) and not s.unclosed()


def test_a_run_whose_last_read_failed_is_red_while_a_race_is_ahead(monkeypatch, capsys):
    slept, acct = [], Account()
    monkeypatch.setattr(LB._time, "sleep", slept.append)
    s = _session(acct)
    acct.blind = True
    assert LB.unclosed_code(s) == 1 and "was not read at the end" in capsys.readouterr().out
    s.at["t"] += timedelta(hours=9)                        # every race is off
    assert LB.unclosed_code(s) == 0


def test_a_lay_that_ran_without_its_back_is_said_by_the_settle(monkeypatch, capsys):
    acct = Account()
    acct.closed = {A: {"status": "WINNER", "sp": {"actualSP": 6.0}}}
    acct.cleared = [{"marketId": M1, "selectionId": A, "sizeSettled": 100.0, "side": "LAY",
                     "customerOrderRef": f"dlb1227{A}", "priceMatched": 5.0, "profit": -400.0}]
    out, *_ = _settle(monkeypatch, "live", _rows((M1, A, "Alpha", 100.0, 5.0, 0.0)), acct)
    assert out["not_closed"] == 1 and out["pnl"] == -400.0
    assert "::error::RAN NOT CLOSED: GBP100.00 laid on Alpha" in capsys.readouterr().out
    # backed by hand after the last run: Betfair's record says so, the ledger cannot
    acct.cleared.append({"marketId": M1, "selectionId": A, "sizeSettled": 100.0, "side": "BACK", "priceMatched": 6.0, "profit": 500.0})
    out, *_ = _settle(monkeypatch, "live", _rows((M1, A, "Alpha", 100.0, 5.0, 0.0)), acct)
    assert out["not_closed"] == 0 and "RAN NOT CLOSED" not in capsys.readouterr().out


def test_a_lay_that_ran_open_turns_only_its_first_settle_red(monkeypatch, capsys):
    done = {"day": "2026-12-27", "mode": "live", "horses": 1, "staked": 100.0, "liability": 400.0, "settled": {
        "horses": 1, "winners": 1, "void": 0, "unsettled": 0, "not_closed": 1, "locked_after_commission": 16.3,
        "pnl_after_commission": -400.0}}
    store = {"laybook/live/2026-12-27/summary.json": json.dumps(done).encode(),
             "laybook/live/2026-12-27/ledger.csv": LB.ledger_bytes(_rows((M1, A, "Alpha", 100.0, 5.0, 0.0)))}
    monkeypatch.setattr(LB, "s3_read", lambda key, **k: store.get(key))
    assert LB.settle(DAY, "live", None, CFG)["again"] and "its first settle run" in "".join(LB.words({**done, "again": True}))


@pytest.mark.parametrize("backed, red", [(0.0, True), (100.0, False)])
def test_a_paper_run_says_a_real_lay_was_left_open(monkeypatch, capsys, backed, red):
    raw = LB.ledger_bytes(_rows((M1, A, "Alpha", 100.0, 5.0, backed)))
    monkeypatch.setattr(LB, "s3_read", lambda key, **k: raw if key == "laybook/live/2026-12-27/ledger.csv" else None)
    assert LB.live_left(DAY) is red and ("NOT CLOSED: 1 real lay" in capsys.readouterr().out) is red
    monkeypatch.setattr(LB, "s3_read", lambda key, **k: (_ for _ in ()).throw(ConnectionError("no route")))
    assert LB.live_left(DAY)

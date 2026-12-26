"""The morning models live (morning/live.py; the owner, 4 Nov 2026: "Create two live models; Steamers, Quick
Returners", WIN only, "half stakes", the live trader's horses left out, no order before 10:00 UK). Fixtures only: a
stand-in exchange records every order; nothing reaches Betfair."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from morning import live as ML
from morning import select as S
from trading.exchange import Book, Fill, Market, Quote, tick_up

DAY = date(2026, 11, 5)                                   # GMT: 10:00 UK is 10:00 UTC
OFF = datetime(2026, 11, 5, 13, 30, tzinfo=timezone.utc)
MID = "1.900"
A, B, C = 11, 12, 13


class Stand:
    """An exchange that fills every back at the best price offered at or above the limit, and records the orders."""

    def __init__(self, backs=None, status="OPEN", lay_status=("PENDING",)):
        self.orders, self.calls, self.lays = [], [], []
        self.lay_status = list(lay_status)
        self.backs = backs or {A: [(6.0, 500.0)], B: [(2.0, 500.0)], C: [(80.0, 50.0)]}
        self.status = status

    def books(self, ids, with_sp=False):
        self.calls.append(("books", tuple(ids)))
        return {MID: Book(MID, self.status, False, 1e5, {s: Quote(s, back=list(v)) for s, v in self.backs.items()})}

    def back(self, market_id, selection_id, price, size, ref, min_fill=2.0):
        self.orders.append({"mid": market_id, "sid": selection_id, "price": price, "size": size, "ref": ref,
                            "min_fill": min_fill})
        best = self.backs[selection_id][0][0]
        return Fill(market_id, selection_id, "BACK", "LIMIT", price, size, matched=size, avg_price=best,
                    bet_id=f"b{len(self.orders)}", status="SUCCESS")

    def lay_at_bsp(self, market_id, selection_id, liability, ref):
        self.lays.append({"mid": market_id, "sid": selection_id, "liability": liability, "ref": ref})
        st = self.lay_status.pop(0) if len(self.lay_status) > 1 else self.lay_status[0]
        return Fill(market_id, selection_id, "LAY", "MARKET_ON_CLOSE", 0.0, liability, bet_id=f"l{len(self.lays)}",
                    status=st, error="" if st == "PENDING" else st)


def _sel(rows):
    return pd.DataFrame([{"model": m, "market_id": MID, "selection_id": s, "horse_name": f"H{s}", "pred": 0.1}
                         for m, s in rows])


def _session(rows, x=None, live_ledger=None, stopped=lambda: False, off=OFF):
    m = Market(MID, "Kempton", "GB", off, runners={A: "HA", B: "HB", C: "HC"})
    return ML.MorningSession(x or Stand(), DAY, _sel(rows), [m], "live",
                             live_ledger=(lambda: live_ledger), stopped=stopped)


def _clock(start):
    t = {"now": start}

    def now():
        return t["now"]

    def sleep(s):
        t["now"] += timedelta(seconds=s)
    return now, sleep


def test_no_order_before_ten_uk():
    s = _session([("steamer", A)])
    now, sleep = _clock(datetime(2026, 11, 5, 8, 5, tzinfo=timezone.utc))
    led = ML.run(s, now=now, sleep=sleep)
    assert s.x.orders and led[0]["event"] == "back"
    assert pd.Timestamp(led[0]["ts"]) == pd.Timestamp("2026-11-05T10:00:00Z")
    # and nothing at all, not even a book read, at any minute before
    s2 = _session([("steamer", A)])
    t = datetime(2026, 11, 5, 7, 0, tzinfo=timezone.utc)
    while t < ML.uk_at(DAY, ML.ENTRY_UK):
        s2.step(t)
        t += timedelta(minutes=1)
    assert s2.x.calls == [] and s2.x.orders == [] and s2.ledger == []


def test_ten_uk_is_nine_utc_in_summer():
    assert ML.uk_at(date(2026, 7, 1), ML.ENTRY_UK) == datetime(2026, 7, 1, 9, 0, tzinfo=timezone.utc)


def test_half_stakes_to_win_fifty_at_most_a_hundred_at_least_one():
    assert ML.TO_WIN == 50.0 and ML.MAX_STAKE == 100.0 and ML.DAY_LIMIT == 2000.0
    assert ML.to_win_stake(6.0) == pytest.approx(10.0)
    assert ML.to_win_stake(1.3) == pytest.approx(100.0)            # 166.67 capped
    assert ML.to_win_stake(80.0) == pytest.approx(0.63)
    s = _session([("steamer", A), ("steamer", B), ("steamer", C)])
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))
    ev = {r["selection_id"]: r for r in s.ledger if r["event"] != "trade_out"}
    assert ev[A]["event"] == "back" and ev[A]["asked"] == pytest.approx(10.0)
    assert ev[B]["event"] == "back" and ev[B]["asked"] == pytest.approx(50.0)
    assert ev[C]["event"] == "below_min"                            # GBP0.63: under Betfair's GBP1, not placed
    assert {o["sid"] for o in s.x.orders} == {A, B}


def test_the_limit_walks_the_ladder_to_95_percent_on_a_betfair_tick():
    assert ML.limit_price(6.0) == pytest.approx(5.7)
    assert ML.limit_price(2.0) == pytest.approx(1.9)
    assert ML.limit_price(13.5) == pytest.approx(tick_up(13.5 * 0.95)) == pytest.approx(13.0)
    assert ML.limit_price(1.01) == pytest.approx(1.01)
    for p in (1.37, 2.46, 3.35, 4.7, 7.8, 15.5, 26.0, 44.0, 95.0, 310.0):
        lim = ML.limit_price(p)
        assert lim == tick_up(lim) and p * 0.95 - 1e-9 <= lim <= p


def test_the_live_traders_horses_are_left_alone():
    led = pd.DataFrame({"event": ["back", "back", "skip"], "market_id": [MID, MID, MID], "selection_id": [A, B, C],
                        "matched": [12.5, 0.0, 0.0]}).to_csv(index=False).encode()
    s = _session([("steamer", A), ("quick_return", A), ("steamer", B)], live_ledger=led)
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))
    ev = {(r["model"], r["selection_id"]): r["event"] for r in s.ledger if r["event"] != "trade_out"}
    assert ev[("steamer", A)] == ev[("quick_return", A)] == "skipped_live"
    assert ev[("steamer", B)] == "back"                             # an unmatched live order does not count
    assert [o["sid"] for o in s.x.orders] == [B]


def test_references_are_the_models_own_never_the_live_traders():
    s = _session([("quick_return", A), ("steamer", A)])
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))
    refs = [o["ref"] for o in s.x.orders]
    assert refs == [f"mes1105{A}", f"meq1105{A}"]                   # the steamer's order first
    assert not any(r.startswith(ML.LIVE_TRADER_PREFIX) for r in refs)
    assert all(len(r) <= 32 for r in refs)
    assert ML.ours({"customerOrderRef": f"meq1105{A}"}, "quick_return", DAY)
    assert not ML.ours({"customerOrderRef": f"ash1105{A}"}, "quick_return", DAY)


def test_the_day_limit_is_per_model():
    s = _session([("steamer", A), ("quick_return", A)])
    s.staked["steamer"] = ML.DAY_LIMIT - 5.0
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))
    ev = {r["model"]: r["event"] for r in s.ledger if r["event"] != "trade_out"}
    assert ev == {"steamer": "day_limit", "quick_return": "back"}


def test_no_book_is_retried_to_quarter_past_then_dropped():
    x = Stand(status="SUSPENDED")
    s = _session([("steamer", A)], x=x)
    now, sleep = _clock(ML.uk_at(DAY, ML.ENTRY_UK))
    led = ML.run(s, now=now, sleep=sleep)
    assert x.orders == [] and [r["event"] for r in led] == ["no_book"]
    assert sum(c[0] == "books" for c in x.calls) == 16                # 10:00 to 10:15, each minute


def test_stop_places_nothing_and_a_race_about_to_go_is_not_bet():
    s = _session([("steamer", A)], stopped=lambda: True)
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))
    assert s.x.orders == [] and s.ledger[0]["event"] == "stopped"
    s = _session([("steamer", A)], off=ML.uk_at(DAY, ML.ENTRY_UK) + timedelta(minutes=1))
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))
    assert s.x.orders == [] and s.ledger[0]["event"] == "too_late"


class S3:
    """An S3 client on ``store``; a key not there answers as S3 does (NoSuchKey), and ``down`` raises for every key."""

    def __init__(self, store=None, down=None):
        self.store, self.down = store if store is not None else {}, down

    def get_object(self, Bucket, Key):
        import io
        if self.down is not None:
            raise self.down
        if Key not in self.store:
            raise _s3_error("NoSuchKey")
        return {"Body": io.BytesIO(self.store[Key])}

    def put_object(self, Bucket, Key, Body):
        self.store[Key] = Body


def _s3_error(code):
    from botocore.exceptions import ClientError
    return ClientError({"Error": {"Code": code, "Message": code}}, "GetObject")


def _use(monkeypatch, s3):
    monkeypatch.setattr(ML, "_s3", lambda **kw: s3)
    return s3


def test_only_s3s_own_no_such_key_reads_as_a_stop_object_not_there(monkeypatch):
    s3 = _use(monkeypatch, S3())
    assert ML.stop_set() is False and ML.s3_read("morning/STOP") is None         # a healthy S3 and no STOP object
    for key in ("morning/STOP", "trading/STOP"):
        s3.store = {key: b"by hand"}
        assert ML.stop_set() is True
    s3.store = {}
    for exc in (_s3_error("AccessDenied"), _s3_error("403"), _s3_error("SlowDown"), _s3_error("NoSuchBucket"),
                ConnectionError("no route")):
        s3.down = exc
        with pytest.raises(type(exc)):
            ML.stop_set()


def test_a_healthy_s3_with_no_stop_object_trades(monkeypatch):
    _use(monkeypatch, S3())
    s = _session([("steamer", A)], stopped=ML.stop_set)
    s.live_ledger = lambda: ML.s3_read("trading/live/2026-11-05/ledger.csv")      # the live trader has not bet yet
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))
    assert [r["event"] for r in s.ledger] == ["back", "trade_out"] and s.unread == ""


@pytest.mark.parametrize("unread", ["the STOP objects", "the live trader's ledger"])
def test_no_new_order_while_s3_will_not_say_and_the_lays_go_on(monkeypatch, unread):
    """Until 26 Dec 2026 a STOP that could not be read counted as not set, and a ledger of the live trader's that could
    not be read as no horse backed."""
    s3 = _use(monkeypatch, S3())
    x = Stand(lay_status=("FAILURE", "PENDING"))
    stopped = ML.stop_set if unread == "the STOP objects" else (lambda: False)
    s = _session([("steamer", A), ("steamer", B)], x=x, stopped=stopped)
    if unread != "the STOP objects":
        s.live_ledger = lambda: ML.s3_read("trading/live/2026-11-05/ledger.csv")
    t = ML.uk_at(DAY, ML.ENTRY_UK)
    x.backs.pop(B)                                                  # B has no book yet at 10:00
    s.step(t)
    assert [r["event"] for r in s.ledger] == ["back", "trade_out_failed"]
    x.backs[B], s3.down = [(2.0, 500.0)], _s3_error("AccessDenied")
    s.step(t + timedelta(minutes=1))                                # A's lay is sent again; B is not backed
    assert [r["event"] for r in s.ledger] == ["back", "trade_out_failed", "trade_out"]
    assert [o["sid"] for o in x.orders] == [A] and "AccessDenied" in s.unread
    s3.down = None
    s.step(t + timedelta(minutes=2))                                # read again, neither there: B is backed
    assert [o["sid"] for o in x.orders] == [A, B] and s.unread == ""


def _trade(monkeypatch, start, markets=True, s3=None, x=None):
    """ML.trade on ``DAY`` from ``start`` with a stand-in Betfair, S3 and clock: (its rows or exit code, x, minutes)."""
    import trading.exchange as TX
    at = {"now": start}

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at["now"]

    x = x or Stand()
    x.login = lambda: None
    x.markets = lambda *a: [Market(MID, "Kempton", "GB", OFF, runners={A: "HA", B: "HB", C: "HC"})] if markets else []
    _use(monkeypatch, s3 or S3())
    monkeypatch.setattr(TX, "BetfairData", lambda: None)
    monkeypatch.setattr(TX, "LiveExchange", lambda data: x)
    monkeypatch.setattr(ML, "datetime", Clock)
    sleep, run = (lambda s: at.update(now=at["now"] + timedelta(seconds=s))), ML.run
    monkeypatch.setattr(ML._time, "sleep", sleep)
    monkeypatch.setattr(ML, "run", lambda s: run(s, now=lambda: at["now"], sleep=sleep))
    try:
        got = ML.trade(DAY, live=True)
    except SystemExit as exc:
        got = exc.code
    return got, x, (at["now"] - start).total_seconds() / 60


SEL = f"morning/selections/{DAY}.csv"
CARD = (b"model,race_date,race_time,track,horse_name,pred\n"
        b"steamer,2026-11-05,1:30,Kempton,HA,0.1\nsteamer,2026-11-05,1:30,Kempton,HB,0.1\n")
EIGHT = datetime(2026, 11, 5, 8, 15, tzinfo=timezone.utc)


def test_a_days_selections_are_traded_as_before(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    s3 = S3({SEL: CARD})
    rows, x, mins = _trade(monkeypatch, EIGHT, s3=s3)
    assert [r["event"] for r in rows] == ["back", "trade_out"] * 2 and mins == pytest.approx(105, abs=1)
    assert b"trade_out" in s3.store[f"morning/live/{DAY}/ledger.csv"]


@pytest.mark.parametrize("body", [None, CARD, b"no racing: never any on 24 December\n"])
def test_a_day_with_no_racing_ends_at_once_and_green(monkeypatch, tmp_path, body):
    """24 Dec 2026: no file, 70 minutes of waiting (run 51543621376); 23 and 25 Dec: another day's card."""
    monkeypatch.chdir(tmp_path)
    s3 = S3({SEL: body} if body else {})
    got, x, mins = _trade(monkeypatch, EIGHT, markets=False, s3=s3)
    assert got == [] and mins == 0 and x.orders == [] and set(s3.store) <= {SEL}


def test_racing_and_no_selections_is_red(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    got, x, mins = _trade(monkeypatch, EIGHT)                       # late is waited for, to 10:10 UK
    assert got == 1 and x.orders == [] and mins == pytest.approx(115, abs=2)
    assert "::error::Nothing traded: Betfair has 1 UK and Irish win markets" in capsys.readouterr().out
    got, x, mins = _trade(monkeypatch, EIGHT, s3=S3({SEL: b"no racing: the live trader found none\n"}))
    assert got == 1 and x.orders == [] and mins == 0                # a wrong word is said at once: time to run it again
    old = CARD.replace(b"HA", b"In Limbo").replace(b"HB", b"Camshaft")  # another day's card, as on 23 and 25 Dec 2026
    got, x, mins = _trade(monkeypatch, EIGHT, s3=S3({SEL: old}))
    assert got == 1 and x.orders == [] and mins == 0 and "none of the day's 2 selections" in capsys.readouterr().out


def test_an_s3_that_never_answers_places_nothing_and_ends_red(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ML, "s3_get", lambda k: CARD)
    got, x, mins = _trade(monkeypatch, EIGHT, s3=S3(down=_s3_error("SlowDown")))
    assert got == 1 and x.orders == [] and x.lays == [] and "S3 would not say" in capsys.readouterr().out


def test_the_selection_job_writes_an_empty_day_and_a_missing_card_is_red(monkeypatch, capsys):
    s3 = _use(monkeypatch, S3())
    s3.list_objects_v2 = lambda **kw: {}
    monkeypatch.setattr(ML, "select_day", lambda day: pytest.fail("no selections are made on a day with no racing"))
    assert ML.main(["--select", "--date", "2026-12-24"]) == 0
    assert s3.store == {"morning/selections/2026-12-24.csv": b"no racing: never any on 24 December\n"}
    s3.store.clear()                                                # 23 Dec 2026: the live trader, 05:19 UTC, 0 markets
    none = {"trading/live/2026-12-23/summary.json": b'{"day": "2026-12-23", "markets": 0}'}
    s3.store.update(none)
    picks = pd.DataFrame({"model": ["steamer"], "track": ["Ayr"], "race_time": ["1:00"], "horse_name": ["HA"]})
    monkeypatch.setattr(ML, "select_day", lambda day: picks)        # there is a card: the selections are made all the same,
    assert ML.main(["--select", "--date", "2026-12-23"]) == 0       # the trader may have started before Betfair had its markets
    assert s3.store["morning/selections/2026-12-23.csv"].startswith(b"model,")
    for body in (b'{"day": "2026-11-05", "markets": 31}', b"{}", b"not json"):
        s3.store["trading/live/2026-11-05/summary.json"] = body
        assert ML.trader_found_none(DAY) == ""
    s3.down = ConnectionError("no route")
    assert ML.trader_found_none(DAY) == ""


def test_a_ledger_of_the_live_traders_that_cannot_be_read_holds_new_orders():
    assert ML.live_trader_backed(None) == set()                     # no ledger: no horse backed
    for body in (b"", b"<html>503</html>", b"event,market_id\nback,1.1\n"):
        with pytest.raises(Exception):
            ML.live_trader_backed(body)


def test_a_missing_card_turns_the_selection_job_red(monkeypatch, capsys):
    """24 Dec 2026, run 51529884803: the job said there was no card and was green, tee's exit code standing for its."""
    import json
    import sys
    import types
    import yaml
    s3 = _use(monkeypatch, S3({"paper/morning_edges/model/booster.txt": b"x",
                               "paper/morning_edges/model/meta.json": json.dumps({"threshold": 0.05}).encode()}))
    s3.list_objects_v2 = lambda **kw: {}
    monkeypatch.setitem(sys.modules, "lightgbm", types.SimpleNamespace(Booster=lambda model_str: None))
    with pytest.raises(SystemExit) as e:
        ML.main(["--select", "--date", str(DAY)])
    assert e.value.code == 1 and SEL not in s3.store
    assert "::error::No selections: no 06:00 card" in capsys.readouterr().out
    wf = yaml.safe_load((Path(ML.__file__).parents[1] / ".github/workflows/morning-models.yml").read_text())
    run = next(st["run"] for st in wf["jobs"]["select"]["steps"] if "morning.live --select" in st.get("run", ""))
    assert run.index("set -o pipefail") < run.index("| tee")


def test_nothing_after_quarter_past_ten():
    s = _session([("steamer", A)])
    s.step(ML.uk_at(DAY, ML.RETRY_UNTIL_UK) + timedelta(minutes=1))
    assert s.x.calls == [] and s.ledger == []


def test_live_needs_the_owners_switch():
    assert ML.live_switch_on({"MORNING_LIVE": "yes"})
    assert not ML.live_switch_on({"MORNING_LIVE": "no"}) and not ML.live_switch_on({})
    assert not ML.live_switch_on({"TRADING_LIVE": "yes"})           # the live trader's switch is not this one


def test_win_only_no_place_orders_and_the_only_lay_is_the_trade_out():
    src = Path(ML.__file__).read_text()
    assert '"place"' not in src and "MARKET_ON_CLOSE" not in src           # the lay is the exchange's, at the SP
    assert src.count("lay_at_bsp(") == 1
    assert ML.EXIT == {"steamer": "trade", "quick_return": "trade"}     # the owner, 16 Nov 2026


def test_each_back_is_laid_at_the_sp_for_its_winnings_under_its_own_reference():
    s = _session([("steamer", A), ("quick_return", B)])
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))
    # A: GBP10 matched at 6.0 -> winnings GBP50; B: GBP50 at 2.0 -> winnings GBP50
    assert s.x.lays == [{"mid": MID, "sid": A, "liability": pytest.approx(50.0), "ref": f"mes1105{A}"},
                        {"mid": MID, "sid": B, "liability": pytest.approx(50.0), "ref": f"meq1105{B}"}]
    lay = [r for r in s.ledger if r["event"] == "trade_out"]
    assert [r["model"] for r in lay] == ["steamer", "quick_return"] and all(r["status"] == "PENDING" for r in lay)


def test_winnings_under_ten_pounds_are_held_not_laid():
    s = _session([("steamer", B)], x=Stand(backs={B: [(1.15, 500.0)]}))
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))                              # GBP100 at 1.15: winnings GBP15, laid
    assert [l["liability"] for l in s.x.lays] == [pytest.approx(15.0)]
    s = _session([("steamer", B)], x=Stand(backs={B: [(1.05, 500.0)]}))
    s.step(ML.uk_at(DAY, ML.ENTRY_UK))                              # GBP100 at 1.05: winnings GBP5, held
    assert s.x.lays == [] and [r["event"] for r in s.ledger] == ["back", "held"]


def test_a_refused_lay_is_sent_again_and_an_unknown_one_never():
    x = Stand(lay_status=("FAILURE", "PENDING"))
    s = _session([("steamer", A)], x=x)
    now, sleep = _clock(ML.uk_at(DAY, ML.ENTRY_UK))
    led = ML.run(s, now=now, sleep=sleep)
    assert [r["event"] for r in led] == ["back", "trade_out_failed", "trade_out"] and len(x.lays) == 2
    x = Stand(lay_status=("UNKNOWN",))
    s = _session([("steamer", A)], x=x)
    now, sleep = _clock(ML.uk_at(DAY, ML.ENTRY_UK))
    led = ML.run(s, now=now, sleep=sleep)
    assert [r["event"] for r in led] == ["back", "trade_out_failed"] and len(x.lays) == 1


def test_the_lay_goes_in_even_with_the_stop_object():
    x = Stand(lay_status=("FAILURE", "PENDING"))
    on = {"stop": False}
    s = _session([("steamer", A)], x=x, stopped=lambda: on["stop"])
    t = ML.uk_at(DAY, ML.ENTRY_UK)
    s.step(t)
    on["stop"] = True                                               # STOP after the back: the hedge still goes
    s.step(t + timedelta(minutes=1))
    assert [r["event"] for r in s.ledger] == ["back", "trade_out_failed", "trade_out"]


def test_the_card_maps_to_the_tables_shape():
    assert S.split_claim("Young, Lauren(5)") == ("Young, Lauren", 5.0)
    assert S.split_claim("Hart, Jason") == ("Hart, Jason", 0.0)
    assert S.time12("14:05") == "2:05" and S.time12("12:05") == "12:05" and S.time12("1:30") == "1:30"
    names = pd.Series(["Racing TV Handicap Hurdle", "Novices' Chase", "Open NH Flat Race", "Maiden Stakes",
                       "Classified Stakes", "Bumper", "WTW Willis Flat Race", "Fri 30th Oct 2026"])
    going = pd.Series(["Soft", "Good", "Heavy", "Good To Firm", "Standard To Slow", "Soft", "Yielding", "Good"])
    assert S.card_code(names, going).tolist() == ["hurdle", "chase", "nhflat", "flat", "aw", "nhflat", "nhflat",
                                                  "unknown"]
    rows = pd.DataFrame({"horse_name": ["X", "Y", "Z", "W"], "rk": ["r1", "r1", "r1", "r2"],
                         "code": ["unknown", "unknown", "unknown", "unknown"]})
    hist = pd.DataFrame({"horse_name": ["X", "Y", "Z", "X"], "code": ["chase", "chase", "flat", "hurdle"],
                         "date": pd.to_datetime(["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-09"])})
    # last runs: X hurdle (its later run), Y chase, Z flat: an even split stays unknown; W has no history
    assert S.settle_unknown_codes(rows, hist).tolist() == ["unknown", "unknown", "unknown", "unknown"]
    hist.loc[3, "code"] = "chase"
    assert S.settle_unknown_codes(rows, hist).tolist() == ["chase", "chase", "chase", "unknown"]


def test_the_card_joins_the_history_in_the_tables_shape_and_order():
    from research.paper import morning_features as MF
    hist = pd.DataFrame({
        "race_date": ["2026-11-01", "2026-11-03"], "race_time": ["2:05", "1:30"], "track": ["Kempton", "Lingfield"],
        "race_name": ["Handicap", "Maiden Stakes"], "race_class": ["Class 5", "Class 4"], "horse_name": ["HA", "HB"],
        "trainer": ["T, A", "T, B"], "jockey_name": ["J, A", "J, B"], "jockeys_claim": [0.0, 3.0],
        "horse_age": [4.0, 3.0], "official_rating": [70.0, 0.0], "days_since_lr": [10.0, 20.0],
        "number_of_runners": [9.0, 8.0], "headgear": [None, "TT"], "placing_numerical": [1.0, 4.0],
        "bsp": [5.0, 9.0], "won": [1.0, 0.0], "placed": [1.0, 0.0], "morningwap": [6.0, 8.0],
        "morning_vol": [100.0, 80.0], "code": ["aw", "aw"], "hcap": [True, False], "race_has_winner": [True, True]})
    hist["date"] = pd.to_datetime(hist["race_date"])
    hist["rk"] = hist["race_date"] + "|" + hist["track"] + "|" + hist["race_time"]
    hist["fin"] = hist["placing_numerical"]
    hist["bsp_rank"] = 1.0
    hist["field"] = 1
    card = pd.DataFrame({"race_time": ["14:05"], "track": ["Kempton"], "race_name": ["Racing TV Handicap"],
                         "race_class": ["Class 5"], "horse_name": ["HA"], "trainer": ["T, A"],
                         "jockey_name": ["Young, Lauren(5)"], "horse_age": ["4"], "official_rating": ["72"],
                         "days_since_lr": ["3.0"], "number_of_runners": ["9"], "headgear": [None],
                         "going_description": ["Standard"]})
    fr = S.history_with_card(hist, card, "2026-11-04")
    assert fr["date"].dtype == hist["date"].dtype and fr["hcap"].dtype == bool
    t = fr[fr["race_date"] == "2026-11-04"].iloc[0]
    assert t["race_time"] == "2:05" and t["jockey_name"] == "Young, Lauren" and t["jockeys_claim"] == 5.0
    assert t["code"] == "aw" and bool(t["hcap"]) and pd.isna(t["bsp"]) and pd.isna(t["won"])
    x = MF.build(fr)
    today = x[x["race_date"] == "2026-11-04"].iloc[0]
    assert today["dslr"] == 3 and today["prev_fin"] == 1.0 and today["prev_bsp"] == 5.0 and today["runs_held"] == 1
    assert bool(MF.rule_qr(x[x["race_date"] == "2026-11-04"]).iloc[0]) is True


def test_settle_writes_the_bsp_and_the_clv_beside_betfairs_pnl(monkeypatch):
    """Live settle: P&L from Betfair's cleared orders under our references only; the BSP from the closed books and the
    CLV (average price / BSP - 1) on each back, for the dashboard."""
    import io
    import trading.exchange as TX
    store = {}
    led = pd.DataFrame([
        {"ts": "t", "mode": "live", "model": "steamer", "event": "back", "market_id": MID, "selection_id": A,
         "matched": 10.0, "avg_price": 6.0},
        {"ts": "t", "mode": "live", "model": "quick_return", "event": "back", "market_id": MID, "selection_id": B,
         "matched": 50.0, "avg_price": 2.0}])
    store[ML._key("live", DAY, "ledger.csv")] = ML._ledger_bytes(led.to_dict("records"))

    class X:
        def __init__(self, data):
            pass

        def login(self):
            pass

        def cleared(self, mids):
            return [{"marketId": MID, "selectionId": A, "side": "BACK", "customerOrderRef": f"mes{DAY:%m%d}{A}",
                     "profit": 50.0},
                    {"marketId": MID, "selectionId": A, "side": "LAY", "customerOrderRef": f"mes{DAY:%m%d}{A}",
                     "profit": -50.0},                            # the steamer's lay at the SP: a winner nets 0
                    {"marketId": MID, "selectionId": B, "side": "BACK", "customerOrderRef": f"meq{DAY:%m%d}{B}",
                     "profit": -50.0},
                    {"marketId": MID, "selectionId": C, "side": "BACK", "customerOrderRef": f"ash{DAY:%m%d}{C}",
                     "profit": 9.0}]

        def books(self, ids, with_sp=False):
            assert with_sp
            return {MID: Book(MID, "CLOSED", False, 1e5, {A: Quote(A, status="WINNER", bsp=5.0),
                                                          B: Quote(B, status="LOSER", bsp=2.5)})}

    monkeypatch.setattr(TX, "BetfairData", lambda: None)
    monkeypatch.setattr(TX, "LiveExchange", X)
    monkeypatch.setattr(ML, "s3_get", lambda k: store.get(k))
    monkeypatch.setattr(ML, "s3_put", lambda k, b, *a, **kw: store.__setitem__(k, b))
    s = ML.settle(DAY, live=True)
    out = pd.read_csv(io.BytesIO(store[ML._key("live", DAY, "ledger.csv")]))
    a, b = out.set_index("selection_id").loc[A], out.set_index("selection_id").loc[B]
    assert (a.result, a.pnl, a.bsp, a.clv) == ("WINNER", 0.0, 5.0, 0.2)          # back and lay summed
    assert (b.result, b.pnl, b.bsp, b.clv) == ("LOSER", -50.0, 2.5, -0.2)
    assert s["steamer"]["pnl_2pc"] == 0.0 and s["quick_return"]["pnl_2pc"] == -50.0


def test_paper_settle_adds_the_lay_at_the_sp(monkeypatch):
    """Paper: a steamer back of GBP10 at 6.0 laid at the SP for GBP50; it loses at a BSP of 5.0, so the lay wins
    50 / (5 - 1) = 12.50 and the bet nets +2.50. A back with no lay in the ledger (a refused one) is held."""
    import io
    import trading.exchange as TX
    store = {}
    led = pd.DataFrame([
        {"ts": "t", "mode": "paper", "model": "steamer", "event": "back", "market_id": MID, "selection_id": A,
         "matched": 10.0, "avg_price": 6.0},
        {"ts": "t", "mode": "paper", "model": "steamer", "event": "trade_out", "market_id": MID, "selection_id": A,
         "asked": 50.0, "status": "PENDING"},
        {"ts": "t", "mode": "paper", "model": "quick_return", "event": "back", "market_id": MID, "selection_id": B,
         "matched": 50.0, "avg_price": 2.0}])
    store[ML._key("paper", DAY, "ledger.csv")] = ML._ledger_bytes(led.to_dict("records"))

    class X:
        def __init__(self, data, **kw):
            pass

        def login(self):
            pass

        def books(self, ids, with_sp=False):
            return {MID: Book(MID, "CLOSED", False, 1e5, {A: Quote(A, status="LOSER", bsp=5.0),
                                                          B: Quote(B, status="WINNER", bsp=2.5)})}

    monkeypatch.setattr(TX, "BetfairData", lambda: None)
    monkeypatch.setattr(TX, "PaperExchange", X)
    monkeypatch.setattr(ML, "s3_get", lambda k: store.get(k))
    monkeypatch.setattr(ML, "s3_put", lambda k, b, *a, **kw: store.__setitem__(k, b))
    ML.settle(DAY, live=False)
    out = pd.read_csv(io.BytesIO(store[ML._key("paper", DAY, "ledger.csv")]))
    b = out[out.event == "back"].set_index("selection_id")
    assert b.loc[A, "pnl"] == pytest.approx(2.5) and b.loc[A, "result"] == "LOSER"
    assert b.loc[B, "pnl"] == pytest.approx(50.0)

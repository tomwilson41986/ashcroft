"""The top-up and staking flags of 30 Nov 2026 (the owner: "fix all of these"; ledger topup-fix-1130), each OFF by
default: topup_pretake (a top-up judged on the book as read before our own latest fill, audit MC-1 / EL-04 / DP4),
topup_clv_bar (a separate bar for top-ups) and target_by_hours (the to-win target by hours to the off). Toy books
and a paper exchange that takes what it fills out of the book it shows next: nothing here reaches Betfair, and
nothing is evaluated on these numbers."""

import copy
import math
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from trading import config as tc
from trading.exchange import Book, Market, PaperExchange, Quote
from trading.session import Position, Session
from trading.strategy import Decision

UTC = timezone.utc
DAY = date(2026, 10, 1)
START = datetime(2026, 10, 1, 8, 0, tzinfo=UTC)                     # 09:00 UK, inside the live window
LIVE = tc.load_config("trading/config_live.json", env={})


class ToyData:
    """A scripted book per market per step; the backs our paper exchange matched stay out of every later book (the
    trader's own take, as Betfair's book shows it after a fill)."""

    def __init__(self, markets, script):
        self._markets, self.script, self.step, self.taken = list(markets), script, 0, {}

    def login(self):
        return None

    def markets(self, start, end, countries=("GB", "IE")):
        return list(self._markets)

    def books(self, ids, with_sp=False):
        out = {}
        for mid in ids:
            steps = self.script.get(mid)
            if not steps:
                continue
            b = copy.deepcopy(steps[min(self.step, len(steps) - 1)])
            for sid, q in b.runners.items():
                kept = []
                for p, s in q.back:
                    left = s - self.taken.get((mid, sid, round(p, 2)), 0.0)
                    if left > 0.01:
                        kept.append((p, round(left, 2)))
                q.back = kept
            out[mid] = b
        return out

    def cleared(self, ids):
        return []


class ToyExchange(PaperExchange):
    def back(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0):
        book = self._books.get(market_id)
        q = book.runners.get(int(selection_id)) if book else None
        levels = list(q.back) if q is not None else []
        f = super().back(market_id, selection_id, price, size, ref, min_fill)
        left = f.matched
        for p, s in levels:                                          # best first, as the fill took them
            if p + 1e-9 < price or left <= 1e-9:
                break
            take = min(s, left)
            k = (market_id, int(selection_id), round(p, 2))
            self.data.taken[k] = self.data.taken.get(k, 0.0) + take
            left -= take
        return f


def _book(mid, backs, lays, traded=None, extra=None):
    """A race: runner i backs[i] (a list of (price, size) levels or one price) and lays[i] (one price)."""
    runners = {}
    for i, (b, la) in enumerate(zip(backs, lays)):
        levels = b if isinstance(b, list) else [(b, 500.0)]
        runners[i + 1] = Quote(i + 1, back=list(levels), lay=[(la, 500.0)],
                               traded=(traded[i] if traded else 0.0))
    return Book(market_id=mid, status="OPEN", inplay=False, total_matched=None, runners=runners)


def _session(cfg, races, script):
    """races: [(market_id, off, our prices)]; script: {market_id: [Book a step]}."""
    markets, preds = [], []
    for mid, off, ours in races:
        markets.append(Market(mid, "York", "GB", off, runners={i + 1: f"h{i + 1}" for i in range(len(ours))}))
        preds.append(pd.DataFrame({"market_id": mid, "selection_id": list(range(1, len(ours) + 1)),
                                   "predicted_bfsp": ours}))
    data = ToyData(markets, script)
    clock = [START]
    s = Session(ToyExchange(data, bank=4000.0), pd.concat(preds, ignore_index=True), cfg, DAY,
                clock=lambda: clock[0], sleep=lambda _: None)
    s.load_markets()
    return s, data, clock


def _run(s, data, clock, steps):
    for i in range(steps):
        data.step = i
        s.step(clock[0])
        clock[0] += timedelta(minutes=1)
    return s


def _backs(s, sid=None):
    return [r for r in s.ledger if r["event"] == "back" and float(r.get("matched") or 0) > 0
            and (sid is None or r["selection_id"] == sid)]


OURS = [4.0, 2.6, 4.2, 8.0]
LAYS = [7.2, 2.4, 3.8, 6.4]


def _scenario(cfg):
    """Two races over six minutes. Race 1.7 (off in 4 h 30): the value horse 1 offers thin levels at the top, so the
    first back takes them and the next book shows our own take; at step 3 its lay moves (the market itself moved).
    Race 1.8 (off in 8 h): a horse whose book does not change but for our take. A day the default rule tops up."""
    off7, off8 = START + timedelta(hours=4, minutes=30), START + timedelta(hours=8)
    r7 = [_book("1.7", [[(7.0, 12.0), (6.8, 10.0), (6.6, 15.0), (6.4, 500.0)], 2.3, 3.6, 6.0], LAYS)] * 3 + \
         [_book("1.7", [[(7.0, 12.0), (6.8, 10.0), (6.6, 15.0), (6.4, 500.0)], 2.3, 3.6, 6.0],
                [7.0, 2.4, 3.8, 6.4])] * 3
    r8 = [_book("1.8", [[(9.0, 8.0), (8.8, 6.0), (8.6, 400.0)], 2.0, 3.2], [9.4, 2.06, 3.3])] * 6
    races = [("1.7", off7, OURS), ("1.8", off8, [5.0, 2.2, 3.5])]
    s, data, clock = _session(cfg, races, {"1.7": r7, "1.8": r8})
    return _run(s, data, clock, 6)


def _digest(s):
    keep = ("event", "market_id", "selection_id", "asked", "matched", "avg_price", "best_back", "target", "edge",
            "p_pool", "reason", "error", "hedge_liability")
    out = []
    for r in s.ledger:
        row = []
        for k in keep:
            v = r.get(k)
            row.append(round(float(v), 6) if isinstance(v, float) else v)
        out.append(tuple(row))
    return out


#: the scenario's ledger under trading/config_live.json, made with the trader as it stood before these flags
#: (commit 9129c407): the flags at their defaults must give it again, value for value
GOLDEN = [('back', '1.8', 1, 50.0, 50.0, 8.688, 9.0, 50.0, 0.245333, 0.13837, 'closing CLV, feed without volume, ladder to 8.6', '', None),
          ('trade_out', '1.8', 1, 384.4, 50.0, 8.688, None, None, None, None, None, '', 384.4),
          ('back', '1.7', 1, 66.66, 66.66, 6.613, 7.0, 66.666667, 0.152964, 0.164709, 'closing CLV, feed without volume, ladder to 6.4', '', None),
          ('trade_out', '1.7', 1, 374.16, 66.66, 6.613, None, None, None, None, None, '', 374.16),
          ('back', '1.8', 1, 2.63, 2.63, 8.6, 8.6, 52.631579, 0.207743, 0.140435, 'closing CLV, feed without volume', '', None),
          ('trade_out', '1.8', 1, 19.99, 52.63, 8.6836, None, None, None, None, None, '', 19.99),
          ('back', '1.7', 1, 7.41, 7.41, 6.4, 6.4, 74.074074, 0.084314, 0.169424, 'closing CLV, feed without volume', '', None),
          ('trade_out', '1.7', 1, 40.02, 74.07, 6.5917, None, None, None, None, None, '', 40.02)]


# ---------------------------------------------------------------- the defaults change nothing

def test_the_live_config_has_every_flag_off():
    assert LIVE.topup_pretake is False and LIVE.topup_clv_bar is None and LIVE.target_by_hours is None
    default = tc.TradingConfig()
    assert default.topup_pretake is False and default.topup_clv_bar is None and default.target_by_hours is None


def test_with_the_flags_at_their_defaults_the_decisions_are_those_from_before():
    s = _scenario(copy.deepcopy(LIVE))
    assert _digest(s) == GOLDEN
    assert len(_backs(s)) == 4                                     # two first backs and two top-ups: the flags bite


# ---------------------------------------------------------------- A: topup_pretake

THIN = [(7.0, 12.0), (6.8, 10.0), (6.6, 15.0), (6.2, 500.0)]      # 6.2 under the bar at the read before our take


def _thin(over=None, lays2=None, traded=(None, None)):
    cfg = copy.deepcopy(LIVE)
    for k, v in (over or {}).items():
        setattr(cfg, k, v)
    cfg.validate()
    b1 = _book("1.7", [THIN, 2.3, 3.6, 6.0], LAYS, traded=traded[0])
    b2 = _book("1.7", [THIN, 2.3, 3.6, 6.0], lays2 or LAYS, traded=traded[1])
    s, data, clock = _session(cfg, [("1.7", START + timedelta(hours=4), OURS)], {"1.7": [b1, b2, b2]})
    return _run(s, data, clock, 3)


def test_without_pretake_our_own_take_reads_as_the_market_shortening():
    """The audit's defect (MC-1 / EL-04 / DP4): the first back's ladder stops at 6.6 (6.2 under the bar); the next book
    differs only by our take, its best back now 6.2, and the closing model, reading the take as a shortening, puts
    6.2 over the bar and tops up there."""
    s = _thin()
    first, top = _backs(s)
    assert first["avg_price"] < 7.0 and first["matched"] == pytest.approx(37.0)
    assert top["best_back"] == 6.2 and top["edge"] >= LIVE.clv_bar
    assert 6.2 * first["p_pool"] - 1.0 < LIVE.clv_bar                    # under the bar at the read before the take
    assert top["p_pool"] > first["p_pool"]


def test_pretake_judges_the_top_up_on_the_read_before_our_take():
    s = _thin({"topup_pretake": True})
    assert len(_backs(s)) == 1
    pos = s.positions[("1.7", 1)]
    assert pos.pre_p_pool == pytest.approx(_backs(s)[0]["p_pool"]) and pos.pre_back == 7.0
    assert pos.pre_lay == LAYS[0] and pos.pre_own == pytest.approx(37.0)


def test_pretake_lets_go_once_the_lay_side_moves():
    s = _thin({"topup_pretake": True}, lays2=[7.0, 2.4, 3.8, 6.4])     # the market itself moved: its lay shortened
    first, top = _backs(s)
    assert top["best_back"] == 6.2 and top["edge"] >= LIVE.clv_bar
    assert s.positions[("1.7", 1)].pre_p_pool == pytest.approx(top["p_pool"])   # the new read is the one kept


@pytest.mark.parametrize("grown, topped_up", [(20.0, False), (37.0, False), (60.0, True)])
def test_pretake_lets_go_once_more_is_matched_than_our_own_take(grown, topped_up):
    before = [500.0, 900.0, 800.0, 300.0]
    after = [500.0 + grown, 900.0, 800.0, 300.0]
    s = _thin({"topup_pretake": True}, traded=(before, after))
    assert (len(_backs(s)) == 2) is topped_up


def test_pretake_lets_go_once_a_better_back_than_before_is_offered():
    pos = Position("1.7", 1, "h1", matched=37.0, cost=251.0, pre_p_pool=0.16, pre_back=7.0, pre_lay=7.2,
                   pre_own=37.0)
    assert Session._pretake(pos, Quote(1, back=[(6.2, 500.0)], lay=[(7.2, 500.0)])) == 0.16
    assert Session._pretake(pos, Quote(1, back=[(7.2, 5.0)], lay=[(7.2, 500.0)])) is None
    assert Session._pretake(pos, Quote(1, back=[(6.2, 500.0)], lay=[])) is None
    assert Session._pretake(Position("1.7", 1, "h1"), Quote(1, back=[(6.2, 5.0)], lay=[(7.2, 5.0)])) is None


# ---------------------------------------------------------------- B: topup_clv_bar

def test_a_top_up_bar_over_the_top_ups_expected_clv_stops_it():
    assert len(_backs(_thin({"topup_clv_bar": 0.05}))) == 2             # the top-up read at +6.1%: over 5%
    stopped = _backs(_thin({"topup_clv_bar": 0.07}))
    assert len(stopped) == 1                                            # under 7%
    assert stopped[0]["reason"].endswith("ladder to 6.6")               # the first back at the first-back bar


def test_the_top_up_bar_holds_on_the_ladder_levels_of_a_top_up_only():
    cfg = copy.deepcopy(LIVE)
    s, _, _ = _session(cfg, [("1.7", START + timedelta(hours=4), OURS)],
                       {"1.7": [_book("1.7", [7.0, 2.3, 3.6, 6.0], LAYS)]})
    book = _book("1.7", [[(6.6, 5.0), (6.3, 5.0), (6.1, 500.0)], 2.3, 3.6, 6.0], LAYS)
    d = Decision(selection_id=1, name="h1", target=60.0, price=6.6, back_size=5.0, p_model=0.25, p_market=0.15,
                 p_pool=0.17, edge=6.6 * 0.17 - 1.0, move=math.log(6.6 / 4.0), reason="")
    assert s._ladder(book, d) == (6.1, 510.0)                           # 6.1 x 0.17 = 1.037: over 3%
    cfg.topup_clv_bar = 0.05
    assert s._ladder(book, d) == (6.1, 510.0)                           # not held: the first back's bar
    s.positions[("1.7", 1)] = Position("1.7", 1, "h1", matched=20.0, cost=140.0)
    assert s._ladder(book, d) == (6.3, 10.0)                            # held: the top-up's 5% stops it at 6.3


def test_a_top_up_bar_under_the_first_back_bar_never_lowers_it():
    cfg = copy.deepcopy(LIVE)
    cfg.topup_clv_bar = 0.0
    assert _digest(_scenario(cfg)) == GOLDEN


# ---------------------------------------------------------------- C: target_by_hours

BY_HOURS = [[6, 800], [3, 400], [0, 200]]


@pytest.mark.parametrize("hours, price, stake", [
    (8.0, 9.0, 100.0),          # 6 h or more: 800 to win at 9.0
    (4.5, 9.0, 50.0),           # 3 h or more: 400
    (1.0, 9.0, 25.0),           # under 3 h: 200
    (8.0, 4.0, 200.0),          # 800 to win at 4.0 is GBP266.67: the cap, GBP200
    (1.0, 150.0, 15.0),         # 200 to win at 150 is GBP1.34: the floor, GBP15
])
def test_the_target_by_hours_to_the_off(hours, price, stake):
    cfg = copy.deepcopy(LIVE)
    cfg.target_by_hours = BY_HOURS
    cfg.ladder = False
    cfg.validate()
    ours = [price * 0.6, 2.2, 3.5]
    book = _book("1.9", [price, 2.0, 3.2], [round(price * 1.04, 2), 2.06, 3.3])
    s, data, clock = _session(cfg, [("1.9", START + timedelta(hours=hours), ours)], {"1.9": [book]})
    _run(s, data, clock, 1)
    got = _backs(s, 1)
    assert len(got) == 1 and got[0]["asked"] == pytest.approx(stake, abs=0.01)
    assert got[0]["target"] == pytest.approx(stake)


def test_without_the_target_by_hours_the_target_is_the_configs():
    cfg = copy.deepcopy(LIVE)
    cfg.ladder = False
    book = _book("1.9", [9.0, 2.0, 3.2], [9.36, 2.06, 3.3])
    s, data, clock = _session(cfg, [("1.9", START + timedelta(hours=8), [5.4, 2.2, 3.5])], {"1.9": [book]})
    _run(s, data, clock, 1)
    assert _backs(s, 1)[0]["asked"] == pytest.approx(LIVE.target / 8.0, abs=0.01)


def test_the_config_reads_and_checks_the_new_settings():
    env = {"TRADING_TOPUP_PRETAKE": "yes", "TRADING_TOPUP_CLV_BAR": "0.07",
           "TRADING_TARGET_BY_HOURS": "[[0, 200], [6, 800], [3, 400]]"}
    cfg = tc.load_config("trading/config_live.json", env=env)
    assert cfg.topup_pretake is True and cfg.topup_clv_bar == 0.07
    assert cfg.target_by_hours == [[6.0, 800.0], [3.0, 400.0], [0.0, 200.0]]       # read from the most hours down
    for bad in ([], [[-1, 200]], [[3, 0]], [[3]]):
        with pytest.raises(ValueError):
            tc.load_config("trading/config_live.json", env={}, overrides={"target_by_hours": bad})

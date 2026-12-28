"""research/horse_maker: the stream parser and the conservative resting-back fill, on toy frames (no real data)."""
import gzip
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from research.horse_maker import arms as ar
from research.horse_maker import fill as fl
from research.horse_maker import stream as st

T0 = datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc)
OFF = T0 + timedelta(hours=1)
MID = "1.234"


def line(t, mc, op="mcm", bare=False, m_as_obj=False):
    msg = {"op": op, "pt": int(t.timestamp() * 1000), "mc": mc}
    if bare:
        return json.dumps(msg)
    return json.dumps({"rt": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "m": msg if m_as_obj else json.dumps(msg)})


def defn(status="OPEN", inplay=False, runners=None):
    return {"status": status, "inPlay": inplay, "marketTime": OFF.isoformat().replace("+00:00", "Z"),
            "runners": runners or [{"id": 1, "status": "ACTIVE"}, {"id": 2, "status": "ACTIVE"}]}


def img(t, atb, atl, trd=()):
    return line(t, [{"id": MID, "img": True, "marketDefinition": defn(),
                     "rc": [{"id": 1, "atb": [list(x) for x in atb], "atl": [list(x) for x in atl],
                             "trd": [list(x) for x in trd]}]}])


def delta(t, **rc):
    return line(t, [{"id": MID, "rc": [{"id": 1, **{k: [list(x) for x in v] for k, v in rc.items()}}]}])


# ---------------------------------------------------------------------------------------------------------- parser

def test_parser_reads_wrapped_bare_and_object_messages_and_skips_junk():
    lines = [json.dumps({"rt": "2026-11-20T09:00:00.000000Z", "m": json.dumps({"op": "connection"})}),
             "not json",
             img(T0, [(4.0, 100)], [(4.2, 50)], [(4.0, 10)]),
             line(T0 + timedelta(seconds=1), [{"id": MID, "rc": [{"id": 1, "atb": [[4.1, 20]]}]}], bare=True),
             line(T0 + timedelta(seconds=2), [{"id": MID, "rc": [{"id": 1, "atl": [[4.2, 0]]}]}], m_as_obj=True),
             line(T0 + timedelta(seconds=3), [{"no": "id"}])]
    stats = st.ParseStats()
    s = st.runner_series(lines, stats=stats)
    assert stats.lines == 6 and stats.not_json == 1 and stats.not_mcm == 1 and stats.bad_changes == 1
    assert stats.changes == 3
    assert stats.first_keys == [["m", "rt"], ["op"]]
    assert list(s.t) == [T0, T0 + timedelta(seconds=1), T0 + timedelta(seconds=2)]
    last = s.iloc[-1]
    assert last.back1 == 4.1 and last.back1_size == 20 and last.back2 == 4.0
    assert last.lay1 is None or pd.isna(last.lay1)                  # the 4.2 offer was removed (size 0)
    assert last.trd == {4.0: 10.0} and last.traded == 10.0


def test_parser_falls_back_to_received_time_and_reads_removals():
    row = {"rt": "2026-11-20T09:00:05.000000Z", "m": json.dumps({"op": "mcm", "mc": [{"id": MID, "rc": [
        {"id": 1, "atb": [[3.0, 5]]}]}]})}
    s = st.runner_series([json.dumps(row)])
    assert s.t.iloc[0] == T0 + timedelta(seconds=5)
    d = defn(runners=[{"id": 1, "status": "ACTIVE"},
                      {"id": 2, "status": "REMOVED", "adjustmentFactor": 12.5, "removalDate": "2026-11-20T09:30:00Z"}])
    r = st.removals(d)
    assert list(r.selection_id) == [2] and r.af.iloc[0] == 12.5
    assert r.removed_at.iloc[0] == pd.Timestamp("2026-11-20T09:30:00Z")


def test_part_lines_reads_gzip_and_plain():
    body = "a\nb\n"
    assert st.part_lines(gzip.compress(body.encode())) == ["a", "b"]
    assert st.part_lines(body.encode()) == ["a", "b"]


# ---------------------------------------------------------------------------------------------------------- fill

def mk(price=4.2, size=100.0, stop=OFF - timedelta(minutes=15), **kw):
    kw.setdefault("queue_haircut", 0.0)
    kw.setdefault("vol_factor", 1.0)
    return fl.RestingBack(price=price, size=size, t=T0, stop=stop, **kw)


def test_queue_ahead_is_cleared_before_we_fill_and_partial_fills():
    o = mk()
    o.place(atb={4.0: 300}, atl={4.2: 50, 4.3: 80}, trd={4.2: 1000})
    assert o.queue_at_place == 50 and o.matched == 0
    o.update(atl={4.2: 50}, trd={4.2: 1030}, t=T0 + timedelta(seconds=10))       # 30 traded: all queue ahead
    assert o.matched == 0 and o.queue_ahead == pytest.approx(20)
    o.update(atl={4.2: 20}, trd={4.2: 1090}, t=T0 + timedelta(seconds=20))       # 60: 20 queue, 40 ours
    assert o.matched == pytest.approx(40) and not o.done                       # partial
    o.update(atl={}, trd={4.2: 1200}, t=T0 + timedelta(seconds=30))
    assert o.matched == pytest.approx(100) and o.done and o.avg == pytest.approx(4.2)


def test_haircut_and_half_volume_are_conservative():
    o = mk(queue_haircut=0.10, vol_factor=0.5)
    o.place(atb={4.0: 300}, atl={4.2: 50}, trd={})
    assert o.queue_ahead == pytest.approx(55)
    o.update(atl={4.2: 50}, trd={4.2: 120}, t=T0 + timedelta(seconds=5))        # 60 counted: 55 queue, 5 ours
    assert o.matched == pytest.approx(5)


def test_improving_price_is_first_in_queue_and_own_orders_count_ahead():
    o = mk(price=4.1)                                                          # inside the spread 4.0 / 4.2
    o.place(atb={4.0: 300}, atl={4.2: 50}, trd={})
    assert o.queue_ahead == 0
    p = mk(price=4.1)
    p.place(atb={4.0: 300}, atl={4.2: 50}, trd={}, own_ahead=100)
    assert p.queue_ahead == 100


def test_no_fill_before_placement():
    o = mk()
    o.place(atb={4.0: 300}, atl={4.2: 0}, trd={4.2: 500})                     # 500 traded before: not ours
    o.update(atl={}, trd={4.2: 700}, t=T0)                                     # stamped at placement: rebased
    assert o.matched == 0
    o.update(atl={}, trd={4.2: 730}, t=T0 + timedelta(seconds=1))
    assert o.matched == pytest.approx(30)


def test_trade_through_fills_only_up_to_the_money_beyond():
    o = mk()
    o.place(atb={4.0: 300}, atl={4.2: 500}, trd={4.3: 10})
    o.update(atl={4.2: 500}, trd={4.3: 40}, t=T0 + timedelta(seconds=5))        # 30 traded above our price
    assert o.matched == pytest.approx(30) and o.via_through == pytest.approx(30)


def test_cancelled_at_the_stop_and_when_not_open():
    o = mk()
    o.place(atb={4.0: 300}, atl={}, trd={})
    o.update(atl={}, trd={4.2: 50}, t=OFF - timedelta(minutes=15))              # at the stop: nothing fills
    assert o.matched == 0 and o.done
    q = mk()
    q.place(atb={4.0: 300}, atl={}, trd={})
    q.update(atl={}, trd={4.2: 50}, t=T0 + timedelta(seconds=5), open_=False)
    assert q.matched == 0 and q.done
    late = mk(stop=T0)                                                         # placed at the stop: lapses at once
    late.place(atb={4.0: 300}, atl={}, trd={})
    assert late.done


def test_taken_at_once_when_the_book_offers_the_price():
    o = mk(price=4.0)
    o.place(atb={4.0: 30, 3.9: 500}, atl={4.2: 10}, trd={})
    assert o.taken == pytest.approx(30) and o.matched == pytest.approx(30)


# ---------------------------------------------------------------------------------------------------------- arms

def test_ticks_and_resting_prices():
    assert ar.tick_up(1.99) == 2.0 and ar.tick_up(2.0) == 2.02 and ar.tick_up(3.95, 2) == 4.1
    assert ar.tick_up(9.8) == 10.0 and ar.tick_up(10.0, 3) == 11.5 and ar.tick_up(1000.0) == 1000.0
    assert ar.resting_price("k1", 4.0, 4.2) == 4.1 and ar.resting_price("lay1", 4.0, 4.2) == 4.2
    assert ar.resting_price("lay1", 4.0, None) is None


def test_replay_end_to_end_on_a_toy_stream():
    t_order = T0 + timedelta(minutes=5)
    lines = [img(T0, [(4.0, 300), (3.95, 200), (3.9, 100)], [(4.2, 50)], [(4.0, 1000)]),
             delta(t_order - timedelta(seconds=10), atl=[(4.1, 0)]),
             delta(t_order + timedelta(minutes=1), trd=[(4.1, 40), (4.2, 30)]),       # 4.1: k1 first in queue
             delta(t_order + timedelta(minutes=2), trd=[(4.2, 80)]),
             delta(OFF - timedelta(minutes=14), trd=[(4.2, 500)], atb=[(4.0, 0)]),     # after the stop
             line(OFF + timedelta(minutes=5), [{"id": MID, "marketDefinition": defn(status="CLOSED")}])]
    o = ar.RealBack(key="a", day="2026-11-20", market_id=MID, selection_id=1, t=t_order, stake=100.0, price=4.0)
    sims, defs = ar.replay(lines, [o], settings={"x": {"vol_factor": 1.0, "queue_haircut": 0.0, "mode": "strict"}})
    g = sims.set_index("rule")
    assert g.loc["k1", "price"] == 4.1 and g.loc["k1", "queue_at_place"] == 0       # inside the spread
    assert g.loc["k1", "matched"] == pytest.approx(100)                          # 40 at 4.1, then 30 + 30 beyond it
    assert g.loc["k1", "via_through"] == pytest.approx(60)
    assert g.loc["lay1", "queue_at_place"] == 50
    assert g.loc["lay1", "matched"] == pytest.approx(30)                        # (30 + 50 = 80 traded) - 50 queue
    assert g.loc["k1", "stop_back1"] == 4.0                                     # the book before the stop's change
    assert MID in defs
    # the take fallback: the rest from the best three backs at the stop
    assert ar.take_at_stop(70, g.loc["lay1", "stop_atb"]) == [(70.0, 4.0)]
    assert ar.take_at_stop(450, g.loc["lay1", "stop_atb"]) == [(300.0, 4.0), (150.0, 3.95)]


def test_closing_at_bsp_with_cuts_and_commission():
    real = pd.DataFrame([{"key": "a", "day": "d", "market_id": MID, "selection_id": 1,
                          "t": pd.Timestamp(T0), "stake": 100.0, "price": 4.0}])
    sims = pd.DataFrame([{"key": "a", "rule": "k1", "setting": "conservative", "placed": True, "price": 4.1,
                          "stake": 100.0, "matched": 40.0, "fills": [(pd.Timestamp(T0 + timedelta(minutes=1)), 40.0, 4.1)],
                          "stop": pd.Timestamp(OFF - timedelta(minutes=15)), "stop_atb": [(3.8, 1000.0)],
                          "back1_at_t": 4.0}])
    removed = {MID: pd.DataFrame([{"selection_id": 2, "af": 10.0,
                                   "removed_at": pd.Timestamp(T0 + timedelta(seconds=30))}])}
    pos = ar.positions(real, sims, removed)
    assert set(pos.arm) == {"real", "k1_none", "k1_take"}
    # the real back went in before the removal and is cut; the rested fill came after it and is not
    assert pos[pos.arm == "real"].factor.iloc[0] == pytest.approx(0.9)
    assert pos[(pos.arm == "k1_none")].factor.iloc[0] == pytest.approx(1.0)
    closed = ar.close_at_bsp(pos, pd.Series({"a": 3.0}))
    real_h = closed[closed.arm == "real"].hedge.sum()
    assert real_h == pytest.approx(100 * (3.6 / 3.0 - 1))
    d = ar.daily_net(closed).set_index("arm")
    assert d.loc["real", "net"] == pytest.approx(real_h * 0.98)
    take = closed[closed.arm == "k1_take"]
    assert take.stake.sum() == pytest.approx(100) and set(take.kind) == {"rest", "take"}
    lo, hi = ar.boot_ci([1.0, 2.0, 3.0, 4.0])
    assert lo < 2.5 < hi
    adv = ar.adverse(sims, pd.Series({"a": 3.0}))
    assert adv.loc[0, "filled_n"] == 1 and adv.loc[0, "filled_clv"] == pytest.approx(4.0 / 3.0 - 1, abs=1e-4)

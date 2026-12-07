"""us/settle.py: commission on a market's net winnings. Every bet below is a hand-built test fixture, not a bet
anyone placed and not market data; no figure from this file is used anywhere."""

import pandas as pd
import pytest

from us import config, settle


def _bet(market, price, won, side="back", stake=5.0, day="2026-01-01"):          # fixture
    return {"market_id": market, "side": side, "price": price, "stake": stake, "won": won, "day": day}


def test_two_backs_in_one_market_pay_commission_on_the_net_only():
    # fixture: a two-runner market, both backed for 5; the 5.0 shot wins (+20), the 3.0 shot loses (-5): net +15
    bets = [_bet("m1", 5.0, 1), _bet("m1", 3.0, 0)]
    m = settle.by_market(bets, 0.05).iloc[0]
    assert m["gross"] == pytest.approx(15.0)
    assert m["commission"] == pytest.approx(0.75)                 # 5% of 15, not 5% of the winner's 20
    assert m["net"] == pytest.approx(14.25)
    assert settle.per_bet_net(bets, 0.05) == pytest.approx(14.0)   # the old way: 20 x 0.95 - 5
    s = settle.summary(bets, 0.05)
    assert s["net"] == 14.25 and s["net_if_charged_per_bet"] == 14.0 and s["markets_with_two_or_more_bets"] == 1


def test_a_losing_market_pays_no_commission_and_does_not_offset_another():
    # fixture: m1 nets +15, m2 loses both backs (-10): commission is on m1 alone, never on the day's net
    bets = [_bet("m1", 5.0, 1), _bet("m1", 3.0, 0), _bet("m2", 4.0, 0), _bet("m2", 6.0, 0)]
    m = settle.by_market(bets, 0.05).set_index("market_id")
    assert m.loc["m2", "commission"] == 0 and m.loc["m2", "net"] == pytest.approx(-10.0)
    d = settle.by_day(bets, 0.05)
    assert len(d) == 1 and d.loc[0, "markets"] == 2 and d.loc[0, "bets"] == 4
    assert d.loc[0, "commission"] == pytest.approx(0.75) and d.loc[0, "net"] == pytest.approx(4.25)


def test_a_winner_that_does_not_cover_the_loser_pays_nothing():
    # fixture: the 1.5 shot wins (+2.5), the other back loses (-5): the market is down 2.5, so no commission
    m = settle.by_market([_bet("m1", 1.5, 1), _bet("m1", 9.0, 0)], 0.05).iloc[0]
    assert m["gross"] == pytest.approx(-2.5) and m["commission"] == 0 and m["net"] == pytest.approx(-2.5)


def test_a_back_and_a_lay_net_off_inside_the_market():
    # fixture: back the 4.0 winner for 5 (+15), lay the same runner at 3.0 for 5 (-10): net +5, commission 0.25
    m = settle.by_market([_bet("m1", 4.0, 1), _bet("m1", 3.0, 1, side="lay")], 0.05).iloc[0]
    assert m["gross"] == pytest.approx(5.0) and m["net"] == pytest.approx(4.75)
    # a lay on a loser wins the backer's stake
    assert settle.by_market([_bet("m2", 3.0, 0, side="lay", stake=2.0)], 0.05).iloc[0]["gross"] == pytest.approx(2.0)


def test_by_day_is_one_row_a_day_in_order_and_the_default_rate_is_the_config_one():
    bets = [_bet("m2", 3.0, 1, day="2026-01-02"), _bet("m1", 2.0, 1, day="2026-01-01"), _bet("m3", 5.0, 0, day="2026-01-02")]
    d = settle.by_day(bets)
    assert list(d["day"]) == ["2026-01-01", "2026-01-02"]
    assert d.loc[0, "net"] == pytest.approx(5.0 * (1 - config.COMMISSION_US))
    assert d.loc[1, "net"] == pytest.approx(10.0 * (1 - config.COMMISSION_US) - 5.0)
    assert settle.summary(bets)["commission_rate"] == config.COMMISSION_US


def test_a_bet_that_cannot_be_settled_is_an_error_not_a_zero():
    for bad in (_bet("m1", 3.0, None), _bet("m1", 1.0, 1), _bet("m1", 3.0, 1, side="win"), _bet(None, 3.0, 1),
                _bet("m1", 3.0, 1, stake=0)):
        with pytest.raises(ValueError):
            settle.by_market([bad])
    with pytest.raises(ValueError):
        settle.by_day([{k: v for k, v in _bet("m1", 3.0, 1).items() if k != "day"}])
    with pytest.raises(ValueError):                                 # one market cannot sit on two days
        settle.by_day([_bet("m1", 3.0, 1), _bet("m1", 4.0, 0, day="2026-01-02")])
    with pytest.raises(ValueError):
        settle.by_market([_bet("m1", 3.0, 1)], rate=5)              # 5 is not a share
    assert settle.by_market([]).empty and settle.by_day([]).empty and settle.summary([])["net"] == 0.0


def test_backs_builds_the_bets_of_a_runner_table():
    t = pd.DataFrame({"market_id": ["m1", "m1"], "bsp": [5.0, 3.0], "won": [1, 0], "date": ["2026-01-01"] * 2})  # fixture
    b = settle.backs(t, "bsp", 5.0, day_col="date")
    assert list(b["side"]) == ["back", "back"] and settle.by_day(b, 0.05).loc[0, "net"] == pytest.approx(14.25)


def test_the_review_and_the_backtest_settle_our_bets_on_the_market_net():
    from us.backtest_picks import our_lines_market_net
    from us.review_day import our_pl
    res = pd.DataFrame({"market_id": ["m1", "m1", "m2"], "taken": [5.0, 3.0, 4.0], "won": [1.0, 0.0, None]})  # fixture
    r = our_pl(res, "taken", stake=5.0, rate=0.05)                 # GBP5 a bet: the stake of 3-4 Dec, named here
    assert r["n"] == 2 and r["pl"] == 14.25 and r["net_if_charged_per_bet"] == 14.0 and r["charged_on"] == "market net"
    assert our_pl(res, "taken")["commission_rate"] == config.COMMISSION_US
    # the default stake is the bettor's (US review, 7 Dec 2026: OUR_STAKE was a literal 5.0 while STAKE was 2.0)
    from us import bettor, review_day
    assert review_day.OUR_STAKE == bettor.STAKE and our_pl(res, "taken", rate=0.05)["gross"] == round(2 * (4.0 - 1.0), 2)
    # fixture: entry1 and entry2 in one race; the model line's pick and a doubled horse are not extra bets
    picks = pd.DataFrame({"line": ["entry1", "entry2", "model", "entry2"], "market_id": ["m1", "m1", "m1", "m1"],
                          "horse_norm": ["a", "b", "c", "a"], "bsp": [5.0, 3.0, 2.0, 5.0], "won": [1, 0, 0, 1],
                          "date": ["2026-01-01"] * 4})
    o = our_lines_market_net(picks, 0.05)
    assert o["bets"] == 2 and o["net"] == pytest.approx(4.0 - 1.0 - 0.05 * 3.0) and o["by_day"][0]["net"] == 2.85

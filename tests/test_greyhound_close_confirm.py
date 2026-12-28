"""research/greyhound/close_confirm.py: the close lab's lays read on the live-key polls. Toy books only: the
checkpoint's poll, the GBP2 rule, the latency arm at the next poll, the settlement at the BSP with commission on a
market's net, the day bootstrap's point and replicates from one estimator, and the reading given once."""
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from research.greyhound import close_confirm as cc
from research.greyhound import close_lab as cl
from sources.common import Store

DAY = date(2026, 12, 19)
OFF = datetime(2026, 12, 19, 14, 0, tzinfo=timezone.utc)
ISO = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")


def markets():
    rows = []
    for mid, mtype in (("1.1", "WIN"), ("1.2", "PLACE")):
        for sid, trap in ((11, 1), (22, 2)):
            rows.append({"market_id": mid, "market_type": mtype, "market_start_utc": ISO(OFF), "venue": "Romford",
                         "event_id": 777, "selection_id": sid, "sort_priority": trap})
    return pd.DataFrame(rows)


def row(t, mid, sid, back, lay, lay_size=10.0, status="OPEN", tv=100.0, source="live", sp=None, rs="ACTIVE",
        lays=None):
    from betfair_recorder import BOOK_FIELDS
    r = dict.fromkeys(BOOK_FIELDS)
    r |= {"polled_utc": ISO(t), "source": source, "market_id": mid, "status": status, "inplay": 0,
         "selection_id": sid, "runner_status": rs, "last_traded": back, "runner_total_matched": tv,
         "back1": back, "back1_size": 10.0, "back2": None, "back2_size": None, "back3": None, "back3_size": None,
         "lay1": lay, "lay1_size": lay_size, "lay2": None, "lay2_size": None, "lay3": None, "lay3_size": None,
         "sp_near": back, "sp_far": None, "sp_actual": sp}
    for i, (p, s) in enumerate(lays or [], start=1):
        r[f"lay{i}"], r[f"lay{i}_size"] = p, s
    return r


def books(lay_at=None, after=None):
    """Polls every 5 s from 300 s before the off to 5 s before it; the WIN market's runner 11 at back 3.9 / lay 4.0,
    runner 22 at 1.5 / 1.52; the PLACE market beside it; each market settled after the off (BSP 5.0 and 1.4).
    ``lay_at``: {seconds before the off: (lay price, size)} for runner 11; ``after``: extra rows."""
    rows = []
    for s in range(300, 0, -5):
        t = OFF - timedelta(seconds=s)
        lp, ls = (lay_at or {}).get(s, (4.0, 10.0))
        rows.append(row(t, "1.1", 11, 3.9, lp, ls, tv=100.0 + (300 - s)))
        rows.append(row(t, "1.1", 22, 1.5, 1.52))
        rows.append(row(t, "1.2", 11, 1.8, 1.85))
        rows.append(row(t, "1.2", 22, 1.1, 1.12))
    fin = OFF + timedelta(minutes=2)
    rows.append(row(fin, "1.1", 11, None, None, status="CLOSED", source="final", sp=5.0, rs="LOSER"))
    rows.append(row(fin, "1.1", 22, None, None, status="CLOSED", source="final", sp=1.4, rs="WINNER"))
    return pd.DataFrame(rows + (after or []))


def test_the_checkpoint_reads_the_last_open_poll_at_or_before_it():
    b = books()
    b = b[~((b.market_id == "1.1") & (b.polled_utc == ISO(OFF - timedelta(seconds=60))))]   # the T-60 poll lost
    p = cc.polls(b, markets())
    assert set(p.mtype) == {"WIN", "PLACE"} and p.trap.notna().all() and (p.source == "live").all()
    s = cc.snapshots(p, cc.settlement(b, markets(), None, None, DAY))
    one = s[(s.market == "1.1") & (s.sid == 11) & (s.check == 60)].iloc[0]
    assert one.polled == pd.Timestamp(OFF - timedelta(seconds=65)) and one.age == 5.0       # the poll before it
    assert one.bsp == 5.0 and one.status == "LOSER"
    assert s[(s.market == "1.1") & (s.check == 30)].age.eq(0).all()
    # a market suspended at its last poll is not read at that checkpoint (the stream's snapshot skips it too)
    sus = books(after=[row(OFF - timedelta(seconds=7), "1.1", 11, 3.9, 4.0, status="SUSPENDED")])
    s2 = cc.snapshots(cc.polls(sus, markets()))
    assert s2[(s2.market == "1.1") & (s2.sid == 11) & (s2.check == 10) & (s2.polled == pd.Timestamp(OFF - timedelta(
        seconds=10)))].shape[0] == 1
    # a poll is carried at most CARRY seconds
    far = books()
    far = far[~far.polled_utc.isin([ISO(OFF - timedelta(seconds=x)) for x in range(5, 105, 5)])]
    s3 = cc.snapshots(cc.polls(far, markets()))
    assert set(s3[s3.market == "1.1"].check) == set(c for c in cl.CHECKS if c >= 50)


def test_the_live_polls_build_the_close_labs_frame():
    b = books()
    st = cc.settlement(b, markets(), None, None, DAY)
    f = cl.frame(cc.snapshots(cc.polls(b, markets()), st))
    r = f[(f.sid == 11) & (f.check == 60)].iloc[0]
    assert r.tv_d60 == 60.0 and r.p_mid > 1 and np.isclose(r.l_mid, np.log(r["mid"]))       # the poll 60 s before
    assert np.isclose(r.depth_imb, np.log1p(10.0) - np.log1p(10.0)) and np.isclose(r.y, np.log(5.0))
    feats = [c for fam in cc.spec()["features"] for c in cl.FEATURES[fam]]
    assert set(feats) <= set(f.columns)
    # depth3 on a stream frame: the whole ladder's money replaced by three levels a side
    t = pd.DataFrame({"bs1": [5.0], "bs2": [1.0], "bs3": [np.nan], "ls1": [2.0], "ls2": [0.0], "ls3": [0.0],
                      "atb_total": [500.0], "atl_total": [3.0], "depth_imb": [9.0]})
    d = cc.depth3(t).iloc[0]
    assert d.atb_total == 6.0 and np.isclose(d.depth_imb, np.log1p(6.0) - np.log1p(2.0))


def _test(fc11=5.0, lay_at=None, after=None):
    b = books(lay_at, after)
    p = cc.polls(b, markets())
    f = cl.frame(cc.snapshots(p, cc.settlement(b, markets(), None, None, DAY)))
    test = f[f.secs.isin([60, 30, 10])].reset_index(drop=True)
    fc = np.where(test.sid == 11, fc11, 1.5)
    return test, fc, p


def test_a_lay_trades_only_beyond_the_margin_with_two_pounds_at_the_price():
    test, fc, p = _test(fc11=5.0, lay_at={60: (4.0, 1.99), 30: (4.0, 2.0)})
    sig = cc.decide(test, fc)
    # runner 11: 1 - 4.0 / 5.0 = 0.2 > 0.1 at every checkpoint; runner 22: 1 - 1.52 / 1.5 < 0
    assert set(sig.sid) == {11} and set(sig.rule) == set(cc.RULES)
    by = sig.set_index("rule")
    assert not by.loc["lay_60_0.1", "traded"] and by.loc["lay_30_0.1", "traded"] and by.loc["lay_10_0.1", "traded"]
    # not beyond the margin: the forecast 4.4 is 9.1% above 4.0
    test, fc, _ = _test(fc11=4.4)
    assert cc.decide(test, fc).empty
    # money at a better lay price counts toward the GBP2; money at a worse price does not
    assert cc.available(np.array([[3.9, 4.0, 4.1]]), np.array([[1.0, 1.0, 50.0]]), np.array([4.0]))[0] == 2.0
    # a stale checkpoint book (older than MAX_AGE) is a signal, never a trade
    stale = test.assign(age=np.where(test.secs == 30, cc.MAX_AGE + 1, test.age))
    s2 = cc.decide(stale, np.where(stale.sid == 11, 5.0, 1.5)).set_index("rule")
    assert not s2.loc["lay_30_0.1", "traded"] and s2.loc["lay_60_0.1", "traded"]


def test_the_latency_arm_reads_the_next_poll():
    # runner 11's next poll after 60 s out (55 s out): the lay gone to 4.2 (worse than the order at 4.0)
    # after 30 s out (25 s): 3.95 shown (better), GBP5; after 10 s out (5 s): GBP1 only at 4.0
    test, fc, p = _test(lay_at={55: (4.2, 50.0), 25: (3.95, 5.0), 5: (4.0, 1.0)})
    sig = cc.next_poll(cc.decide(test, fc), p).set_index("rule")
    assert (sig.next_lag == 5.0).all()
    assert not sig.loc["lay_60_0.1", "next_traded"] and sig.loc["lay_30_0.1", "next_traded"]
    assert not sig.loc["lay_10_0.1", "next_traded"] and sig.traded.all()
    # the next poll shows the market suspended, or comes too late: not filled
    sus = [row(OFF - timedelta(seconds=58), "1.1", 11, 3.9, 4.0, status="SUSPENDED")]
    test, fc, p = _test(after=sus)
    s2 = cc.next_poll(cc.decide(test, fc), p).set_index("rule")
    assert not s2.loc["lay_60_0.1", "next_traded"] and s2.loc["lay_60_0.1", "next_lag"] == 2.0
    late = p[~((p.market == "1.1") & (p.sid == 11) & (p.polled > pd.Timestamp(OFF - timedelta(seconds=60)))
               & (p.polled <= pd.Timestamp(OFF - timedelta(seconds=45))))]
    s3 = cc.next_poll(cc.decide(test, fc), late).set_index("rule")
    assert not s3.loc["lay_60_0.1", "next_traded"] and np.isnan(s3.loc["lay_60_0.1", "next_lag"])


def test_settlement_closes_at_the_bsp_with_commission_on_the_markets_net():
    sig = pd.DataFrame({"market": ["1.1", "1.1", "1.3"], "sid": [1, 2, 1], "rule": "lay_60_0.1",
                        "price": [3.0, 2.0, 5.0], "bsp": [4.0, 1.6, 4.0],
                        "traded": [True, True, True], "next_traded": [True, False, False]})
    m = cc.settle_trades(sig, "2026-12-19", comm=0.02).set_index(["arm", "market"])
    # market 1.1, checkpoint: +2 x (1 - 3/4) = 0.5 and 2 x (1 - 2/1.6) = -0.5: net 0, no commission
    a = m.loc[("checkpoint", "1.1")]
    assert a.trades == 2 and np.isclose(a.gross, 0.0) and np.isclose(a.net, 0.0)
    assert np.isclose(a.matched, 2 * (1 + 0.75) + 2 * (1 + 1.25)) and a.stake == 4.0
    # market 1.3: 2 x (1 - 5/4) = -0.5, a loss pays nothing
    assert np.isclose(m.loc[("checkpoint", "1.3")].net, -0.5)
    # the latency arm, market 1.1: runner 1 alone, +0.5 less 2%
    assert np.isclose(m.loc[("next_poll", "1.1")].net, 0.49)
    rows = cc.day_rows(m.reset_index(), sig, "2026-12-19").set_index(["rule", "arm"])
    assert len(rows) == len(cc.RULES) * len(cc.ARMS)
    assert rows.loc[("lay_30_0.1", "checkpoint")].trades == 0                       # a held day with no trade
    assert np.isclose(rows.loc[("lay_60_0.1", "checkpoint")].net, -0.5)


def test_the_day_bootstrap_reads_the_same_estimator_as_its_point():
    rng = np.random.default_rng(3)
    days = np.repeat([f"d{i:02d}" for i in range(20)], 5)
    num, den = rng.normal(0.1, 1, 100), rng.uniform(1, 3, 100)
    r = cc.day_boot(days, num, den, n=2000, seed=0)
    assert np.isclose(r["point"], num.sum() / den.sum()) and r["lo"] < r["point"] < r["hi"]
    assert r == cc.day_boot(days, num, den, n=2000, seed=0)                         # seeded
    # the point is the estimator on the sample: every day with the same ratio leaves no spread
    same = cc.day_boot(["a", "b", "c"], [1.0, 2.0, 3.0], [10.0, 20.0, 30.0], n=500)
    assert np.isclose(same["point"], 0.1) and np.isclose(same["lo"], 0.1) and np.isclose(same["hi"], 0.1)
    # the day is the unit: splitting a day's rows does not change the point or the replicates
    split = cc.day_boot(["a", "a", "b", "c"], [0.5, 0.5, 2.0, 3.0], [5.0, 5.0, 20.0, 31.0], n=500)
    whole = cc.day_boot(["a", "b", "c"], [1.0, 2.0, 3.0], [10.0, 20.0, 31.0], n=500)
    assert split == whole


def test_a_day_runs_end_to_end_with_its_forecast():
    b = books(lay_at={25: (3.95, 5.0)})
    res = cc.run_day(DAY, b, markets(), None, None, None, {"2026-12-18": pd.DataFrame()}, 0.02,
                     forecaster=lambda tr, t: np.where(t.sid == 11, 5.0, 1.5))
    assert res["status"] == "done" and res["meta"]["bsp_source"] == {"live": 2}
    rows = res["rows"].set_index(["rule", "arm"])
    # three checkpoint trades at 4.0 against a BSP of 5.0: 2 x 0.2 = 0.4 each, less 2%
    assert rows.xs("checkpoint", level="arm").trades.eq(1).all()
    assert np.isclose(rows.loc[("lay_60_0.1", "checkpoint")].net, 0.4 * 0.98)
    assert rows.loc[("lay_30_0.1", "next_poll")].trades == 1
    assert cc.run_day(DAY, None, markets(), None, None, None, {}, 0.02)["status"] == "no_books"


def test_the_reading_is_running_until_sixty_days_then_given_once(tmp_path):
    store = Store(root=tmp_path)
    rng = np.random.default_rng(0)
    days = [f"{date(2026, 12, 19) + timedelta(days=i):%Y-%m-%d}" for i in range(61)]
    for i, d in enumerate(days):
        rows = []
        for rule in cc.RULES:
            for arm in cc.ARMS:
                n = int(rng.integers(0, 6))
                net = float(rng.normal(0.1, 0.3) * n)
                rows.append({"day": d, "rule": rule, "arm": arm, "signals": n, "trades": n, "markets": n,
                             "stake": 2.0 * n, "matched": 4.0 * n, "gross": net, "net": net})
        res = {"status": "done", "rows": pd.DataFrame(rows), "trades": pd.DataFrame(), "meta": {"day": d}}
        cc.write_day(store, res)
        if i == 30:
            cc.rebuild_ledger(store)
            r = cc.read(store, n_trials=500)
            assert r["status"] == "running" and r["days_held"] == 31 and "per_stake_%" not in str(r)
    cc.write_day(store, {"status": "no_books", "rows": pd.DataFrame(), "trades": pd.DataFrame(),
                         "meta": {"day": "2027-03-01"}})
    led = cc.rebuild_ledger(store)
    assert set(led.day) == set(days) and "cum_per_stake" in led
    v = cc.read(store, n_trials=500)
    assert v["status"] == "read" and len(v["days"]) == 60 and v["last_day"] == days[59]
    for rule in cc.RULES:
        a = v["rules"][rule]["checkpoint"]
        assert a["n_trials"] == 500 and a["per_stake_90%"][0] <= a["per_stake_%"] <= a["per_stake_90%"][1]
        assert v["rules"][rule]["verdict"] in ("confirmed", "not_confirmed", "refuted")
    # given once: a later ledger does not change it
    store.put(f"{cc.PREFIX}/ledger.csv", b"day,rule,arm\n")
    assert cc.read(store, n_trials=1) == v
    assert "Read once over 60 days" in cc.markdown(v)


def test_days_are_due_once_the_close_lab_has_framed_the_day_before():
    frames = ["2026-12-17", "2026-12-18", "2026-12-19"]
    assert cc.due_days("2026-12-19", date(2026, 12, 22), set(), 0, frames) == ["2026-12-19", "2026-12-20"]
    assert cc.due_days("2026-12-19", date(2026, 12, 22), {"2026-12-19"}, 1, frames) == ["2026-12-20"]
    assert cc.due_days("2026-12-19", date(2026, 12, 22), set(), 60, frames) == []          # read: no more days
    assert cc.due_days("2026-12-19", date(2026, 12, 22), set(), 0, []) == []


def test_nothing_here_can_place_an_order():
    src = (cc.__file__ and open(cc.__file__).read())
    for banned in ("placeOrders", "place_order", "BetfairData", "cancelOrders", "replaceOrders", "trading.exchange"):
        assert banned not in src


def _stream_day(seed, n=1200):
    """A stream frame's columns for the spec's features, log(SP) = log(mid) + 0.5 x spn_vs_mid + noise."""
    rng = np.random.default_rng(seed)
    feats = [c for fam in cc.spec()["features"] for c in cl.FEATURES[fam]]
    f = pd.DataFrame(rng.normal(0, 0.1, (n, len(feats))), columns=feats)
    f["secs"] = f["check"] = rng.choice([10, 30, 60, 120], n).astype(float)
    f["market"], f["sid"] = [f"1.{i // 6}" for i in range(n)], np.arange(n) % 6
    f["l_mid"] = rng.uniform(0.3, 2.5, n)
    f["l1"] = np.exp(f.l_mid) * 1.02
    for c in ("bs1", "bs2", "bs3", "ls1", "ls2", "ls3"):
        f[c] = rng.uniform(0, 50, n)
    f["y"] = f.l_mid + 0.5 * f.spn_vs_mid + rng.normal(0, 0.02, n)
    return f


def test_the_forecast_is_the_close_labs_spec_fitted_on_earlier_days():
    days = {f"2026-12-1{i}": _stream_day(i) for i in range(4)}
    test = _stream_day(9, 300)
    fc = cc.forecast({d: days[d] for d in sorted(days)[:3]}, test)
    assert fc.shape == (300,) and np.isfinite(fc).all() and (fc > 1).all()
    err = lambda f: np.sqrt(np.mean((test.y - np.log(f)) ** 2))
    assert err(fc) < err(np.exp(test.l_mid))                                    # it learns the spn signal
    chk = cc.depth_check(days)
    assert chk["day"] == "2026-12-13" and set(chk["signals"]) == set(cc.RULES) and chk["rmse_depth3"] > 0
    with pytest.raises(ValueError):
        cc.forecast({"2026-12-10": _stream_day(0, 50)}, test)

"""The SP lay's price impact study and its unsettled-market check: the pure parts, on small constructed frames."""

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from research.greyhound import sp_lay_impact as im
from research.greyhound import sp_lay_unsettled as un

T0 = datetime(2026, 11, 22, 14, 0, tzinfo=timezone.utc)


def _cat():
    rows = []
    for mid, mtype, ev in (("1.1", "WIN", "e1"), ("1.2", "PLACE", "e1"), ("1.3", "WIN", "e2")):
        start = "2026-11-22T14:10:00.000Z" if ev == "e1" else "2026-11-22T14:30:00.000Z"
        for sid, name in ((11, "1. Alpha"), (12, "2. Beta")):
            rows.append({"market_id": mid, "selection_id": sid, "market_type": mtype, "event_id": ev,
                         "market_start_utc": start, "country": "GB", "runner_name": name})
    rows.append({"market_id": "1.9", "selection_id": 99, "market_type": "WIN", "event_id": "e9",
                 "market_start_utc": "2026-11-22T15:00:00.000Z", "country": "IE", "runner_name": "1. Irish"})
    return pd.DataFrame(rows)


def _ledger():
    return pd.DataFrame([
        {"time_utc": "2026-11-22T14:00:10Z", "kind": "win", "action": "lay", "market_id": "1.1", "selection_id": 11,
         "liability": 50.0, "status": "PENDING"},
        {"time_utc": "2026-11-22T14:00:12Z", "kind": "place", "action": "lay", "market_id": "1.2", "selection_id": 11,
         "liability": 50.0, "status": "PENDING"},
        {"time_utc": "2026-11-22T14:00:12Z", "kind": "win", "action": "skip", "market_id": "1.3", "selection_id": 11,
         "liability": 50.0, "status": ""},
        {"time_utc": "2026-11-22T14:00:15Z", "kind": "", "action": "lay", "market_id": "1.3", "selection_id": 12,
         "liability": 50.0, "status": "FAILURE"},
    ])


def test_lays_frame_keeps_the_lays_sent_and_fills_the_kind():
    led = _ledger()
    led.loc[0, "kind"] = np.nan
    x = im.lays_frame(led)
    assert list(zip(x.market_id, x.selection_id, x.kind)) == [("1.1", 11, "win"), ("1.2", 11, "place")]
    assert str(x.t_lay.iloc[0]) == "2026-11-22 14:00:10+00:00"
    assert len(im.lays_frame(None)) == 0


def test_catalogue_keeps_gb_win_and_place_with_a_race_key():
    c = im.catalogue(_cat())
    assert set(c.market_id) == {"1.1", "1.2", "1.3"}
    assert set(c[c.market_id == "1.2"].kind) == {"place"}
    assert c[c.market_id == "1.1"].race.iloc[0] == c[c.market_id == "1.2"].race.iloc[0]


def test_mid_price_needs_both_sides_and_a_narrow_spread():
    m = im.mid_price([2.0, 2.0, np.nan, 2.0, 3.0], [2.2, 3.0, 2.2, 1.9, 3.9], max_spread=1.3)
    assert m[0] == pytest.approx(2.1)
    assert np.isnan(m[1]) and np.isnan(m[2]) and np.isnan(m[3])     # too wide; one side; crossed
    assert m[4] == pytest.approx(3.45)                                # 3.9 / 3.0 = 1.3: at the limit


def test_ref_times_use_our_first_lay_else_the_lead():
    c = im.catalogue(_cat())
    r = im.ref_times(c, im.lays_frame(_ledger()), lead_s=600).set_index("race")
    e1 = c[c.market_id == "1.1"].race.iloc[0]
    e2 = c[c.market_id == "1.3"].race.iloc[0]
    assert r.loc[e1, "race_laid"] and r.loc[e1, "t_ref"] == pd.Timestamp("2026-11-22T14:00:10Z")
    assert not r.loc[e2, "race_laid"] and r.loc[e2, "t_ref"] == pd.Timestamp("2026-11-22T14:20:00Z")


def _books():
    rows = []

    def add(t, mid, sid, b, l, source="recorder", status="OPEN", inplay=0, sp=np.nan, rs="ACTIVE"):
        rows.append({"polled_utc": t, "source": source, "market_id": mid, "selection_id": sid, "status": status,
                     "inplay": inplay, "back1": b, "lay1": l, "sp_actual": sp, "runner_status": rs,
                     "sp_back_taken": np.nan, "sp_lay_taken": 0.0})
    for sid, (b, l) in ((11, (3.0, 3.1)), (12, (2.0, 2.04))):
        add("2026-11-22T13:59:30Z", "1.1", sid, b, l)            # 40 s before the lay: the price at the lay
        add("2026-11-22T14:00:30Z", "1.1", sid, b + 1, l + 1)    # after the lay: not read as the price at the lay
        add("2026-11-22T14:09:00Z", "1.1", sid, b * 1.1, l * 1.1)  # the last pre-off poll
        add("2026-11-22T14:10:30Z", "1.1", sid, np.nan, np.nan, status="SUSPENDED")
    add("2026-11-22T14:11:00Z", "1.1", 11, np.nan, np.nan, source="bsp", status="SUSPENDED", sp=3.6)
    add("2026-11-22T14:11:00Z", "1.1", 12, np.nan, np.nan, source="bsp", status="SUSPENDED", sp=1.9)
    for sid, (b, l) in ((11, (1.5, 1.6)), (12, (1.2, 1.22))):
        add("2026-11-22T14:00:00Z", "1.2", sid, b, l)
        add("2026-11-22T14:11:00Z", "1.2", sid, np.nan, np.nan, source="final", status="CLOSED",
            sp=1.7 if sid == 11 else 1.2, rs="WINNER" if sid == 11 else "LOSER")
    for sid, (b, l) in ((11, (4.0, 4.2)), (12, (5.0, 5.2))):
        add("2026-11-22T14:19:00Z", "1.3", sid, b, l)           # 60 s before the reference (off less 600 s)
        add("2026-11-22T14:31:00Z", "1.3", sid, np.nan, np.nan, source="final", status="CLOSED",
            sp=4.1 if sid == 11 else 6.0)
    return pd.DataFrame(rows)


def test_runner_table_groups_prices_and_drift():
    cat = im.catalogue(_cat())
    books = _books()
    r = im.runner_table("2026-11-22", cat, im.pre_off(books, cat), im.bsp_table(books), im.lays_frame(_ledger()),
                        picks={("1.1", 11), ("1.3", 11)}, served_markets={"1.1", "1.3"}, lead_s=600)
    g = r.set_index(["market_id", "selection_id"])
    assert g.loc[("1.1", 11), "group"] == "laid" and g.loc[("1.1", 12), "group"] == "same_race"
    assert g.loc[("1.2", 11), "group"] == "laid" and g.loc[("1.2", 12), "group"] == "same_race"
    assert g.loc[("1.3", 11), "group"] == "other_race" and g.loc[("1.3", 11), "pick"]
    # the price at our lay is the poll before it, never the one after
    assert g.loc[("1.1", 11), "mid_ref"] == pytest.approx(3.05)
    assert g.loc[("1.1", 11), "mid_last"] == pytest.approx(3.05 * 1.1)
    assert g.loc[("1.1", 11), "bsp"] == pytest.approx(3.6)
    assert g.loc[("1.1", 11), "drift"] == pytest.approx(math.log(3.6 / 3.05))
    assert g.loc[("1.1", 11), "late"] == pytest.approx(math.log(3.6 / (3.05 * 1.1)))
    assert g.loc[("1.1", 11), "pre_move"] == pytest.approx(math.log(1.1))
    assert g.loc[("1.3", 12), "drift"] == pytest.approx(math.log(6.0 / 5.1))
    assert g.loc[("1.1", 11), "lead_s"] == pytest.approx(590.0)
    # a poll older than the limit at the reference time is no price
    r2 = im.runner_table("2026-11-22", cat, im.pre_off(books, cat), im.bsp_table(books), im.lays_frame(_ledger()),
                         set(), set(), lead_s=600, max_age=30)
    assert r2.set_index(["market_id", "selection_id"]).loc[("1.3", 11), "mid_ref"] != r2.set_index(
        ["market_id", "selection_id"]).loc[("1.3", 11), "mid_ref"]


def test_band_index():
    assert list(im.band([1.5, 2.0, 2.5, np.nan, 2000], (1.0, 2.0, 3.0, 1000.0))) == [0, 0, 1, -1, -1]


def _frame(rows):
    return pd.DataFrame(rows, columns=["day", "band_ref", "drift"])


def test_standardised_weights_the_controls_to_the_treated_bands():
    # treated: band 0 mean 0.10 (2 runners), band 1 mean 0.30 (1 runner); controls: band 0 mean 0.0, band 1 mean 0.2,
    # band 2 (no treated) 5.0: weighted control mean = (2 x 0.0 + 1 x 0.2) / 3
    t = _frame([("d1", 0, 0.1), ("d1", 0, 0.1), ("d2", 1, 0.3)])
    c = _frame([("d1", 0, 0.0), ("d2", 0, 0.0), ("d1", 1, 0.2), ("d2", 1, 0.2), ("d1", 2, 5.0)])
    r = im.standardised(t, c, n_boot=200)
    assert r["mean_treated"] == pytest.approx((0.1 + 0.1 + 0.3) / 3)
    assert r["mean_control_weighted"] == pytest.approx(0.2 / 3)
    assert r["diff"] == pytest.approx((0.5 - 0.2) / 3)
    assert r["joint_days"] and len(r["ci90"]) == 2 and r["ci90"][0] <= r["ci90"][1]
    assert r["mean_control_raw"] == pytest.approx(5.4 / 5)


def test_standardised_drops_treated_bands_without_controls():
    t = _frame([("d1", 0, 0.1), ("d1", 3, 9.0)])
    c = _frame([("d1", 0, 0.0)])
    r = im.standardised(t, c, n_boot=0)
    assert r["diff"] == pytest.approx(0.1) and r["treated_in_bands_used"] == 1
    assert "ci90" not in r


def test_bootstrap_by_day_constant_difference_has_a_point_interval():
    rng = np.random.default_rng(0)
    rows_t, rows_c = [], []
    for d in range(6):
        base = rng.normal()
        rows_t += [(f"d{d}", 0, base + 0.05)] * 3
        rows_c += [(f"d{d}", 0, base)] * 5
    r = im.standardised(_frame(rows_t), _frame(rows_c), n_boot=500)
    # the day effect is shared, but drawn days change the mix: the interval brackets 0.05 and is narrow only when
    # every day weighs alike in both groups, which it does here (3 and 5 runners every day)
    assert r["diff"] == pytest.approx(0.05)
    assert r["ci90"][0] == pytest.approx(0.05) and r["ci90"][1] == pytest.approx(0.05)


def test_bootstrap_apart_when_the_days_differ():
    t = _frame([("a", 0, 0.1), ("b", 0, 0.3)])
    c = _frame([("x", 0, 0.0), ("y", 0, 0.0)])
    r = im.standardised(t, c, n_boot=400)
    assert not r["joint_days"] and r["diff"] == pytest.approx(0.2)
    assert 0.1 - 1e-12 <= r["ci90"][0] <= r["ci90"][1] <= 0.3 + 1e-12


def test_standardised_with_no_controls_says_no_data():
    r = im.standardised(_frame([("d1", 0, 0.1)]), _frame([]), n_boot=10)
    assert r["note"] == "no data found" and r["n_control"] == 0


def test_by_day():
    t = _frame([("d1", 0, 0.2), ("d2", 0, 0.4)])
    c = _frame([("d1", 0, 0.0), ("d2", 0, 0.1)])
    rows = im.by_day(t, c)
    assert [round(x["diff"], 6) for x in rows] == [0.2, 0.3]


def test_books_sp_money_counts_values_before_the_off():
    s = im.books_sp_money(_books())
    assert s["sp_back_taken"]["with_value"] == 0
    assert s["sp_lay_taken"]["with_value"] > 0 and s["sp_lay_taken"]["above_zero"] == 0
    assert "note" in im.books_sp_money(pd.DataFrame({"market_id": ["1"]}))


def _mc(mid, rc=None, defn=None, img=False):
    m = {"id": mid}
    if rc is not None:
        m["rc"] = rc
    if defn is not None:
        m["marketDefinition"] = defn
    if img:
        m["img"] = True
    return m


def test_stream_pool_reads_the_sp_money_around_our_lay_and_at_the_close():
    t = lambda s: T0 + timedelta(seconds=s)
    open_def = {"status": "OPEN", "inPlay": False, "marketTime": "2026-11-22T14:10:00Z",
                "runners": [{"id": 11, "status": "ACTIVE"}, {"id": 12, "status": "ACTIVE"}]}
    events = [
        (t(-100), _mc("1.1", rc=[{"id": 11, "spb": [[1.01, 20.0]], "spl": [[1000, 30.0]]}, {"id": 12}], defn=open_def,
                      img=True)),
        (t(-10), _mc("1.7", rc=[{"id": 1, "spl": [[1000, 5.0]]}])),          # another market: ignored
        (t(5), _mc("1.1", rc=[{"id": 11, "spl": [[1000, 80.0]]}])),           # our GBP50 arrives
        (t(300), _mc("1.1", rc=[{"id": 11, "spb": [[1.01, 25.0]]}])),
        (t(600), _mc("1.1", defn={**open_def, "inPlay": True}, rc=[{"id": 11, "spl": [[1000, 0.0]]}])),
        (t(700), _mc("1.1", defn={**open_def, "status": "CLOSED", "inPlay": True,
                                  "runners": [{"id": 11, "status": "LOSER", "bsp": 3.4},
                                              {"id": 12, "status": "WINNER", "bsp": 1.9}]})),
    ]
    targets = pd.DataFrame({"market_id": ["1.1", "1.1"], "selection_id": [11, 12],
                            "t_ref": [pd.Timestamp(T0), pd.Timestamp(T0)]})
    p = im.stream_pool(iter(events), targets, before=30, after=60).set_index("selection_id")
    assert p.loc[11, "spl_before"] == 30.0 and p.loc[11, "spl_after"] == 80.0
    assert p.loc[11, "spb_before"] == 20.0 and p.loc[11, "spb_close"] == 25.0
    assert p.loc[11, "spl_close"] == 80.0                 # the in-play change is not the last open book
    assert p.loc[11, "bsp_stream"] == 3.4 and p.loc[12, "bsp_stream"] == 1.9
    assert p.loc[12, "spl_close"] == 0.0


def test_pool_summary_and_share_split():
    r = pd.DataFrame({"kind": ["win"] * 4, "group": ["laid", "laid", "other_race", "other_race"],
                      "liability": [50.0, 50.0, np.nan, np.nan], "spl_before": [10.0, 0.0, 0, 0],
                      "spl_after": [60.0, 20.0, 0, 0], "spl_close": [100.0, 50.0, 5.0, 0.0],
                      "spb_close": [10.0, 0.0, 4.0, 0.0], "bsp": [3.0, 4.0, 2.0, 5.0], "drift": [0.1, 0.3, 0, 0]})
    rows = {x["group"]: x for x in im.pool_summary(r)}
    assert rows["laid"]["share_lay_seen_in_stream"] == 0.5
    assert rows["laid"]["median_our_share_of_sp_lays"] == pytest.approx(0.75)
    assert rows["laid"]["median_spl_jump_at_our_lay"] == pytest.approx(35.0)
    assert rows["other_race"]["share_sp_backs"] == 0.5
    sp = {x["split"]: x for x in im.share_split(r)}
    assert sp["at or under the median share"]["mean_drift"] == pytest.approx(0.1)
    assert sp["above the median share"]["mean_drift"] == pytest.approx(0.3)


def test_markdown_renders_with_and_without_data():
    res = {"first": "2026-11-21", "last": "2026-11-29", "lead_s": 595.0, "sources": {
        "recorder": {"books_file": "books_greyhound.csv", "days": [], "days_without": ["2026-11-21"],
                     "days_before": [], "books_sp_money": {"2026-11-21": {"note": "no data found"}}}},
        "stream": {"days": []}}
    md = im.markdown(res)
    assert "no data found" in md and chr(0x2014) not in md


# --------------------------------------------------------------------------------------------------------------------
# The unsettled markets
# --------------------------------------------------------------------------------------------------------------------

def test_parse_markets():
    assert un.parse_markets(None) == list(un.DEFAULT_MARKETS) and len(un.DEFAULT_MARKETS) == 6
    assert un.parse_markets("1.2:2026-11-22, 1.3:2026-11-23") == [("1.2", "2026-11-22"), ("1.3", "2026-11-23")]
    with pytest.raises(ValueError):
        un.parse_markets("1.2")


def _sent():
    return [{"action": "lay", "status": "PENDING", "bet_id": "555", "liability": "50.0", "kind": "win"}]


def test_conclude_voided_is_nothing_at_stake():
    cl = un.cleared_rows([{"marketId": "1.1", "selectionId": 11, "betId": "555", "customerOrderRef": "spl-1122-1.1-11",
                           "side": "LAY", "orderType": "MARKET_ON_CLOSE", "sizeSettled": 0}], "VOIDED")
    c = un.conclude(_sent(), cl, {"served": False})
    assert c["verdict"] == "voided" and c["money_at_stake"] is False


def test_conclude_settled_open_and_no_record():
    st = un.cleared_rows([{"marketId": "1.1", "betId": "555", "customerOrderRef": "x", "side": "LAY",
                           "profit": -12.5, "sizeSettled": 10, "priceMatched": 2.25}], "SETTLED")
    c = un.conclude(_sent(), st, {"served": False})
    assert c["verdict"] == "settled" and c["settled_profit"] == -12.5      # matched by bet id
    assert st[0]["liability"] == pytest.approx(12.5)
    book = un.book_summary({"marketId": "1.1", "status": "SUSPENDED", "runners": [
        {"selectionId": 11, "status": "ACTIVE", "orders": [{"betId": "555", "status": "EXECUTABLE", "side": "LAY",
                                                            "orderType": "MARKET_ON_CLOSE", "bspLiability": 50}]},
        {"selectionId": 12, "status": "REMOVED", "removalDate": "2026-11-22T14:05:00Z"}]})
    assert [r["selection_id"] for r in book["runners_removed"]] == [12]
    c = un.conclude(_sent(), [], book)
    assert c["verdict"] == "open at Betfair" and c["money_at_stake"] is True and c["open_liability"] == 50.0
    c = un.conclude(_sent(), [], {**book, "orders": [], "status": "CLOSED"})
    assert c["verdict"] == "no record" and c["money_at_stake"] is None
    assert un.conclude([], [], {"served": False})["verdict"] == "no lay sent"


def test_others_orders_are_not_ours():
    cl = un.cleared_rows([{"marketId": "1.1", "betId": "9", "customerOrderRef": "el-1122-1.1-11", "side": "LAY"}],
                         "LAPSED")
    assert not cl[0]["ours"]
    assert un.conclude(_sent(), cl, {"served": False})["verdict"] == "no record"


class _Data:
    def __init__(self):
        self.calls = []

    def _read(self, method, params):
        self.calls.append((method, params))
        if method == "listClearedOrders":
            return {"clearedOrders": [{"marketId": "1.265831819", "betId": "1", "customerOrderRef": "spl-1122-x",
                                       "side": "LAY"}] if params["betStatus"] == "LAPSED" else [],
                    "moreAvailable": False}
        return [{"marketId": "1.265831819", "status": "CLOSED", "runners": []}]


class _Store:
    def get(self, key):
        if key == "greyhound/sp_lay/live/2026-11-22/ledger.csv":
            return pd.DataFrame([{"time_utc": "t", "kind": "win", "action": "lay", "market_id": "1.265831819",
                                  "selection_id": 11, "liability": 50.0, "bet_id": 1.0, "status": "PENDING"}]
                                ).to_csv(index=False).encode()
        return None


def test_check_reads_only_and_concludes():
    d = _Data()
    res = un.check(_Store(), d, [("1.265831819", "2026-11-22"), ("1.265881280", "2026-11-23")])
    assert {m for m, _ in d.calls} == {"listClearedOrders", "listMarketBook"}
    assert sorted(p["betStatus"] for m, p in d.calls if m == "listClearedOrders") == sorted(un.STATUSES)
    m0, m1 = res["markets"]
    assert m0["ledger"][0]["bet_id"] == "1" and m0["conclusion"]["verdict"] == "lapsed"
    assert not m1["ledger_found"] and m1["conclusion"]["verdict"] == "no lay sent"
    md = un.report_md(res)
    assert "1.265831819" in md and chr(0x2014) not in md
    json.dumps(res, default=str)


def test_the_exchange_reader_refuses_orders():
    from trading.exchange import BetfairData

    class _Client:
        def _api_call(self, method, params):
            return {}
    data = BetfairData(client=_Client())
    for method in ("placeOrders", "cancelOrders", "replaceOrders", "updateOrders"):
        with pytest.raises(ValueError):
            data._read(method, {})
    assert data._read("listClearedOrders", {}) == {}


def test_standardised_without_a_common_band():
    r = im.standardised(_frame([("d1", 0, 0.1)]), _frame([("d1", 1, 0.0)]), n_boot=10)
    assert r["note"].startswith("no data found") and "diff" not in r


def test_stream_events_reads_each_part_in_order():
    import gzip
    import io as _io

    def line(pt, mid):
        return json.dumps({"rt": "2026-11-22T14:00:00Z", "m": json.dumps({"op": "mcm", "pt": pt, "mc": [{"id": mid}]})})

    parts = {"betfair_stream/greyhound/2026-11-22/part-0002.jsonl.gz": [line(2000, "1.2")],
             "betfair_stream/greyhound/2026-11-22/part-0001.jsonl.gz": [line(1000, "1.1"), "not json"],
             "betfair_stream/greyhound/2026-11-22/notes.txt": []}

    class _S3:
        def list_objects_v2(self, Bucket, Prefix, **kw):
            return {"Contents": [{"Key": k} for k in parts if k.startswith(Prefix)], "IsTruncated": False}

        def get_object(self, Bucket, Key):
            return {"Body": _io.BytesIO(gzip.compress("\n".join(parts[Key]).encode()))}

    ev = list(im.stream_events(_S3(), "b", "2026-11-22"))
    assert [mc["id"] for _, mc in ev] == ["1.1", "1.2"]
    assert ev[0][0] == datetime.fromtimestamp(1.0, tz=timezone.utc)

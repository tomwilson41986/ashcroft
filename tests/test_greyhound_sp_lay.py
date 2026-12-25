"""greyhound/sp_lay.py: the served picks laid once at the SP in the last minutes before the off, never past the
day's loss limit at its worst, stopped by its own STOP, and nothing sent unless switched on."""

import io
import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from greyhound import sp_lay as sl
from sources.common import Store
from trading.exchange import Book, Fill, Quote

DAY = date(2026, 11, 21)
T0 = datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc)
CUT = -0.04


class FakeX:
    def __init__(self, removed=(), status="OPEN", places=None):
        self.sent, self.cancelled, self.cleared_rows = [], [], []
        self.removed, self.mstatus = set(removed), status
        self.places = places or {}                  # PLACE market -> the places it pays (2 unless named; None: unread)
        self.book_calls = []

    def books(self, mids, with_sp=False):
        out = {}
        for m in mids:
            sids = range(101, 107) if m.startswith("2.") else range(1, 7)      # a PLACE market's own selection ids
            out[m] = Book(market_id=m, status=self.mstatus, inplay=False, total_matched=0.0,
                          runners={s: Quote(selection_id=s, status="REMOVED" if (m, s) in self.removed else "ACTIVE")
                                   for s in sids})
        return out

    def lay_at_bsp(self, mid, sid, liability, ref):
        self.sent.append((mid, sid, liability, ref))
        return Fill(market_id=mid, selection_id=sid, side="LAY", order_type="MARKET_ON_CLOSE", price=0.0,
                    size=liability, bet_id=f"b{len(self.sent)}", status="PENDING")

    def cleared(self, mids):
        return [c for c in self.cleared_rows if c["marketId"] in mids]

    def _call(self, method, params):
        if method == "listMarketBook":
            self.book_calls.append(list(params["marketIds"]))
            return [{"marketId": m, "numberOfWinners": self.places.get(m, 2)} for m in params["marketIds"]]
        self.cancelled.append((method, params))
        return {"status": "SUCCESS"}


def served(n_races=8, minutes_apart=3, first_off_min=5):
    """Races of six runners; in each, trap 6 is under the cut (a pick) and the rest are not."""
    rows = []
    for i in range(n_races):
        off = T0 + timedelta(minutes=first_off_min + i * minutes_apart)
        for t in range(1, 7):
            rows.append({"day": f"{DAY}", "race_id": f"r{i}", "market_id": f"1.{100 + i}", "selection_id": t,
                         "trap": t, "dog_id": 1000 * i + t, "dog_name": f"dog{t}", "track": "Romford",
                         "race_time": off.strftime("%H:%M"), "off_utc": off.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "field": 6, "s": -0.08 if t == 6 else 0.016, "served_utc": "x", "code_hash": "h"})
    return pd.DataFrame(rows)


def put_served(st, frame, prefix="greyhound/sp_offset/challenger/served"):
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    st.put(f"{prefix}/{DAY}.csv", buf.getvalue().encode())


@pytest.fixture
def store(tmp_path):
    """The monthly refit's day (the owner, 7 Dec 2026): its served runners and the day's pin with its cut."""
    st = Store(root=tmp_path)
    put_served(st, served())
    st.put(f"greyhound/sp_offset/challenger/served/{DAY}.json",
           json.dumps({"day": f"{DAY}", "month": "2026-11", "cuts": {"lay_bottom10": CUT}}).encode())
    return st


def catalogue(n_races=8, minutes_apart=3, first_off_min=5, skip=()):
    """The recorder's catalogue: each race's WIN market (1.1xx, selections 1-6) and PLACE market (2.1xx, selections
    101-106), the runners named '<trap>. dog<trap>'; ``skip``: (race, trap) left out of the PLACE market."""
    rows = []
    for i in range(n_races):
        off = (T0 + timedelta(minutes=first_off_min + i * minutes_apart)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for t in range(1, 7):
            rows.append({"market_id": f"1.{100 + i}", "market_type": "WIN", "event_id": f"e{i}", "market_start_utc": off,
                         "selection_id": t, "runner_name": f"{t}. dog{t}"})
            if (i, t) not in skip:
                rows.append({"market_id": f"2.{100 + i}", "market_type": "PLACE", "event_id": f"e{i}",
                             "market_start_utc": off, "selection_id": 100 + t, "runner_name": f"{t}. Dog{t}"})
    return pd.DataFrame(rows)


def trader(store, x, live=True, clock=None, kill=lambda: False, cfg=None, cat=None):
    t = sl.SpLay(store, x, dict(sl.CONFIG, **(cfg or {})), DAY, live, kill=kill, comm=0.02,
                 clock=clock or (lambda: T0), catalogue=lambda day: cat)
    t.load()
    return t


def test_the_loss_room_is_the_day_at_its_worst():
    assert sl.loss_room(0.0, 0.0, 50.0, 300.0)[0]
    assert sl.loss_room(0.0, 250.0, 50.0, 300.0)[0]                 # 300 at the worst: exactly the limit
    assert not sl.loss_room(0.0, 260.0, 50.0, 300.0)[0]
    assert not sl.loss_room(-300.0, 0.0, 50.0, 300.0)[0]            # the limit reached: nothing more today
    assert sl.loss_room(120.0, 350.0, 50.0, 300.0)[0]               # a winning day buys room
    assert sl.net_after_commission({"a": 10.0, "b": -50.0}, 0.02) == pytest.approx(9.8 - 50.0)


def test_only_the_picks_due_in_the_window_are_laid_once_each_with_the_owners_stake(store):
    x = FakeX()
    t = trader(store, x)
    assert t.step() == 2                                            # races off at +5 and +8 min (the window is 10 min)
    assert [s[:3] for s in x.sent] == [("1.100", 6, 50.0), ("1.101", 6, 50.0)]
    assert x.sent[0][3] == "spl-1121-1.100-6" and len(x.sent[0][3]) <= 32
    assert t.step() == 0                                            # never twice
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")))
    assert led.action.tolist() == ["lay", "lay"] and set(led.status) == {"PENDING"}


def test_a_removed_runner_in_the_race_or_a_closed_market_skips_the_race(store):
    x = FakeX(removed={("1.100", 3)})
    t = trader(store, x)
    t.step()
    assert [s[0] for s in x.sent] == ["1.101"]
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")))
    assert "runner 3 REMOVED" in led[led.action == "skip"].note.iloc[0]
    x2 = FakeX(status="SUSPENDED")
    t2 = trader(store, x2)
    t2.mode = "live2"                                               # a separate ledger for this half
    t2.step()
    assert x2.sent == []


def test_the_limit_holds_the_seventh_open_lay_and_frees_room_as_races_settle(store):
    clock = {"now": T0}                                             # all 8 races due (the window widened to an hour)
    t = trader(store, FakeX(), clock=lambda: clock["now"], cfg={"place_from_seconds": 3600, "daily_loss_limit": 300.0})
    t.step()
    assert len(t.x.sent) == 6 and t.open_liability() == 300.0       # 6 x 50 open: -300 at worst, exactly the limit
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")))
    assert (led.action == "hold").sum() == 2                         # the other 2 held, each logged once
    t.step()
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")))
    assert (led.action == "hold").sum() == 2 and len(t.x.sent) == 6
    # two of them settle as winners for us (the laid dogs lost): room for more
    t.x.cleared_rows = [{"marketId": t.x.sent[0][0], "customerOrderRef": t.x.sent[0][3], "profit": 10.0},
                        {"marketId": t.x.sent[1][0], "customerOrderRef": t.x.sent[1][3], "profit": 12.0}]
    t.refresh_settled(force=True)
    assert t.settled["net"] == pytest.approx(22.0 * 0.98) and t.open_liability() == 200.0
    t.step()
    assert len(t.x.sent) == 8                                       # 21.56 - 200 - 50 - 50 = -278.44: both held picks go


def test_a_stop_lays_nothing_and_cancels_the_sp_lays_not_yet_off(store):
    flag = {"on": False}
    t = trader(store, FakeX(), kill=lambda: flag["on"])
    t.step()
    assert len(t.x.sent) == 2
    flag["on"] = True
    t.served = served(n_races=12)
    assert t.step() == 0
    assert [c[1]["instructions"][0]["betId"] for c in t.x.cancelled] == ["b1", "b2"]
    t.step()                                                        # cancelled once, not every poll
    assert len(t.x.cancelled) == 2


def test_paper_sends_nothing_and_a_restart_does_not_lay_again(store):
    x = FakeX()
    t = trader(store, x, live=False)
    t.step()
    assert x.sent == [] and sum(1 for r in t.rows if r["action"] == "paper_lay") == 2
    x2 = FakeX()
    t1 = trader(store, x2)
    t1.step()
    t2 = trader(store, x2)                                          # a restarted session, same day
    t2.resume()
    assert t2.step() == 0 and len(x2.sent) == 2 and t2.open_liability() == 100.0
    assert sl.switch_on({"GREYHOUND_SP_LAY": "live"}) and not sl.switch_on({"GREYHOUND_SP_LAY": "paper"})
    assert not sl.switch_on({})


def test_the_reconcile_reads_betfairs_settled_bets_on_our_references(store):
    x = FakeX()
    t = trader(store, x)
    t.step()
    x.cleared_rows = [{"marketId": "1.100", "customerOrderRef": "spl-1121-1.100-6", "profit": -50.0},
                      {"marketId": "1.101", "customerOrderRef": "spl-1121-1.101-6", "profit": 7.5},
                      {"marketId": "1.101", "customerOrderRef": "el-1121-x", "profit": 99.0}]
    r = sl.reconcile(store, x, DAY, 0.02)
    assert r["lays"] == 2 and r["settled"] == 2 and r["profit_gross"] == -42.5
    assert r["profit_net"] == pytest.approx(-50.0 + 7.5 * 0.98)


def test_the_owners_settings_win_and_place_at_gbp50_and_one_gbp1000_limit():
    assert sl.CONFIG["liability"] == 50.0 and sl.CONFIG["place_liability"] == 50.0 and sl.CONFIG["place"]
    assert sl.CONFIG["place_mode"] == "paper"                       # the owner, 21 Dec 2026: no live place lays
    assert sl.CONFIG["daily_loss_limit"] == 1000.0
    assert sl.CONFIG["place_max_places"] == 2                       # the owner, 7 Dec 2026: no 3-place markets
    assert sl.CONFIG["model"] == "monthly"                          # the owner, 7 Dec 2026: monthly refits
    assert sl.ref_for(DAY, "2.100", 106, "place") == "spl-p1121-2.100-106" and sl.is_ours("spl-p1121-2.1-1", DAY)
    assert sl.is_ours("spl-1121-1.1-1", DAY) and not sl.is_ours("spl-1120-1.1-1", DAY) and not sl.is_ours("el-1121", DAY)


def test_the_place_market_is_the_races_and_the_runner_is_matched_by_name():
    pairs = sl.place_pairs(catalogue(2))
    got = pairs.set_index(["market_id", "selection_id"])
    assert got.loc[("1.100", 6)].tolist() == ["2.100", 106] and len(pairs) == 12
    two = pd.concat([catalogue(1), catalogue(1).query("market_type == 'PLACE'").assign(market_id="2.999")])
    assert sl.place_pairs(two).empty                                # two PLACE markets in a race: which is unknown
    assert sl.place_pairs(None).empty


def test_each_pick_is_laid_to_win_and_to_be_placed_under_one_limit(store):
    x = FakeX()
    t = trader(store, x, cat=catalogue(), cfg={"place_mode": "live"})
    t.load()
    assert t.step() == 4                                            # two races in the window, win and place each
    assert [(m, s, r) for m, s, _, r in x.sent] == [("1.100", 6, "spl-1121-1.100-6"), ("2.100", 106, "spl-p1121-2.100-106"),
                                                    ("1.101", 6, "spl-1121-1.101-6"), ("2.101", 106, "spl-p1121-2.101-106")]
    assert t.open_liability() == 200.0 and t.step() == 0           # never twice
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")))
    assert led.kind.tolist() == ["win", "place", "win", "place"]
    # the one limit counts both markets: GBP150 lets three GBP50 lays through, the fourth is held
    x2 = FakeX()
    t2 = trader(store, x2, cat=catalogue(), cfg={"daily_loss_limit": 150.0, "place_mode": "live"})
    t2.mode = "live-b"
    t2.load()
    t2.step()
    assert len(x2.sent) == 3 and t2.open_liability() == 150.0


def test_a_place_lay_is_skipped_when_its_race_changed_and_the_win_lay_still_goes(store):
    x = FakeX(removed={("2.100", 103)})                             # trap 3 out of race 0's PLACE market only
    t = trader(store, x, cat=catalogue(skip={(1, 2)}), cfg={"place_mode": "live"})             # trap 2 of race 1 missing from its PLACE market
    t.load()
    t.step()
    assert [m for m, *_ in x.sent] == ["1.100", "1.101"]
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")), dtype={"market_id": str})
    sk = led[(led.action == "skip") & (led.kind == "place")].set_index("market_id")
    # race 0: trap 3 removed from the PLACE market; race 1: trap 2 not in it, so the race cannot be checked whole
    assert sorted(sk.index) == ["2.100", "2.101"] and "runner 103 REMOVED" in sk.loc["2.100", "note"]


def test_a_place_market_paying_three_is_skipped_and_its_win_lay_still_goes(store):
    x = FakeX(places={"2.100": 3})                                  # race 0's PLACE market pays 3, race 1's pays 2
    t = trader(store, x, cat=catalogue(), cfg={"place_mode": "live"})
    assert t.step() == 3
    assert [m for m, *_ in x.sent] == ["1.100", "1.101", "2.101"]
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")), dtype={"market_id": str})
    sk = led[(led.action == "skip") & (led.kind == "place")]
    assert sk.market_id.tolist() == ["2.100"] and "pays 3 places" in sk.note.iloc[0]
    assert t.step() == 0 and x.book_calls == [["2.100", "2.101"]]  # each market's places read once, never laid later


def test_a_place_market_whose_places_are_not_read_is_held_and_laid_once_they_are(store):
    x = FakeX(places={"2.100": None})                               # Betfair leaves numberOfWinners out
    t = trader(store, x, cat=catalogue(), cfg={"place_mode": "live"})
    assert t.step() == 3 and [m for m, *_ in x.sent] == ["1.100", "1.101", "2.101"]
    assert t.step() == 0                                            # held, logged once, asked again
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")), dtype={"market_id": str})
    h = led[led.action == "hold"]
    assert h.market_id.tolist() == ["2.100"] and "not read" in h.note.iloc[0]
    x.places["2.100"] = 2
    assert t.step() == 1 and x.sent[-1][0] == "2.100"


def test_the_reconcile_splits_win_and_place(store):
    x = FakeX()
    t = trader(store, x, cat=catalogue(), cfg={"place_mode": "live"})
    t.load()
    t.step()
    x.cleared_rows = [{"marketId": "1.100", "customerOrderRef": "spl-1121-1.100-6", "profit": 5.0},
                      {"marketId": "2.100", "customerOrderRef": "spl-p1121-2.100-106", "profit": -50.0}]
    r = sl.reconcile(store, x, DAY, 0.02)
    assert r["by_kind"]["win"]["profit_net"] == pytest.approx(4.9) and r["by_kind"]["place"]["profit_net"] == -50.0
    assert r["lays"] == 4 and r["settled"] == 2


def test_a_restart_keeps_the_bet_ids_as_betfair_wrote_them(store):
    x = FakeX()
    x.lay_at_bsp = lambda mid, sid, liab, ref: Fill(market_id=mid, selection_id=sid, side="LAY", order_type="MARKET_ON_CLOSE",
                                                     price=0.0, size=liab, bet_id="452338393168", status="PENDING")
    t1 = trader(store, x)
    t1.step()
    t2 = trader(store, x)
    t2.resume()
    assert {v["bet"] for v in t2.placed.values()} == {"452338393168"}
    led = store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv").decode()
    led = led.replace("452338393168", "452338393168.0")             # as an earlier resume wrote it on 21 Nov
    store.put(f"greyhound/sp_lay/live/{DAY}/ledger.csv", led.encode())
    t3 = trader(store, x)
    t3.resume()
    assert {v["bet"] for v in t3.placed.values()} == {"452338393168"}



def test_the_monthly_refits_picks_and_its_days_cut_are_laid_and_the_frozen_files_are_not_read(store):
    frozen = served().assign(s=lambda f: f.s.where(f.trap != 6, 0.016).where(f.trap != 1, -0.2))
    store.put("greyhound/sp_offset/meta.json", json.dumps({"cuts": {"lay_bottom10": -0.5}}).encode())
    put_served(store, frozen, prefix="greyhound/sp_offset/served")
    x = FakeX()
    t = trader(store, x, cfg={"place": False})
    assert t.cut == CUT and t.model == "monthly 2026-11"
    assert t.step() == 2 and {s[1] for s in x.sent} == {6}          # the refit's trap 6, never the frozen trap 1
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")))
    assert set(led.model) == {"monthly 2026-11"}


def test_a_day_the_monthly_refit_has_not_pinned_lays_nothing_and_never_falls_back_to_the_frozen_model(tmp_path):
    st = Store(root=tmp_path)
    put_served(st, served())                                         # served, but no pin yet
    st.put("greyhound/sp_offset/meta.json", json.dumps({"cuts": {"lay_bottom10": CUT}}).encode())
    put_served(st, served(), prefix="greyhound/sp_offset/served")
    x = FakeX()
    t = trader(st, x, cfg={"place": False})
    assert t.cut is None and t.step() == 0 and not x.sent
    st.put(f"greyhound/sp_offset/challenger/served/{DAY}.json",
           json.dumps({"day": f"{DAY}", "month": "2026-12", "cuts": {"lay_bottom10": CUT}}).encode())
    t.load()                                                         # the next reload finds the pin
    assert t.model == "monthly 2026-12" and t.step() == 2


def test_the_frozen_model_is_the_off_switch(tmp_path):
    st = Store(root=tmp_path)
    st.put("greyhound/sp_offset/meta.json", json.dumps({"cuts": {"lay_bottom10": CUT}}).encode())
    put_served(st, served(), prefix="greyhound/sp_offset/served")
    x = FakeX()
    t = trader(st, x, cfg={"place": False, "model": "frozen"})
    assert t.model == "frozen" and t.step() == 2



# The greyhound review, 17 Dec 2026 (the owner: "make all changes"): a serve on a broken GBGB history lays nothing
# more that day; a stale model month is flagged and laid; a voided, lapsed or cancelled lay frees its liability.

def _health(store, complete, why=()):
    store.put(f"greyhound/sp_offset/challenger/served/{DAY}.health.json",
              json.dumps({"day": f"{DAY}", "complete": complete, "why": list(why)}).encode())


def test_a_serve_on_a_broken_history_lays_nothing_and_says_why_once(store):
    _health(store, False, ["GBGB 2026-11-20: runs left out of the history"])
    x = FakeX()
    t = trader(store, x, cfg={"place": False})
    assert t.blocked and t.step() == 0 and not x.sent
    t.load()
    t.step()
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")))
    assert (led.action == "block").sum() == 1 and "left out" in led.note[led.action == "block"].iloc[0]


def test_a_whole_history_or_no_health_file_lays_as_before(store):
    x = FakeX()
    assert trader(store, x, cfg={"place": False}).step() == 2      # no health file: a serve from before the change
    _health(store, True)
    x2 = FakeX()
    t = trader(store, x2, cfg={"place": False})
    assert not t.blocked and not t.stale_model and t.step() == 2


def test_a_block_found_mid_day_stops_the_rest(store):
    clock = {"now": T0}
    x = FakeX()
    t = trader(store, x, clock=lambda: clock["now"], cfg={"place": False})
    assert t.step() == 2                                            # the first two races, before the health is read
    _health(store, False, ["GBGB 2026-11-20: stored copy holds 10 races against 60 usual (under 80%)"])
    t.load()
    clock["now"] = T0 + timedelta(minutes=10)
    assert t.step() == 0 and len(x.sent) == 2


def test_a_stale_model_month_is_flagged_and_still_laid(store):
    store.put(f"greyhound/sp_offset/challenger/served/{DAY}.json",
              json.dumps({"day": f"{DAY}", "month": "2026-10", "cuts": {"lay_bottom10": CUT}}).encode())
    x = FakeX()
    t = trader(store, x, cfg={"place": False})
    assert t.stale_model and not t.blocked and t.step() == 2
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")))
    assert (led.action == "alert").sum() == 1
    assert sl.health_verdict(None, "2026-11", DAY) == ("", False)
    assert sl.health_verdict({"complete": False, "why": []}, "2026-10", DAY)[1] is True


class VoidX(FakeX):
    """Betfair's cleared orders by status: the first lay voided, nothing settled."""

    def _call(self, method, params):
        if method == "listClearedOrders":
            if params["betStatus"] == "VOIDED":
                m, s, liab, ref = self.sent[0]
                rows = [{"marketId": m, "betId": "b1", "customerOrderRef": ref},
                        {"marketId": m, "betId": "other", "customerOrderRef": "ash-1121-x"}]   # not ours
                return {"clearedOrders": [r for r in rows if r["marketId"] in params["marketIds"]]}
            return {"clearedOrders": []}
        return super()._call(method, params)


def test_a_voided_lay_frees_its_liability_and_only_ours_count(store):
    x = VoidX()
    t = trader(store, x, cfg={"place_from_seconds": 3600, "daily_loss_limit": 300.0, "place": False})
    t.step()
    assert len(x.sent) == 6 and t.open_liability() == 300.0
    t.refresh_settled(force=True)
    assert t.freed == {"b1"} and t.open_liability() == 250.0
    t.step()
    assert len(x.sent) == 7                                         # the room the void freed is used


def test_freed_bets_reads_each_status_and_survives_a_failed_read():
    calls = []

    def call(method, params):
        calls.append(params["betStatus"])
        if params["betStatus"] == "LAPSED":
            raise RuntimeError("timeout")
        return {"clearedOrders": [{"betId": "9", "customerOrderRef": f"spl-p{DAY:%m%d}-2.1-101"}]}
    assert sl.freed_bets(call, ["2.1"], DAY) == {"9"}
    assert calls == ["VOIDED", "LAPSED", "CANCELLED"]


def test_the_review_settings_block_a_broken_history_by_default():
    assert sl.CONFIG["lay_on_incomplete_history"] is False
    assert sl.FREED_STATUSES == ("VOIDED", "LAPSED", "CANCELLED")


def test_the_place_lay_is_on_paper_the_win_lay_still_goes_and_the_limit_is_the_win_lays_alone(store):
    # the owner, 21 Dec 2026: "stop place lays in live, keep tracking them on paper"
    x = FakeX()
    t = trader(store, x, cat=catalogue(), cfg={"daily_loss_limit": 100.0})
    t.load()
    assert t.step() == 2                                            # two races in the window: the win lays only
    assert [(m, s, r) for m, s, _, r in x.sent] == [("1.100", 6, "spl-1121-1.100-6"), ("1.101", 6, "spl-1121-1.101-6")]
    assert not any(r.startswith("spl-p") for _, _, _, r in x.sent)  # no PLACE order
    led = pd.read_csv(io.BytesIO(store.get(f"greyhound/sp_lay/live/{DAY}/ledger.csv")), dtype={"market_id": str})
    pp = led[led.action == "paper_place"]
    assert pp.market_id.tolist() == ["2.100", "2.101"] and pp.selection_id.tolist() == [106, 106]
    assert set(pp.status) == {"PAPER"} and set(pp["mode"]) == {"paper"} and set(pp.kind) == {"place"}
    assert set(led[led.action == "lay"].kind) == {"win"}
    assert t.open_liability() == 100.0                              # the paper rows carry no liability: GBP100 fits both wins
    assert t.step() == 0 and len(led) == 4                          # never twice
    t2 = trader(store, x, cat=catalogue(), cfg={"daily_loss_limit": 100.0})     # a restart: nothing again, no open paper
    t2.resume()
    t2.load()
    assert t2.step() == 0 and len(x.sent) == 2 and t2.open_liability() == 100.0
    assert sl.reconcile(store, x, DAY, 0.02)["lays"] == 2           # the reconcile reads the win lays only


def test_a_paper_place_row_keeps_the_two_place_rule_and_the_intact_race_check(store):
    x = FakeX(places={"2.100": 3}, removed={("2.101", 103)})
    t = trader(store, x, cat=catalogue())
    t.load()
    assert t.step() == 2
    place = [r for r in t.rows if r["kind"] == "place"]
    assert [r["action"] for r in place] == ["skip", "skip"] and not any(r["action"] == "paper_place" for r in t.rows)


def test_only_the_word_live_sends_a_place_lay():
    for v, want in (("live", "live"), ("LIVE", "live"), ("paper", "paper"), ("", "paper"), (None, "paper"), ("yes", "paper")):
        t = sl.SpLay.__new__(sl.SpLay)
        t.cfg = {"place_mode": v}
        assert t.place_mode() == want
    t.cfg = {}
    assert t.place_mode() == "paper"

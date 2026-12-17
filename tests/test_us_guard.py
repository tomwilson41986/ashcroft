"""us/guard.py, the bettor's order path through desk/risk.RiskKernel, the ledger read-back, us/programme_check.py and
the horse-us-picks limit slots (reports/us_model_review_1207.md sections 5 and 8, PR B).

FIXTURES ONLY: every market, price, limit, funds figure, daily P&L and panel verdict here is hand-built for the code
(the markets and books are tests/test_us_bettor.py's). No figure here is data, and no limit here is the owner's."""
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from desk import registry
from tests.test_us_bettor import CAT, DAY, FakeEx, picks
from us import bettor as b
from us import guard as g
from us import programme_check as pc

NEAR = datetime(2026, 12, 2, 17, 58, 30, tzinfo=timezone.utc)      # fixture: 90 seconds before the fixture off
LATE = datetime(2026, 12, 2, 17, 59, 30, tzinfo=timezone.utc)      # fixture: 30 seconds before


def strategy(**slots):
    s = next(x for x in registry.load()[0] if x.id == g.STRATEGY_ID)
    lim = {k: None for k in registry.OWNER_LIMIT_FIELDS}
    lim.update(slots)
    return replace(s, raw={**s.raw, "owner_limits": lim})


def guard(now=None, funds=None, live=True, **slots):
    return g.Guard(strategy(**slots), b.STAKE, funds=funds, live=live, now=now or (lambda: NEAR))


class Store:
    """A fixture store: put and get on one dict, like sources.common.Store."""
    def __init__(self, lose_writes=False):
        self.d, self.lose = {}, lose_writes

    def put(self, k, v):
        if not self.lose:
            self.d[k] = v

    def get(self, k):
        return self.d.get(k)


def run(bt, *times):
    found, _ = b.match_picks(picks(), CAT)
    for t in times:
        bt.step(found, t)
    return bt


def statuses(bt):
    return [json.loads(x)["status"] for x in bt.lines]


# --- the registry slots -------------------------------------------------------------------------------------------

def test_the_us_picks_slots_are_registered_and_left_for_the_owner():
    s = next(x for x in registry.load()[0] if x.id == g.STRATEGY_ID)
    assert s.stage == "legacy"
    assert set(s.raw["owner_limits"]) - {"note"} == set(registry.OWNER_LIMIT_FIELDS)
    # the owner, 17 Dec 2026: "Use suggested limits" (GBP4 a market, GBP120 a day, 30 s book age); no other figure
    lim = {k: s.raw["owner_limits"][k] for k in registry.OWNER_LIMIT_FIELDS}
    assert lim == {**{k: None for k in registry.OWNER_LIMIT_FIELDS},
                   "max_market_worst_case": 4.0, "max_day_loss": 120.0, "max_book_age_s": 30}
    assert lim["funds_floor"] is None                                    # the bank is not given: not invented
    assert "17 Dec 2026" in s.raw["owner_limits"]["note"]
    assert s.raw["programme"]["stage"] is None
    assert s.raw["programme"]["stages"] == ["paper", "live tracking at the BSP", "sized"]
    assert g.from_registry(b.STAKE).armed is True


def test_registry_check_passes_and_refuses_a_bad_slot():
    assert registry.main(["--check"]) == 0
    s = next(x for x in registry.load()[0] if x.id == g.STRATEGY_ID)
    bad = {**s.raw, "owner_limits": {"max_day_loss": -1, "max_market_worst_case": "ten", "made_up": None}}
    errs = registry.check_one(bad)
    assert any("max_day_loss" in e for e in errs) and any("max_market_worst_case" in e for e in errs)
    assert any("made_up" in e for e in errs)
    assert any("programme.stage" in e for e in registry.check_one({**s.raw, "programme": {"stages": ["paper"],
                                                                                           "stage": "pilot"}}))


# --- unset limits: the bettor sends exactly as it did -------------------------------------------------------------

@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("back,times,mode", [((4.0, 10.0), (NEAR,), "take"),                # the early price
                                             ((4.0, 1.0), (NEAR, LATE), "take"),            # BSP fallback
                                             ((40.0, 10.0), (NEAR,), "take"),               # over 30-1: skipped
                                             ((4.0, 10.0), (NEAR,), "sp")])
def test_unset_limits_change_nothing(live, back, times, mode):
    a_ex, k_ex = FakeEx(back=back), FakeEx(back=back)
    plain = run(b.Bettor(a_ex, DAY, live=live, mode=mode), *times)
    kept = b.Bettor(k_ex, DAY, live=live, mode=mode, put=Store().put)
    kept.guard = guard(live=live, funds=lambda: pytest.fail("funds read with no floor set"))
    run(kept, *times)
    assert k_ex.sent == a_ex.sent
    assert statuses(kept) == [json.loads(x)["status"] for x in plain.lines] or not plain.lines
    assert kept.staked == plain.staked and kept.halted == plain.halted
    assert not any(s.startswith("REFUSED") for s in statuses(kept))


def test_unset_limits_pass_any_well_formed_order_and_the_kernel_still_holds_the_ladder():
    gd = guard()
    for price in (None, 1.01, 4.0, 31.0, 1000.0):
        assert gd.check(gd.intent("1.10", 7, price, 1e9)).size == b.STAKE
    assert "outside Betfair" in gd.check(gd.intent("1.10", 7, 1001.0, 0)).reason      # what the kernel always enforces


# --- the kernel refuses -------------------------------------------------------------------------------------------

def test_the_day_loss_refuses_the_bet_that_would_pass_it():
    ex = FakeEx()
    bt = b.Bettor(ex, DAY, live=True, put=Store().put)
    bt.guard = guard(max_day_loss=3.0)                       # fixture limit: room for one GBP2 back, not two
    run(bt, NEAR)
    assert len(ex.sent) == 1
    st = statuses(bt)
    assert st[0] == "SUCCESS" and st[1].startswith("REFUSED (risk)") and "day loss" in st[1]
    assert bt.staked == b.STAKE and not bt.halted
    run(bt, NEAR)                                            # a refused bet is not asked again tonight
    assert len(ex.sent) == 1 and len(bt.lines) == 2


def test_the_market_worst_case_refuses():
    ex = FakeEx()
    bt = b.Bettor(ex, DAY, live=True)
    bt.guard = guard(max_market_worst_case=1.0)              # fixture limit under one stake
    run(bt, NEAR)
    assert ex.sent == [] and all("market exposure" in s for s in statuses(bt))


def test_a_stale_book_is_not_sent_and_is_asked_again():
    ex = FakeEx()
    bt = b.Bettor(ex, DAY, live=True)
    clock = {"t": NEAR + timedelta(seconds=60)}
    bt.guard = guard(now=lambda: clock["t"], max_book_age_s=5.0)      # fixture: 60 s old against a 5 s block
    run(bt, NEAR)
    assert ex.sent == [] and bt.lines == [] and bt.placed == {}
    clock["t"] = NEAR + timedelta(seconds=2)
    run(bt, NEAR)
    assert len(ex.sent) == 2


def test_the_funds_floor_refuses_and_fails_safe_when_funds_cannot_be_read():
    gd = guard(funds=lambda: {"availableToBetBalance": 3.0}, funds_floor=2.0)     # fixture: GBP1 above the floor
    assert "funds" in gd.check(gd.intent("1.10", 7, 4.0, 0)).reason
    gd = guard(funds=lambda: {"availableToBetBalance": 100.0}, funds_floor=2.0)
    assert gd.check(gd.intent("1.10", 7, 4.0, 0)).size == b.STAKE
    gd = guard(funds=lambda: None, funds_floor=2.0)
    assert "funds not read" in gd.check(gd.intent("1.10", 7, 4.0, 0)).reason
    gd = guard(funds=lambda: pytest.fail("paper reads no funds"), funds_floor=2.0, live=False)
    assert gd.check(gd.intent("1.10", 7, 4.0, 0)).ok


def test_a_restart_counts_the_bets_already_on():
    gd = guard(max_day_loss=3.0)
    lines = [json.dumps({"ref": "usp-w-1202-7", "status": "SUCCESS", "market_id": "1.10", "selection_id": 7,
                         "stake": 2.0, "price": 4.0}),
             json.dumps({"ref": "usp-w-1202-7", "status": "SUCCESS", "market_id": "1.10", "selection_id": 7}),
             json.dumps({"ref": "usp-p-1202-7", "status": "SKIPPED: x", "market_id": "1.11", "selection_id": 7})]
    assert gd.seed(lines, b.STAKE) == 1
    assert "day loss" in gd.check(gd.intent("1.11", 7, 4.0, 0)).reason


# --- the ledger read-back -----------------------------------------------------------------------------------------

def test_the_ledger_is_read_back_after_each_order():
    st = Store()
    bt = b.Bettor(FakeEx(), DAY, live=True, put=st.put)
    bt.guard, bt.ledger_get = guard(), st.get
    run(bt, NEAR)
    assert bt.ledger_breaks == 0 and len(bt.lines) == 2

    lost = Store(lose_writes=True)                           # the store keeps nothing: every read-back fails
    bt = b.Bettor(FakeEx(), DAY, live=True, put=lost.put)
    bt.guard, bt.ledger_get = guard(), lost.get
    run(bt, NEAR)
    assert bt.ledger_breaks == 2 and not bt.halted           # unarmed: counted and logged, the night as before

    ex = FakeEx()
    bt = b.Bettor(ex, DAY, live=True, put=lost.put)
    bt.guard, bt.ledger_get = guard(max_day_loss=100.0), lost.get      # armed (fixture limit)
    run(bt, NEAR)
    assert bt.halted.startswith("ledger not confirmed") and len(ex.sent) == 1


# --- the programme rule -------------------------------------------------------------------------------------------

def daily(values):
    days = pd.date_range("2026-11-01", periods=len(values), freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame({"day": days, "net": values})


def ledgers(tmp_path, n, fired):
    out = []
    for i in range(n):
        p = tmp_path / f"2026-11-{i + 1:02d}.jsonl"
        st = "REFUSED (risk): below the stake after limits (the strategy's day loss)" if i in fired else "SUCCESS"
        p.write_text(json.dumps({"ref": f"r{i}", "status": st}) + "\n")
        out.append(p)
    (tmp_path / "2026-11-03_paper.jsonl").write_text(json.dumps({"status": "REFUSED (risk): day loss"}) + "\n")
    return out + [tmp_path / "2026-11-03_paper.jsonl"]


PASS = {"read": {"blocks": [{"verdict": "pass"}, {"verdict": "fail"}]}}
FAIL = {"read": {"blocks": [{"verdict": "fail"}, {"verdict": "pass only if the other block's p is at or under 0.025 (Holm)"}]}}


def test_the_panel_status():
    assert pc.panel_status(None)[0] == "pending"
    assert pc.panel_status(PASS)[0] == "pass" and pc.panel_status(FAIL)[0] == "fail"
    assert pc.panel_status({"read": {"verdict": "underpowered"}})[0] == "pending"


def test_stop_when_the_window_upper_bound_is_below_zero():
    v = pc.verdict(daily([-1.0, -2.0] * 15), PASS)            # fixture: 30 losing days
    assert v["verdict"] == "back to paper" and v["window"]["ci90"][1] < 0
    assert any("upper bound" in w for w in v["why"])


def test_stop_when_the_day_loss_stop_fired_on_3_of_10_days(tmp_path):
    v = pc.verdict(daily([5.0, 6.0] * 15), PASS, ledgers(tmp_path, 12, fired={0, 9, 10, 11}))
    assert v["day_loss_stop"]["fired_in_window"] == 3 and v["verdict"] == "back to paper"
    assert v["day_loss_stop"]["ledger_days"] == 12                      # the paper ledger is not counted
    sub = tmp_path / "b"
    sub.mkdir()
    ok = pc.verdict(daily([5.0, 6.0] * 15), PASS, ledgers(sub, 12, fired={0, 1, 10}))     # 2 of 3 before the window
    assert ok["day_loss_stop"]["fired_in_window"] == 1 and ok["verdict"] == "promote"


def test_stop_when_the_panel_fails():
    assert pc.verdict(daily([5.0, 6.0] * 15), FAIL)["verdict"] == "back to paper"


def test_promote_only_with_the_panel_and_the_gate():
    good = daily([5.0, 6.0] * 15)                            # fixture: 30 winning days, a high Sharpe
    v = pc.verdict(good, PASS)
    assert v["gate"]["passed"] and v["verdict"] == "promote"
    assert v["gate"]["n_trials"] >= 298                      # every US trial counted (CONTEST_RULE_VARIANTS included)
    assert pc.verdict(good, None)["verdict"] == "hold"       # panel not read
    short = pc.verdict(daily([5.0, 6.0] * 5), PASS)          # fixture: 10 days: the gate needs 30
    assert short["verdict"] == "hold" and "not read" in short["window"]["read"]


def test_the_cli_reads_files_and_checks_the_daily_rows(tmp_path, capsys):
    p = tmp_path / "daily.csv"
    d = daily([5.0, 6.0] * 15)
    pd.concat([d, pd.DataFrame({"day": ["2026-12-31"], "net": [np.nan]})]).to_csv(p, index=False)
    (tmp_path / "panel.json").write_text(json.dumps(PASS))
    assert pc.main(["--daily", str(p), "--panel", str(tmp_path / "panel.json")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["daily"]["rows_in"] == 31 and out["daily"]["rows_out"] == 30 and out["daily"]["dropped"]["no net"] == 1
    assert out["verdict"] == "promote"
    d.iloc[[0, 0]].to_csv(p, index=False)
    with pytest.raises(SystemExit, match="twice"):
        pc.main(["--daily", str(p)])

"""us/sp_verify.py and us/commission_check_us.py (US review, 7 Dec 2026, section 8 PR A).

Hand-built fixtures only (market ids, prices and commissions written for the code); no figure here is data."""
import ast
import io
import json
from pathlib import Path

import pandas as pd

from sources.common import Store
from us import commission_check_us as cc
from us import sp_verify as sv

ROOT = Path(__file__).resolve().parent.parent


def _bets_fixture() -> pd.DataFrame:
    """FIXTURE rows in the shape us/bettor.py --settle writes to us/bets/<day>_bets_bsp.csv."""
    return pd.DataFrame([
        # a MOC back filled at its BSP
        {"kind": "win", "ref": "usp-w-1204-1", "market_id": "1.1", "selection_id": 1, "price": None,
         "status": "SUCCESS", "bsp": 5.2, "price_matched": 5.2, "profit": -2.0},
        # a MOC back filled away from its BSP: the mismatch the check must flag
        {"kind": "place", "ref": "usp-p-1204-2", "market_id": "1.2", "selection_id": 2, "price": None,
         "status": "SUCCESS", "bsp": 3.1, "price_matched": 2.9, "profit": 3.8},
        # a take-mode LIMIT: not a MOC back, not read
        {"kind": "win", "ref": "usp-w-1204-3", "market_id": "1.3", "selection_id": 3, "price": 4.0,
         "status": "SUCCESS", "bsp": 4.4, "price_matched": 4.0, "profit": -2.0},
        # skipped: no order, not read
        {"kind": "win", "ref": "usp-w-1204-4", "market_id": "1.4", "selection_id": 4, "price": None,
         "status": "SKIPPED: best back 40.0 over 30-1", "bsp": 45.0, "price_matched": None, "profit": None},
        # a MOC back with no BSP in the CSV: the stream review's BSP is used; above the cap after the decision
        {"kind": "win", "ref": "usp-w-1204-5", "market_id": "1.5", "selection_id": 5, "price": None,
         "status": "SUCCESS", "bsp": None, "price_matched": 34.0, "profit": -2.0},
        # a MOC back with no settled price (void)
        {"kind": "win", "ref": "usp-w-1204-6", "market_id": "1.6", "selection_id": 6, "price": None,
         "status": "SUCCESS", "bsp": 6.0, "price_matched": None, "profit": None},
    ])


def test_sp_verify_flags_a_mismatch_and_fails():
    r = sv.verify(_bets_fixture(), {("1.5", 5): 34.0})
    assert r["moc_backs"] == 4 and r["checked"] == 3 and r["at_bsp"] == 2 and r["pass"] is False
    assert [(m["ref"], m["diff"]) for m in r["mismatches"]] == [("usp-p-1204-2", -0.2)]
    assert r["no_settled_price"] == 1 and r["no_bsp"] == 0
    assert r["bsp_over_cap_after_decision"]["refs"] == ["usp-w-1204-5"]
    assert {x["ref"]: x["bsp_source"] for x in r["rows"]}["usp-w-1204-5"] == "stream review"


def test_sp_verify_passes_when_every_moc_fill_is_at_its_bsp():
    ok = _bets_fixture().drop(index=1)
    r = sv.verify(ok, {("1.5", 5): 34.0, ("1.1", 1): 5.2})
    assert r["pass"] is True and r["mismatches"] == [] and r["checked"] == r["at_bsp"] == 2
    assert r["bsp_csv_vs_stream_disagree"] == []
    # nothing to check is not a pass
    assert sv.verify(pd.DataFrame())["pass"] is False
    # the CSV's BSP and the stream's disagreeing is reported
    r2 = sv.verify(ok, {("1.1", 1): 5.5})
    assert [x["ref"] for x in r2["bsp_csv_vs_stream_disagree"]] == ["usp-w-1204-1"]


def test_sp_verify_reads_s3_and_writes_its_report(tmp_path, capsys, monkeypatch):
    store = Store(root=tmp_path)
    buf = io.StringIO()
    _bets_fixture().drop(index=1).to_csv(buf, index=False)
    store.put("us/bets/2026-12-04_bets_bsp.csv", buf.getvalue().encode())
    store.put_parquet("us/review/2026-12-04_runners.parquet",
                      pd.DataFrame({"market_id": ["1.5"], "selection_id": [5], "bsp": [34.0]}))
    monkeypatch.setattr("sources.common.Store", lambda: store)
    rc = sv.main(["--days", "2026-12-04,2026-12-05"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["pass"] is True and out["checked"] == 2
    assert out["sources"]["2026-12-05"]["bets_bsp"].startswith("no data found")
    assert json.loads(store.get("us/execution/sp_verify_2026-12-04_2026-12-05.json"))["pass"] is True


def _cleared_fixture():
    """FIXTURE settled bets (profit before commission) and the same markets grouped, at a 5% rate on market net."""
    bets = pd.DataFrame([
        {"market_id": "1.1", "customerOrderRef": "usp-w-1204-1", "profit": 8.0},
        {"market_id": "1.1", "customerOrderRef": "usp-p-1204-2", "profit": -2.0},    # nets off: 6.00 net
        {"market_id": "1.2", "customerOrderRef": "usp-w-1204-3", "profit": 40.0},    # 40.00 net
        {"market_id": "1.3", "customerOrderRef": "usp-w-1204-4", "profit": -2.0},    # lost: not charged
        {"market_id": "1.4", "customerOrderRef": "usp-w-1204-5", "profit": 10.0},    # mixed: left out
        {"market_id": "1.4", "customerOrderRef": "ash-123", "profit": -1.0},
    ])
    markets = pd.DataFrame([
        {"market_id": "1.1", "profit": 5.70, "commission": 0.30},
        {"market_id": "1.2", "profit": 38.0, "commission": 2.00},
        {"market_id": "1.3", "profit": -2.0, "commission": 0.0},
        {"market_id": "1.4", "profit": 8.55, "commission": 0.45},
    ])
    return bets, markets


def test_commission_inferred_on_market_net_within_a_tenth_of_a_point():
    bets, markets = _cleared_fixture()
    r = cc.infer(bets, markets)
    assert r["our_bets"] == 5 and r["markets_mixed_left_out"] == 1 and r["markets_read"] == 3
    assert r["markets_charged"] == 2 and r["markets_won_not_charged"] == 0
    assert r["consistent"] and r["pass"] and r["pooled_rate"] == 0.05
    lo, hi = r["interval"]
    assert lo <= 0.05 <= hi and hi - lo <= cc.WIDTH_PP
    # the working rate is the confirmed 2% (10 Dec 2026), so this 5% FIXTURE account is not at it
    assert r["working_rate"] == cc.config.COMMISSION_US == 0.02 and r["working_rate_inside_interval"] is False
    assert r["greyhound_check_readings"]["markets"] == 3


def test_commission_at_two_rates_is_not_one_rate():
    bets, markets = _cleared_fixture()
    markets.loc[markets.market_id == "1.2", "commission"] = 0.80     # 2% on the second market: two rates
    r = cc.infer(bets, markets)
    assert r["consistent"] is False and r["pass"] is False and r["rate"] is None and len(r["outliers"]) == 2
    # one small market alone cannot pin the rate to 0.1 pp (commission is paid in pence)
    one = cc.infer(bets[bets.market_id == "1.1"], markets[markets.market_id == "1.1"])
    assert one["consistent"] and one["pass"] is False and one["interval_width_pp"] > 0.1
    # nothing charged: no data found, not a pass
    none = cc.infer(bets[bets.market_id == "1.3"], markets[markets.market_id == "1.3"])
    assert none["pass"] is False and none["note"].startswith("no data found")


def test_the_commission_check_never_places_an_order():
    src = (ROOT / "us" / "commission_check_us.py").read_text()
    code = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))
    tree = ast.parse(code)
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not calls & {"_place", "_call", "_api_call", "back", "lay", "lay_at_bsp", "cancel"}
    assert not {s for s in strings if s in ("placeOrders", "cancelOrders", "replaceOrders", "updateOrders")}
    assert "LiveExchange" not in code and "BetfairData" in code
    # sp_verify reads S3 only: no Betfair client at all
    sv_src = (ROOT / "us" / "sp_verify.py").read_text()
    assert "BetfairData" not in sv_src and "betfair_client" not in sv_src and "placeOrders" not in sv_src


def test_the_execution_check_workflow_runs_only_by_hand_and_reads_betfair_only_when_asked():
    import yaml
    text = (ROOT / ".github" / "workflows" / "us-execution-check.yml").read_text()
    wf = yaml.safe_load(text)
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch"} and "cron" not in text
    assert on["workflow_dispatch"]["inputs"]["commission"]["default"] == "no"
    jobs = wf["jobs"]
    assert jobs["commission"]["if"] == "inputs.commission == 'yes'" and "if" not in jobs["verify"]
    verify = str(jobs["verify"]["steps"])
    assert "us.sp_verify" in verify and "BETFAIR" not in verify and "commission_check_us" not in verify
    assert "us.commission_check_us" in str(jobs["commission"]["steps"])
    assert "LIVE_APP_KEY" not in text and "us.bettor" not in text


def test_ledger_markets_survives_an_empty_bets_file():
    """6 Dec 2026 had no bets, so its <day>_bets_bsp.csv is empty: the commission read must count it as no markets."""
    from datetime import date
    from us import commission_check_us as C

    class Store:
        def get(self, key):
            return b"" if key.endswith(".jsonl") else b"\n"

    assert C.ledger_markets(Store(), date(2026, 12, 6)) == set()

    class Store2:
        def get(self, key):
            return b"" if key.endswith(".jsonl") else b"market_id,x\n1.234,5\n"

    assert C.ledger_markets(Store2(), date(2026, 12, 7)) == {"1.234"}

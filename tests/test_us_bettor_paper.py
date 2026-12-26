"""The US picks bettor on paper from 27 Dec 2026 (the owner, 26 Dec 2026: "fix all the findings and implement
recommendations"; it was losing): us-stream.yml bets nothing real whatever the repository variable US_LIVE says, still
records and settles, and the paper bets stay out of the live record.

FIXTURES ONLY: every market, pick, price, settled bet and profit here is hand-built for the code. No figure is data.
Not in us-stream.yml's own test step: what stops that step stops the night's recording."""
import csv
import io
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

import betfair_recorder
import sources.common
import trading.exchange as tx
from desk import registry
from tests.test_us_bettor import CAT, RUNNERS
from us import bettor as b

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "us-stream.yml"


def _step() -> dict:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["record"]["steps"]
    return next(s for s in steps if s.get("name") == "Record (read-only)")


def test_the_night_job_bets_on_paper_with_us_live_yes_and_records_and_settles_as_before(tmp_path):
    """The step's own script, run with a python that only writes down how it was called."""
    said = {"vars.US_LIVE": "yes", "inputs.until || '04:45'": "04:45"}                  # the variable as it is today
    env = {k: re.sub(r"\$\{\{ (.*?) \}\}", lambda m: said.get(m[1], "fixture"), str(v)) for k, v in _step()["env"].items()}
    calls = tmp_path / "calls"
    stub = tmp_path / "bin" / "python"
    stub.parent.mkdir()
    stub.write_text(f'#!/bin/bash\necho "$US_LIVE|$*" >> "{calls}"\n')
    stub.chmod(0o755)
    r = subprocess.run(["bash", "-e", "-c", _step()["run"]], capture_output=True, text=True, timeout=60,
                       env={"PATH": f"{stub.parent}:{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path), **env})
    assert r.returncode == 0, r.stderr
    got = [ln.split("|", 1) for ln in calls.read_text().splitlines()]
    bettor = [c for _, c in got if c.startswith("-m us.bettor")]
    assert not any("--live" in c for _, c in got) and {live for live, _ in got} == {"no"}          # the two locks
    assert re.fullmatch(r"-m us\.bettor --settle --date \d{4}-\d{2}-\d{2}", bettor[0])               # yesterday first
    assert re.fullmatch(r"-m us\.bettor --settle --if-unsettled --date \d{4}-\d{2}-\d{2}", bettor[1]) and bettor[1][-10:] < bettor[0][-10:]
    assert bettor[2:] == ["-m us.bettor --trade --until 04:45"]
    rest = sorted(re.sub(r"\d{4}-\d{2}-\d{2}", "DAY", c) for _, c in got if not c.startswith("-m us.bettor"))
    assert rest == ["-m us.stream_record --check-status --date DAY --until 04:45", "-m us.stream_record --until 04:45"]


def test_the_registration_says_it_is_on_paper_and_the_workflow_agrees():
    s = next(x for x in registry.load()[0] if x.id == "horse-us-picks")
    p = s.raw["on_paper"]
    assert (p["from"], p["by"], p["on"]) == ("2026-12-27", "owner", "2026-12-26") and p["reason"] and p["way_back"]
    assert "--live" not in s.entry_point.split("(")[0] and "--trade --live" not in WORKFLOW.read_text()
    assert s.order_ref_prefix == b.REF_PREFIX                # its last real bets settle under it (desk/warden.py)


# --- main(), with Betfair and S3 replaced ----------------------------------------------------------------------------

class Store:
    d: dict = {}

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        self.d[k] = v


class Data:
    """Betfair read-only, as trading.exchange.BetfairData gives it to the bettor."""
    settled: list = []
    bsp = None

    def __init__(self, source=None):
        pass

    def login(self):
        pass

    def cleared(self, mids):
        return [c for c in self.settled if c["marketId"] in mids]

    def books(self, mids, with_sp=False):
        return {m: tx.Book(m, "OPEN", False, 100.0, {7: tx.Quote(selection_id=7, back=[(4.0, 10.0)], bsp=self.bsp)})
                for m in mids}


@pytest.fixture
def night(monkeypatch, capsys):
    """us.bettor.main on fixtures; a real exchange cannot be built. Returns run(*args) -> what it printed."""
    def no_live(*a, **k):
        raise AssertionError("a live exchange was built")
    monkeypatch.setattr(Store, "d", {})
    monkeypatch.setattr(sources.common, "Store", Store)
    monkeypatch.setattr(tx, "BetfairData", Data)
    monkeypatch.setattr(tx, "LiveExchange", no_live)
    monkeypatch.setattr(b, "stream_markets", lambda day: {"1.10"})
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    for k in ("US_LIVE", "US_ORDER_MODE", "US_BETTOR_HARDEN"):
        monkeypatch.delenv(k, raising=False)

    def run(*args):
        assert b.main(list(args)) == 0
        out = capsys.readouterr().out
        return json.loads(out[out.index("{"):])
    return run


def _rows(key):
    return list(csv.DictReader(io.StringIO(Store.d[key].decode())))


def test_last_nights_real_bets_are_settled_by_the_paper_job(night, monkeypatch):
    monkeypatch.setenv("US_LIVE", "no")                       # as us-stream.yml sets it
    ref = "usp-w-1226-7"
    Store.d["us/bets/2026-12-26.jsonl"] = (json.dumps({"kind": "win", "ref": ref, "market_id": "1.10", "selection_id": 7,
        "live": True, "stake": 2.0, "price": 4.0, "status": "SUCCESS", "order_mode": "take", "decision_bb_price": 4.0}) + "\n").encode()
    monkeypatch.setattr(Data, "bsp", 4.4)
    monkeypatch.setattr(Data, "settled", [{"marketId": "1.10", "selectionId": 7, "customerOrderRef": ref, "priceMatched": 4.0, "profit": 6.0},
                                          {"marketId": "1.10", "selectionId": 8, "customerOrderRef": "ash-1", "profit": -9.0}])
    out = night("--settle", "--date", "2026-12-26")
    assert (out["bets_logged"], out["settled"], out["profit_gbp"], out["by_kind"]["win"]) == (1, 1, 6.0, 6.0)
    assert json.loads(Store.d["us/bets/2026-12-26_settled.json"])["cleared"][0]["customerOrderRef"] == ref
    assert [(r["ref"], r["bsp"], r["profit"]) for r in _rows("us/bets/2026-12-26_bets_bsp.csv")] == [(ref, "4.4", "6.0")]
    was = dict(Store.d)                                       # the night after: settled already, so a poorer second read is not taken
    monkeypatch.setattr(Data, "settled", [])
    assert b.main(["--settle", "--if-unsettled", "--date", "2026-12-26"]) == 0 and Store.d == was


@pytest.mark.parametrize("args,var", [((), "yes"), (("--live",), "no")])            # either lock alone holds it
def test_a_paper_night_writes_only_paper_files_and_settles_apart_from_the_live_record(night, monkeypatch, args, var):
    now = datetime.now(timezone.utc)
    day, off = f"{now:%Y-%m-%d}", (now + timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    monkeypatch.setenv("US_LIVE", var)
    monkeypatch.setattr(betfair_recorder, "read_catalogue", lambda *a, **k: [{**m, "marketStartTime": off, "runners": RUNNERS} for m in CAT])
    monkeypatch.setattr(betfair_recorder, "census", lambda *a, **k: {})
    Store.d[f"us/picks/{day}.csv"] = b"track,race,program,horse,lines\nPRX,3,5,Fixture Ho,entry1\n"
    out = night("--trade", *args)
    assert out["live"] is False and out["bets"] == 2 and out["halted"] == ""
    assert sorted(k for k in Store.d if k.startswith("us/bets/")) == [f"us/bets/{day}_paper.jsonl", f"us/bets/{day}_paper_unbet.json"]
    lines = [json.loads(x) for x in Store.d[f"us/bets/{day}_paper.jsonl"].decode().splitlines()]
    assert [(x["status"], x["live"]) for x in lines] == [("PAPER", False)] * 2
    # the settle of the day after: no real bet, nothing in the live record; the paper bets beside their BSP, marked paper
    monkeypatch.setattr(Data, "bsp", 4.4)
    out = night("--settle", "--date", day)
    assert (out["bets_logged"], out["settled"], out["profit_gbp"]) == (0, 0, 0)
    assert f"us/bets/{day}.jsonl" not in Store.d and _rows(f"us/bets/{day}_bets_bsp.csv") == []
    rows = _rows(f"us/bets/{day}_decisions_bsp.csv")
    assert [(r["ledger"], r["bsp"], r["take_observed"], r["profit"]) for r in rows] == [("paper", "4.4", "True", "")] * 2

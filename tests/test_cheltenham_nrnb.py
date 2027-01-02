"""sources/cheltenham_nrnb.py. Hand-made payloads in the API's shape: they test the mechanics only."""
from datetime import date

import pandas as pd
import pytest
import yaml
from pathlib import Path

import sources.cheltenham_nrnb as cn
from sources.common import Store

BOOKS = {"B3": {"bookmakerName": "bet365"}, "SK": {"bookmakerName": "Skybet"}, "BF": {"bookmakerName": "Betfair"}}


class FakeParse:
    spent, remaining = 0, 900

    def __init__(self, empty=()):
        self.empty = empty

    def call(self, source, endpoint, params=None, tries=3):
        if endpoint == "search_events":
            data = {"results": [
                {"market_map": "cheltenham-festival/arkle/winner", "start_time": "20270316T140000Z"},
                {"market_map": "cheltenham-festival/arkle/winner", "start_time": "20280316T140000Z"},
                {"market_map": "football/x-v-cheltenham/winner", "start_time": "20270316T140000Z"}]}
        elif params["market_slug"] in self.empty:
            data = {"runners": []}
        else:
            data = {"runners": [{"name": "A", "odds": {"B3": "4", "SK": "7/2", "BF": "401/ 100"}}], "bookmakers": BOOKS}
        return {"status_code": 200, "credits": 1, "body": {"status": "success", "data": data}}


def terms(rows):
    return pd.DataFrame(rows, columns=["firm", "from_date_uk", "races", "terms", "source_url", "checked_utc"])


def test_mondays_until_late_january_then_daily_to_the_last_day():
    assert cn.due(date(2027, 1, 4)) and not cn.due(date(2027, 1, 5))
    assert cn.due(date(2027, 1, 26)) and cn.due(date(2027, 3, 19)) and not cn.due(date(2027, 3, 22))


def test_every_race_is_read_new_ones_added_and_an_empty_page_reported(tmp_path):
    gone = "cheltenham-festival/hunters-chase/winner"
    out = cn.log_prices(Store(tmp_path), FakeParse(empty=(gone,)))
    assert out["races"] == len(cn.RACES) + 1 and out["new_races"] == ["cheltenham-festival/arkle/winner"]
    assert out["no_prices"] == {gone: 200} and out["priced"] == len(cn.RACES)


def test_a_price_is_nrnb_only_from_the_firms_sourced_day_and_races(tmp_path):
    store = Store(tmp_path)
    cn.log_prices(store, FakeParse())
    today = cn._now().astimezone(cn.UK).date().isoformat()
    t = cn.table(store, terms([["bet365", today, "champion-hurdle|arkle", "", "u", ""], ["Skybet", "2099-01-01", "all", "", "u", ""]]))
    b = t[t["firm"] == "bet365"].set_index("race")["terms"]
    assert b["champion-hurdle"] == "nrnb" and b["arkle"] == "nrnb" and b["mares-chase"] == "unknown"
    assert set(t[t["firm"] == "Skybet"]["terms"]) == {"unknown"} and set(t[t["code"] == "BF"]["terms"]) == {"all-in"}
    assert set(t[t["firm"] == "bet365"]["price"]) == {5.0} and t["betfair_shown"].round(2).eq(5.01).all()


def test_terms_need_a_source_and_the_committed_file_reads(tmp_path):
    f = tmp_path / "t.csv"
    terms([["bet365", "2027-01-30", "all", "", None, ""]]).to_csv(f, index=False)
    with pytest.raises(ValueError):
        cn.read_terms(f)
    cn.read_terms()


def test_the_job_fails_out_loud_and_cannot_reach_betfair():
    text = (Path(cn.__file__).parents[1] / ".github" / "workflows" / "cheltenham-nrnb.yml").read_text()
    wf = yaml.safe_load(text)
    assert "BETFAIR" not in text and "set -o pipefail" in text
    assert wf["jobs"]["log"]["runs-on"] == "ubuntu-latest"


def test_a_straight_back_wins_loses_or_is_void():
    from research.antepost.straight_back import back_price, laid, straight
    assert straight([5, 5, 5], ["WINNER", "LOSER", "REMOVED"]).round(4).tolist() == [3.92, -1.0, 0.0]
    assert laid([6, 6, 6], ["ran", "lost", "void"], [3, float("nan"), float("nan")]).round(4).tolist() == [0.98, -1.0, 0.0]
    assert back_price([2.0, 8.0, 100.0]).round(3).tolist() == [2.0, 7.784, 80.0]

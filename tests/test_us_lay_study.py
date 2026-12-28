"""us/lay_study.py on a hand-built table (test fixture, not market data)."""
import pandas as pd

from us.lay_study import prepare, returns


def test_lay_returns_both_stakings():
    t = pd.DataFrame({"market_id": [1, 1], "selection_id": [1, 2], "meeting_date": ["2025-01-01"] * 2,
                      "track": ["X"] * 2, "bsp": [3.0, 5.0], "won": [1, 0], "harness": [False, False]})
    r = returns(prepare(t), 0.05).set_index("selection_id")
    assert r.loc[1, "stake"] == -2.0 and r.loc[1, "liab"] == -1.0
    assert abs(r.loc[2, "stake"] - 0.95) < 1e-9 and abs(r.loc[2, "liab"] - 0.95 / 4) < 1e-9
    assert list(r["bsp_rank"]) == [1, 2]


def test_the_thoroughbred_flag_filters_the_lay_study_and_keeps_the_registered_file(monkeypatch, capsys):
    """Fixture rows. With the flag the harness-marked track is gone before the cells are cut, and the report goes to
    its own key: sources/us/lay_study.json is the registered read's (us-lay-bsp-1204)."""
    import json

    from us import breed, lay_study
    t = pd.DataFrame({"market_id": [1, 1, 2, 2], "selection_id": [1, 2, 1, 2], "meeting_date": ["2025-01-01"] * 4,
                      "track": ["X", "X", "X (Harness)", "X (Harness)"], "bsp": [3.0, 5.0, 2.0, 2.0], "won": [1, 0, 1, 0]})
    put = {}

    class Store:
        def get_parquet(self, key):
            return t

        def where(self, key):
            return key

        def put(self, key, data):
            put[key] = json.loads(data)
    monkeypatch.setattr("sources.common.Store", Store)
    monkeypatch.setattr(breed, "load_canon", lambda path=None: {})
    monkeypatch.setattr(breed, "load_distance_bands", lambda path=None: [])
    assert lay_study.main(["--thoroughbred-only"]) == 0
    assert list(put) == ["us/lay_study_tb.json"] and put["us/lay_study_tb.json"]["rows"]["all"] == 2
    assert put["us/lay_study_tb.json"]["thoroughbred_only"]["dropped"][breed.R_HARNESS] == 2
    put.clear()
    assert lay_study.main([]) == 0
    assert list(put) == ["us/lay_study.json"] and put["us/lay_study.json"]["rows"]["all"] == 4
    assert "thoroughbred_only" not in put["us/lay_study.json"]

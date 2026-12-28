"""research/surface.py: the surface comes from the race, never from the course alone (synthetic rows, unit test)."""
import pandas as pd

from research import surface as sf


def test_mixed_courses_by_race():
    df = pd.DataFrame({
        "track": ["Southwell", "Southwell", "Southwell (AW)", "Kempton", "Kempton", "Lingfield", "Lingfield",
                  "Newcastle", "Wolverhampton", "Southwell", "Navan"],
        "race_type": ["Handicap Hurdle", "Handicap", "Handicap", "Novices Chase", "Maiden", "Handicap", "Handicap",
                      "NH Flat", "Handicap", "Handicap", "Maiden"],
        "surface_type": ["", "", "", "", "", "Turf", "Polytrack", "", "", "", ""],
        "going_description": ["Soft", "Standard", "", "Good", "", "Good to Firm", "Standard", "Heavy", "", "", ""],
    })
    assert sf.classify(df).tolist() == ["jumps", "aw", "aw", "jumps", "aw", "turf_flat", "aw", "jumps", "aw",
                                        "unknown", "unknown"]


def test_ledger_join_and_fallback():
    results = pd.DataFrame({"race_date": ["2026-12-13", "2026-12-13"], "track": ["Southwell", "Southwell"],
                            "race_time": ["11:55", "12:25"], "race_type": ["Handicap Hurdle", "Novices Chase"],
                            "surface_type": ["", ""], "going_description": ["Soft", "Soft"]})
    races = sf.race_table(results)
    ledger = pd.DataFrame({"venue": ["Southwell", "Southwell", "Kempton", "Wincanton"],
                           "off": ["2026-12-13T11:55:00Z", "2026-12-13T12:25:00Z", "2026-12-14T17:30:00Z",
                                   "2026-12-14T13:00:00Z"],
                           "market_id": ["1.1", "1.2", "1.3", "1.4"]})
    preds = pd.DataFrame({"venue": ["Kempton", "Kempton", "Wincanton"], "race_time": ["5:30", "5:30", "1:00"],
                          "aw_factor": [1.07, 0.98, 1.0]})
    assert sf.ledger_surface(ledger, races, preds).tolist() == ["jumps", "jumps", "aw", "not_aw"]
    assert sf.ledger_surface(ledger, races).tolist() == ["jumps", "jumps", "unknown", "unknown"]


def test_hhmm():
    assert [sf.hhmm(v) for v in ("1:35", "13:35", "13:35:00", "2026-12-01 13:35:00", "1.35")] == ["1:35"] * 5


def test_frame_surface_reads_the_db(tmp_path):
    import sqlite3
    db = tmp_path / "r.db"
    con = sqlite3.connect(db)
    pd.DataFrame({"race_date": ["2026-12-13", "2026-12-14"], "track": ["Southwell", "Southwell"],
                  "race_time": ["12:25", "1:00"], "race_type": ["Handicap Hurdle", "Handicap"],
                  "surface_type": ["", ""], "going_description": ["Soft", "Standard"]}).to_sql("race_results", con)
    con.close()
    f = pd.DataFrame({"day": ["2026-12-13", "2026-12-14", "2026-12-14"], "venue": ["Southwell"] * 3,
                      "off": ["2026-12-13T12:25:00Z", "2026-12-14T13:00:00Z", "2026-12-14T15:00:00Z"]})
    assert sf.frame_surface(f, db=str(db)).tolist() == ["jumps", "aw", "unknown"]

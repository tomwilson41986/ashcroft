"""betfair_prices.fill_results_bsp: fills a missing results BSP from the matched WIN row, never overwrites one
(synthetic rows, unit test)."""
import sqlite3

import betfair_prices as bp


def test_fill_only_missing(tmp_path):
    db = str(tmp_path / "t.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE race_results (id INTEGER PRIMARY KEY, race_date TEXT, BFSP REAL)")
    con.executemany("INSERT INTO race_results VALUES (?, ?, ?)",
                    [(1, "2026-12-12", None), (2, "2026-12-12", 0), (3, "2026-12-12", 5.0), (4, "2026-12-12", 9.0),
                     (5, "2026-12-12", None)])
    con.commit()
    bp.ensure_table(con)
    con.executemany("INSERT INTO betfair_prices (market_type, race_date, bsp, race_results_id, menu_hint, horse_norm,"
                    " selection_id) VALUES (?, ?, ?, ?, 'x', 'h', ?)",
                    [("win", "2026-12-12", 4.2, 1, 1), ("win", "2026-12-12", 7.0, 2, 2), ("win", "2026-12-12", 5.02, 3, 3),
                     ("win", "2026-12-12", 10.0, 4, 4), ("place", "2026-12-12", 1.8, 5, 5)])
    con.commit()
    con.close()
    st = bp.fill_results_bsp(db, "2026-12-01", "2026-12-13")
    assert st == {"matched_win_rows": 4, "filled": 2, "already_had": 2, "differ_over_2pc": 1}
    got = dict(sqlite3.connect(db).execute("SELECT id, BFSP FROM race_results").fetchall())
    assert got == {1: 4.2, 2: 7.0, 3: 5.0, 4: 9.0, 5: None}

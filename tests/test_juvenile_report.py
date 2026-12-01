"""juvenile/report.py on hand-made rows: mechanics only, never scored."""

import numpy as np
import pandas as pd

from juvenile import report as rp
from research.strat100 import core


def _frame():
    rows = []
    # race 1: model top 'a' (pred 3.0) wins at BSP 4.0; 'b' loses; race 2: model top 'c' loses, 'd' (debut) wins
    for rk, name, pred, bsp, won, pos, runs, ipmin, mwap in [
            ("2.00", "a", 3.0, 4.0, 1, 1, 2, 1.5, 4.4), ("2.00", "b", 2.0, 2.5, 0, 2, 5, 2.4, 2.3),
            ("3.00", "c", 2.5, 3.0, 0, 3, 0, 2.9, 3.1), ("3.00", "d", 5.0, 6.0, 1, 1, 0, 1.2, 7.0)]:
        rows.append({"race_date": "2024-06-01", "race_time": rk, "track": "York", "horse_name": name,
                     "predicted_bfsp": pred, "bsp": bsp, "bf_bsp": bsp, "won": won, "placing_numerical": pos,
                     "career_runs": runs, "ipmin": ipmin, "morningwap": mwap, "ppwap": mwap,
                     "race_name": "Maiden Stakes", "race_type": "", "major": "", "race_class": "5",
                     "sale_status": "sold"})
    return rp.enrich(pd.DataFrame(rows))


def test_ranks_and_market_chance():
    p = _frame()
    assert list(p["model_rank"]) == [2, 1, 1, 2]
    assert np.isclose(p.loc[p["race_time"] == "2.00", "p_mkt"].sum(), 1.0)


def test_metrics_level_and_to_win_returns():
    p = _frame()
    m = rp.metrics(p[p["horse_name"] == "a"])
    assert m["win_pct"] == 100.0
    assert m["level_roi_pct"] == round(100 * 3.0 * 0.98, 2)               # 3 points of profit, 2% commission
    assert m["towin_roi_pct"] == round(100 * 100 * 0.98 / (100 / 3.0), 2)  # stake 33.33 to win 100


def test_lay_fills_only_a_full_tick_under_the_target():
    p = _frame()
    # 'a' backed at BSP 4.0, lay 50% under at 2.0: ipmin 1.5 is well under -> filled, greened
    b = rp.bets_for(p, p["horse_name"] == "a", "bsp", "level", ("pct", 0.50))
    assert b["filled"].iloc[0] == 1 and b["exit"].iloc[0] == "inplay" and b["exit_price"].iloc[0] == 2.0
    s = core.settle(core.check_bets(b.drop(columns=["filled"])))
    assert np.isclose(s["pnl"].iloc[0], 10 * (4.0 / 2.0 - 1))                # green: s (p / x - 1)
    # 'b' at 2.5, lay 20% under at 2.0: ipmin 2.4 never reached -> held to the result (lost)
    b = rp.bets_for(p, p["horse_name"] == "b", "bsp", "level", ("pct", 0.20))
    assert b["filled"].iloc[0] == 0 and b["exit"].iloc[0] == "result"
    assert np.isclose(core.settle(core.check_bets(b.drop(columns=["filled"])))["pnl"].iloc[0], -10)
    # a target touched exactly is not a fill (K8 wants a full tick under)
    q = p.copy(); q.loc[q["horse_name"] == "a", "ipmin"] = 2.0
    assert rp.bets_for(q, q["horse_name"] == "a", "bsp", "level", ("pct", 0.50))["filled"].iloc[0] == 0


def test_unfilled_pre_off_back_can_close_at_the_bsp():
    p = _frame()
    b = rp.bets_for(p, p["horse_name"] == "b", "morning", "level", ("pct", 0.20), unfilled="bsp")
    assert b["exit"].iloc[0] == "bsp" and b["exit_price"].iloc[0] == 2.5


def test_to_win_stakes_and_value_selection():
    p = _frame()
    b = rp.bets_for(p, "value:0.10", "bsp", "towin")                       # bsp >= 1.1 x pred: a, b, c, d all
    assert set(b["selection"]) == {"a", "b", "c", "d"}
    assert np.allclose(b["stake"], 100 / (b["entry_price"] - 1))


def test_tables_and_the_whole_grid_run():
    p = _frame()
    t = rp.tables(p)
    assert [r["group"] for r in t["by_model_rank"]] == ["1", "2"]
    assert t["by_runs"][0]["group"] == "debut" and t["by_runs"][0]["runners"] == 2
    rows = rp.score_all(p, draws=50)
    assert len(rows) == len(rp.grid()) and all("dsr" in r for r in rows)
    assert len({r["strategy"] for r in rows}) == len(rows)                # every strategy named apart


def test_the_arm_csv_names_the_sp_bfsp():
    raw = _frame().drop(columns=["bsp", "race_key", "day", "model_rank", "market_rank", "p_mkt"])
    p = rp.enrich(raw.rename(columns={"bf_bsp": "bf_bsp"}).assign(bfsp=[4.0, 2.5, 3.0, 6.0]))
    assert list(p["bsp"]) == [4.0, 2.5, 3.0, 6.0] and list(p["model_rank"]) == [2, 1, 1, 2]


def test_the_command_runs_on_the_arm_csv_columns(tmp_path):
    """The arm CSV as evaluate_oos.py writes it (out_cols) and a small database: main() end to end."""
    import json
    import sqlite3
    cols = ["race_date", "race_time", "track", "horse_name", "predicted_bfsp", "bfsp", "overlay_pct",
            "predicted_win_prob_norm", "placing_numerical", "won", "fold_idx", "predicted_bfsp_raw", "race_type",
            "race_code", "surface_type", "going_description", "dist_furlongs", "number_of_runners", "race_class"]
    rows = [["2024-06-01", "2.00", "York", n, pr, sp, 0, q, pos, w, 1, pr, "Maiden", "F", "Turf", "Good", 6, 2, "5"]
            for n, pr, sp, q, pos, w in [("a", 3.0, 4.0, 0.4, 1, 1), ("b", 2.0, 2.5, 0.6, 2, 0)]]
    csv = tmp_path / "juv_A3.csv"
    pd.DataFrame(rows, columns=cols).to_csv(csv, index=False)
    db = tmp_path / "r.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE race_results (id INTEGER PRIMARY KEY, race_date TEXT, race_time TEXT, track TEXT,"
                " horse_name TEXT, career_runs INTEGER, race_name TEXT, race_type TEXT, major TEXT, race_class TEXT)")
    con.execute("CREATE TABLE betfair_prices (race_results_id INTEGER, market_type TEXT, race_date TEXT, bsp REAL,"
                " ppwap REAL, morningwap REAL, ipmin REAL, morning_vol REAL, pp_vol REAL, ip_vol REAL)")
    con.executemany("INSERT INTO race_results VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(1, "2024-06-01", "2.00", "York", "a", 0, "EBF Maiden Stakes", "Maiden", "", "5"),
                     (2, "2024-06-01", "2.00", "York", "b", 3, "EBF Maiden Stakes", "Maiden", "", "5")])
    con.executemany("INSERT INTO betfair_prices VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(1, "win", "2024-06-01", 4.0, 4.2, 4.5, 1.6, 100, 500, 300),
                     (2, "win", "2024-06-01", 2.5, 2.4, 2.3, 2.4, 100, 500, 50)])
    con.commit(); con.close()
    out = tmp_path / "rep"
    assert rp.main(["--arm-csv", str(csv), "--db", str(db), "--runner-lots", str(tmp_path / "none.parquet"),
                    "--out", str(out)]) == 0
    r = json.loads((tmp_path / "rep.json").read_text())
    assert r["rows"] == 2 and r["with_ipmin"] == 2
    assert r["tables"]["by_runs"][0]["group"] == "debut"
    assert r["tables"]["debut_by_race_kind"][0]["group"] == "maiden"
    assert "inplay_check" in r and r["inplay_check"]["ipmin_null_pct"] == 0.0


def test_no_variant_closes_pre_off_on_an_in_play_outcome():
    """An unfilled in-play lay runs to the result; closing it at the BSP would need to know before the off that the
    lay will not fill (the look-ahead found on attempt 2)."""
    for s in rp.grid():
        if s["exit"] is not None and s["exit"][0] != "bsp":
            assert s["unfilled"] == "result"
    assert not any("else-bsp" in rp.name_of(s) for s in rp.grid())


def test_the_in_play_check_reads_winner_fills():
    p = _frame()
    c = rp.inplay_check(p)
    assert c["fill_at_bsp_entry"]["pct0.5"]["winners_pct"] == 100.0       # winners a (1.5 vs 2.0) and d (1.2 vs 3.0)
    q = p.copy(); q.loc[q["horse_name"] == "d", "ipmin"] = np.nan          # a winner with no in-play low
    assert rp.inplay_check(q)["supports_back_to_lay"] is False


def test_a_target_at_the_ladder_foot_does_not_fail_the_data_check():
    p = _frame()
    p.loc[p["horse_name"] == "a", ["bsp", "bf_bsp", "ipmin"]] = [1.4, 1.4, 1.01]   # 65% under 1.4 is the floor
    c = rp.inplay_check(p)
    assert c["fill_at_bsp_entry"]["pct0.65"]["unfillable_pct"] > 0
    assert c["supports_back_to_lay"] is True

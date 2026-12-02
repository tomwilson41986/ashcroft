"""The 2yo model's sale-lot matching and calendar (juvenile/). Hand-made rows: mechanics only, never scored."""

import pandas as pd

from juvenile.calendar import availability, rule_for
from juvenile.match import match
from juvenile.sources.sale_lots import dam_key


def _lots(rows):
    cols = ["dam_key", "year", "sale", "type", "lot", "sire", "sex", "foaled", "vendor", "buyer", "status",
            "price", "currency", "price_gbp", "read_at"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows], columns=cols)


def _runner(dam, sire, date, age=2):
    return {"horse_name": "X", "dam": dam, "stallion": sire, "race_date": date, "horse_age": age}


def test_dam_key_matches_the_store():
    assert dam_key("Million Spirits (IRE)") == "MILLION SPIRITS"
    assert dam_key("Zoë's Dream") == "ZOES DREAM"


def test_calendar_longest_pattern_and_conservative_month():
    assert rule_for("Goffs Orby Book 2").pattern == "goffs orby book 2"
    assert rule_for("Goffs Orby").pattern == "goffs orby"
    a = availability(pd.DataFrame({"sale": ["Tattersalls Guineas Breeze-Up", "Unknown Sale"], "year": [2024, 2024]}))
    assert a.loc[0, "available_from"] == pd.Timestamp("2024-06-01")      # latest month (May) + 1
    assert a.loc[0, "sale_end"] == pd.Timestamp("2024-05-31")
    assert a.loc[1, "available_from"] == pd.Timestamp("2025-01-01")      # unknown sale: hidden until next year
    assert pd.isna(a.loc[1, "sale_end"])


def test_breeze_up_hidden_before_it_is_public_and_yearling_seen():
    lots = _lots([
        ("MUM", 2023, "Goffs Orby", "yearling", "1", "Sea The Stars", "colt", 2022, "V1", "B1", "sold", 1, "EUR", 100000, ""),
        ("MUM", 2024, "Tattersalls Craven Breeze-Up", "2yo", "2", "Sea The Stars", "colt", 2022, "V2", "B2", "sold", 1, "GNS", 200000, ""),
    ])
    runners = pd.DataFrame([_runner("Mum (IRE)", "Sea The Stars (IRE)", "2024-04-20"),
                            _runner("Mum (IRE)", "Sea The Stars (IRE)", "2024-05-02")])
    out, counts = match(runners, lots)
    first = out[out["row"] == 0]
    second = out[out["row"] == 1]
    assert list(first["type"]) == ["yearling"]                            # Craven not public until 1 May
    assert sorted(second["type"]) == ["2yo", "yearling"]
    assert counts["lot_rows_hidden_until_public"] == 1


def test_clashing_sires_are_dropped_unless_the_runner_sire_picks_one():
    lots = _lots([
        ("MUM", 2023, "Goffs Orby", "yearling", "1", "Frankel", "colt", 2022, "V", "B", "sold", 1, "EUR", 1, ""),
        ("MUM", 2023, "Goffs Orby", "yearling", "9", "Dubawi", "filly", 2022, "V", "B", "sold", 1, "EUR", 2, ""),
    ])
    runners = pd.DataFrame([_runner("Mum", "Frankel (GB)", "2024-06-01"), _runner("Mum", "", "2024-06-01"),
                            _runner("Mum", "Kingman", "2024-06-01")])
    out, counts = match(runners, lots)
    assert list(out.loc[out["row"] == 0, "sire"]) == ["Frankel"]
    assert 1 not in set(out["row"]) and 2 not in set(out["row"])
    assert counts["rows_ambiguous_dropped"] == 1                          # row 1 (no sire); row 2 matches none


def test_withdrawn_and_other_foals_ignored():
    lots = _lots([
        ("MUM", 2023, "Goffs Orby", "yearling", "1", "Frankel", "colt", 2022, "V", "", "withdrawn", None, "EUR", None, ""),
        ("MUM", 2022, "Goffs Orby", "yearling", "2", "Frankel", "colt", 2021, "V", "B", "sold", 1, "EUR", 5, ""),
    ])
    out, _ = match(pd.DataFrame([_runner("Mum", "Frankel", "2024-06-01")]), lots)
    assert out.empty


def test_juv_sales_values_on_a_known_horse(tmp_path, monkeypatch):
    import numpy as np
    from model.blocks import juv_sales
    lots = _lots([
        ("MUM", 2023, "Goffs Orby", "yearling", "1", "Frankel", "colt", 2022, "Tally-Ho Stud, Ireland", "B", "sold", 1, "EUR", 100000, ""),
        ("MUM", 2024, "Tattersalls Craven Breeze-Up", "2yo", "2", "Frankel", "colt", 2022, "Pinhook Co", "Buyer X", "sold", 1, "GNS", 200000, ""),
    ])
    p = tmp_path / "lots.csv"
    lots.to_csv(p, index=False)
    monkeypatch.setattr(juv_sales, "LOTS_PATH", str(p))
    juv_sales._lots.cache_clear()
    df = pd.DataFrame([{**_runner("Mum (IRE)", "Frankel (GB)", "2024-06-10"), "horse_name": "A", "race_time": "2.00",
                        "track": "York", "trainer": "T", "placing_numerical": 1, "number_of_runners": 2, "bfsp": 2.0,
                        "dist_furlongs": 6.0, "total_dst_bt": "0"},
                       {**_runner("Other", "Dubawi", "2024-06-10"), "horse_name": "B", "race_time": "2.00",
                        "track": "York", "trainer": "T", "placing_numerical": 2, "number_of_runners": 2, "bfsp": 2.0,
                        "dist_furlongs": 6.0, "total_dst_bt": "1"}])
    out = juv_sales.build(df)
    a, b = out.iloc[0], out.iloc[1]
    assert a["js_known"] == 1 and a["js_sold"] == 1 and a["js_stage"] == 2
    assert np.isclose(a["js_ln_price"], np.log(200000)) and np.isclose(a["js_pinhook"], np.log(2))
    assert a["js_days_since"] == 41                      # 30 April (Craven's month end) to 10 June
    assert a["js_n_offers"] == 2 and a["js_rna_last"] == 0
    assert np.isnan(b["js_known"])                       # no lot: unknown, not unsold
    juv_sales._lots.cache_clear()


def test_race_kinds_from_the_name():
    from juvenile.common import subtypes
    df = pd.DataFrame({"race_name": ["EBF Maiden Stakes", "Weatherbys Auction Novice Stakes", "Nursery Handicap",
                                     "Coventry Stakes (Group 2)", "Median Auction Maiden"],
                       "race_type": [""] * 5, "major": [""] * 5, "race_class": ["4", "5", "4", "1", "6"]})
    st = subtypes(df)
    assert list(st["maiden"]) == [1, 0, 0, 0, 1]
    assert list(st["auction"]) == [0, 1, 0, 0, 1]
    assert list(st["novice"]) == [0, 1, 0, 0, 0]
    assert list(st["nursery"]) == [0, 0, 1, 0, 0]
    assert list(st["stakes"]) == [0, 0, 0, 1, 0]


def test_two_year_old_races_are_whole_races():
    from juvenile.evaluate import two_year_old_races
    df = pd.DataFrame({"race_date": ["2024-06-01"] * 4, "track": ["York"] * 4, "race_time": ["2.00", "2.00", "3.00", "3.00"],
                       "horse_name": list("abcd"), "horse_age_num": [2, 2, 2, 3]})
    assert list(two_year_old_races(df)) == [True, True, False, False]


def test_the_wrapper_filters_rows_for_a1_and_predictions_for_a0(monkeypatch):
    import evaluate_oos
    from juvenile import evaluate as ev
    seen = {}

    def fake(df, cols, *a, **k):
        seen["rows"] = len(df)
        return df.assign(predicted_bfsp=1.0)

    monkeypatch.setattr(evaluate_oos, "walk_forward_predict", fake)
    df = pd.DataFrame({"race_date": ["2024-06-01"] * 4, "track": ["York"] * 4, "race_time": ["2.00", "2.00", "3.00", "3.00"],
                       "horse_name": list("abcd"), "horse_age_num": [2, 2, 2, 3]})
    out = ev.wrap("A1").walk_forward_predict(df, [])
    assert seen["rows"] == 2 and len(out) == 2
    monkeypatch.setattr(evaluate_oos, "walk_forward_predict", fake)
    out = ev.wrap("A0").walk_forward_predict(df, [])
    assert seen["rows"] == 4 and len(out) == 2


def test_the_match_command_runs_end_to_end(tmp_path):
    import json
    import sqlite3
    from juvenile import match as jm
    db = tmp_path / "r.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE race_results (race_date TEXT, race_time TEXT, track TEXT, horse_name TEXT, horse_age TEXT,"
                " dam TEXT, stallion TEXT, trainer TEXT)")
    con.executemany("INSERT INTO race_results VALUES (?,?,?,?,?,?,?,?)", [
        ("2024-06-01", "2.00", "York", "A (IRE)", "2", "Mum (IRE)", "Frankel (GB)", "T"),
        ("2024-06-01", "2.00", "York", "B", "2", "Other", "Dubawi", "T"),
        ("2024-06-01", "3.00", "York", "C", "4", "Mum", "Frankel", "T")])
    con.commit(); con.close()
    lots = _lots([("MUM", 2023, "Goffs Orby", "yearling", "1", "Frankel", "colt", 2022, "V", "B", "sold", 1, "EUR", 9, "")])
    lp = tmp_path / "lots.parquet"
    lots.to_parquet(lp)
    out, rep = tmp_path / "m.parquet", tmp_path / "cov.json"
    assert jm.main(["--db", str(db), "--lots", str(lp), "--out", str(out), "--report", str(rep)]) == 0
    r = json.loads(rep.read_text())
    assert r["runner_rows"] == 2 and r["rows_with_lot_before_race"] == 1
    m = pd.read_parquet(out)
    assert list(m["horse_name"]) == ["A (IRE)"] and list(m["race_time"]) == ["2.00"]


def test_a3_fits_on_every_race_and_keeps_2yo_predictions_with_the_blocks(monkeypatch):
    import sys
    import evaluate_oos
    from juvenile import evaluate as ev
    seen = {}

    def fake(df, cols, *a, **k):
        seen["rows"] = len(df)
        return df.assign(predicted_bfsp=1.0)

    monkeypatch.setattr(evaluate_oos, "walk_forward_predict", fake)
    df = pd.DataFrame({"race_date": ["2024-06-01"] * 4, "track": ["York"] * 4, "race_time": ["2.00", "2.00", "3.00", "3.00"],
                       "horse_name": list("abcd"), "horse_age_num": [2, 2, 2, 3]})
    out = ev.wrap("A3").walk_forward_predict(df, [])
    assert seen["rows"] == 4 and len(out) == 2
    monkeypatch.setattr(evaluate_oos, "main", lambda: seen.update(argv=list(sys.argv)))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    ev.main(["--arm", "A3", "--", "--output-csv", "x.csv"])
    assert "--blocks" in seen["argv"] and "juv_sales" in seen["argv"][seen["argv"].index("--blocks") + 1]


def test_merge_folds_refuses_a_missing_or_doubled_fold(tmp_path):
    import pytest
    from juvenile.merge_folds import merge
    plan = [{"fold": 0}, {"fold": 1}, {"fold": 2}]
    row = lambda h: {"race_date": "2024-06-01", "race_time": "2.00", "track": "York", "horse_name": h, "predicted_bfsp": 3.0}  # noqa: E731
    pd.DataFrame([row("a"), row("b")]).to_csv(tmp_path / "juv_A3_f0.csv", index=False)
    pd.DataFrame(columns=["race_date", "race_time", "track", "horse_name", "predicted_bfsp"]).to_csv(
        tmp_path / "juv_A3_f1.csv", index=False)                              # a winter fold: no 2yo races
    with pytest.raises(SystemExit):
        merge(plan, "A3", str(tmp_path))                                      # fold 2 missing
    pd.DataFrame([row("c")]).to_csv(tmp_path / "juv_A3_f2.csv", index=False)
    out, rep = merge(plan, "A3", str(tmp_path))
    assert rep["rows"] == 3 and rep["rows_by_fold"] == {0: 2, 1: 0, 2: 1}
    pd.DataFrame([row("a")]).to_csv(tmp_path / "juv_A3_f2.csv", index=False)
    with pytest.raises(SystemExit):
        merge(plan, "A3", str(tmp_path))                                      # 'a' twice


def test_list_folds_and_fold_pass_through_the_wrapper(monkeypatch):
    import sys
    import evaluate_oos
    from juvenile import evaluate as ev
    seen = {}
    monkeypatch.setattr(evaluate_oos, "main", lambda: seen.update(argv=list(sys.argv)))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    ev.main(["--arm", "A5", "--", "--fold", "3", "--recipe", "served", "--float32", "--list-folds", "p.json"])
    a = seen["argv"]
    assert a[a.index("--fold") + 1] == "3" and "--list-folds" in a and "served" in a and "--float32" in a
    blocks = a[a.index("--blocks") + 1].split(",")
    assert "juv_trainer_rating" in blocks and "juv_pedigree" not in blocks


def test_a6_is_a5_with_the_pedigree_block(monkeypatch):
    import sys
    import evaluate_oos
    from juvenile import evaluate as ev
    seen = {}
    monkeypatch.setattr(evaluate_oos, "main", lambda: seen.update(argv=list(sys.argv)))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(evaluate_oos, "walk_forward_predict", evaluate_oos.walk_forward_predict)
    ev.main(["--arm", "A6", "--", "--recipe", "quick"])
    a = seen["argv"]
    blocks = a[a.index("--blocks") + 1].split(",")
    assert blocks == list(ev.BLOCKS + ev.TRAINER_BLOCKS + ("juv_pedigree",))
    assert "A6" in ev.POOLED                                  # fitted on every race, 2yo predictions kept


def test_a7_is_a6_with_the_pedigree_rating():
    from juvenile import evaluate as ev
    assert ev.ARM_BLOCKS["A7"] == ev.ARM_BLOCKS["A6"] + ("juv_pedigree_rating",) and "A7" in ev.POOLED


def test_a9_is_a5_with_the_fee_and_value_blocks():
    from juvenile import evaluate as ev
    assert ev.ARM_BLOCKS["A9"] == ev.TRAINER_BLOCKS + ev.NEW_BLOCKS and "A9" in ev.POOLED


def test_a10_a11_are_a5_with_the_sale_and_vendor_blocks():
    from juvenile import evaluate as ev
    assert ev.ARM_BLOCKS["A10"] == ev.TRAINER_BLOCKS + ("juv_sale",)
    assert ev.ARM_BLOCKS["A11"] == ev.TRAINER_BLOCKS + ("juv_vendor",)
    assert {"A10", "A11"} <= set(ev.POOLED)


def test_a12_is_a5_with_the_vendor_rating_only():
    from juvenile import evaluate as ev
    assert ev.ARM_BLOCKS["A12"] == ev.TRAINER_BLOCKS + ("juv_vendor_rating",) and "A12" in ev.POOLED


def test_a13_is_a5_with_the_breeze_block():
    from juvenile import evaluate as ev
    assert ev.ARM_BLOCKS["A13"] == ev.TRAINER_BLOCKS + ("juv_breeze",) and "A13" in ev.POOLED


def test_a14_is_a5_with_the_sale_rating_only():
    from juvenile import evaluate as ev
    assert ev.ARM_BLOCKS["A14"] == ev.TRAINER_BLOCKS + ("juv_sale_rating",) and "A14" in ev.POOLED


def test_a15_is_a5_with_the_breeze_rating_only():
    from juvenile import evaluate as ev
    assert ev.ARM_BLOCKS["A15"] == ev.TRAINER_BLOCKS + ("juv_breeze_rating",) and "A15" in ev.POOLED

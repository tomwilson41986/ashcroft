"""juvenile/value.py: the yearling-value estimate never reads its own year's sales. Fabricated lots, mechanics only."""

import numpy as np
import pandas as pd

from juvenile import value as jv


def _lots(seed=3, n=900):
    rng = np.random.default_rng(seed)
    year = rng.integers(2016, 2024, n)
    sire = rng.integers(0, 12, n)
    dam = rng.integers(0, 150, n)
    price = np.exp(9 + 0.25 * sire + rng.normal(0, 0.5, n))
    return pd.DataFrame({"dam_key": [f"D{d}" for d in dam], "year": year, "sale": "Goffs Orby", "type": "yearling",
                         "lot": np.arange(n).astype(str), "sire": [f"S{s}" for s in sire], "sex": "colt",
                         "foaled": year - 1, "vendor": "V", "buyer": "B", "status": "sold", "price": price,
                         "currency": "EUR", "price_gbp": price, "read_at": ""})


def test_a_runner_s_estimate_ignores_its_own_and_later_sale_years(monkeypatch):
    monkeypatch.setattr(jv, "MIN_TRAIN", 50)
    lots = _lots()
    q = pd.DataFrame({"dam_key": ["D1", "D2"], "sire_key": ["S3", "S9"], "foaled": [2020, 2020], "colt": [1.0, 1.0]})
    a, reading = jv.fit_predict(jv.yearling_sales(lots), q, None)
    later = lots.copy()
    later.loc[later["year"] >= 2021, "price_gbp"] *= 50                    # the runner's yearling year and after
    b, _ = jv.fit_predict(jv.yearling_sales(later), q, None)
    assert np.allclose(a["est_ln_value"], b["est_ln_value"])
    assert any(r.get("sale_year") == 2021 and r["test_lots"] > 0 for r in reading)


def test_dam_sell_rate_reads_only_earlier_foals():
    keys = pd.DataFrame({"dam_key": ["M"] * 3, "sire_key": ["S"] * 3, "foaled": [2018, 2019, 2020]})
    lots = pd.DataFrame({"dam_key": ["M"], "foaled": [2018]})
    r = jv.dam_sell_rate(keys, lots)
    assert np.isnan(r[0]) and r[1] == 1.0 and r[2] == 0.5


def test_homebred_bought_back_and_sold_are_told_apart(tmp_path, monkeypatch):
    from model.blocks import juv_sales, juv_value
    lots = pd.DataFrame([
        ("SOLDMUM", 2023, "Goffs Orby", "yearling", "1", "Frankel", "colt", 2022, "V", "B", "sold", 1, "EUR", 100000, ""),
        ("RNAMUM", 2023, "Goffs Orby", "yearling", "2", "Frankel", "colt", 2022, "V", "", "rna", None, "EUR", None, "")],
        columns=["dam_key", "year", "sale", "type", "lot", "sire", "sex", "foaled", "vendor", "buyer", "status", "price",
                 "currency", "price_gbp", "read_at"])
    lp, vp = tmp_path / "lots.csv", tmp_path / "value.csv"
    lots.to_csv(lp, index=False)
    pd.DataFrame({"dam_key": ["SOLDMUM", "RNAMUM", "HOMEMUM"], "sire_key": ["FRANKEL"] * 3, "foaled": [2022] * 3,
                  "est_ln_value": [11.0, 11.5, 12.0], "dam_sell_rate": [1.0, 0.5, 0.0]}).to_csv(vp, index=False)
    monkeypatch.setattr(juv_value, "LOTS_PATH", str(lp)); monkeypatch.setattr(juv_value, "VALUE_PATH", str(vp))
    monkeypatch.setattr(juv_value, "FEES_PATH", str(tmp_path / "none.csv"))
    juv_sales._lots.cache_clear(); juv_value._table.cache_clear()
    df = pd.DataFrame({"race_date": ["2024-06-01"] * 3, "race_time": ["2.00"] * 3, "track": ["York"] * 3,
                       "horse_name": ["S", "R", "H"], "horse_age": [2] * 3, "dam": ["Soldmum", "Rnamum", "Homemum"],
                       "stallion": ["Frankel"] * 3, "trainer": ["T"] * 3, "placing_numerical": [1, 2, 3],
                       "number_of_runners": [3] * 3, "bfsp": [2.0, 3.0, 4.0], "dist_furlongs": [6.0] * 3,
                       "total_dst_bt": ["0", "1", "2"]})
    out = juv_value.build(df)
    assert list(out["jv_homebred"]) == [0, 0, 1] and list(out["jv_bought_back"]) == [0, 1, 0]
    assert np.isclose(out.loc[0, "jv_value_gap"], np.log(100000) - 11.0)
    assert np.isnan(out.loc[2, "jv_value_gap"]) and out.loc[2, "jv_est_value"] == 12.0
    juv_sales._lots.cache_clear(); juv_value._table.cache_clear()

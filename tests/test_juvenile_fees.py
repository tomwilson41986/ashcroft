"""The stud fee lookup and block (juvenile/sources/stud_fees.py, model/blocks/juv_studfee.py). Hand-made rows."""

import numpy as np
import pandas as pd

from juvenile.sources.stud_fees import combine, fee_for, gbp_per_unit, roster_rows, workbook_rows

T = pd.DataFrame({"sire_key": ["FRANKEL"] * 3 + ["KODIAC"], "cover_year": [2020, 2021, 2024, 2019],
                  "fee_gbp": [175000.0, 200000.0, 350000.0, 50000.0]})


def test_exact_year_then_nearest_flagged_and_never_a_later_season():
    out = fee_for(T, ["FRANKEL", "FRANKEL", "KODIAC", "FRANKEL", "NOBODY"],
                  [2021, 2022, 2021, 2023, 2021], [2024, 2024, 2024, 2025, 2024])
    assert out.loc[0, "fee_gbp"] == 200000 and out.loc[0, "approx"] == 0
    assert out.loc[1, "fee_gbp"] == 200000 and out.loc[1, "approx"] == 1      # 2022 missing: 2021, flagged
    assert out.loc[2, "fee_gbp"] == 50000 and out.loc[2, "approx"] == 1       # two years off: still in reach
    assert out.loc[3, "fee_gbp"] == 350000 and out.loc[3, "approx"] == 1      # 2025 race: 2024 is before it
    assert np.isnan(out.loc[4, "fee_gbp"])


def test_a_fee_year_at_or_after_the_race_season_is_never_read():
    out = fee_for(T, ["FRANKEL"], [2023], [2024])                             # 2024 fee is the race's own season
    assert out.loc[0, "fee_gbp"] == 200000                                    # 2021, two back, not 2024


def test_roster_converted_and_preferred_and_workbook_kept_beside():
    fx = gbp_per_unit()
    model = {"history": {"1": {"ccy": "EUR", "points": [{"y": 2020, "fee": 100000, "src": "tdn"}]}}}
    index = {"stallions": [{"id": "1", "n": "Sea The Stars (IRE)", "regions": ["IRE"]}]}
    body = {"sires": [{"key": "SEA THE STARS", "fees": [[2020, 90000], [2019, 85000]]}]}
    t = combine(workbook_rows(body), roster_rows(model, index, fx))
    r20 = t[t.cover_year == 2020].iloc[0]
    assert r20["source"] == "roster tdn" and r20["workbook_gbp"] == 90000
    assert abs(r20["fee_gbp"] - 100000 * fx[("EUR", 2020)]) < 1
    assert t[t.cover_year == 2019].iloc[0]["source"] == "workbook"


def test_the_block_reads_the_conception_year(tmp_path, monkeypatch):
    from model.blocks import juv_studfee
    p = tmp_path / "fees.csv"
    T.assign(source="x", workbook_gbp=np.nan).to_csv(p, index=False)
    monkeypatch.setattr(juv_studfee, "FEES_PATH", str(p))
    juv_studfee._fees.cache_clear()
    df = pd.DataFrame({"race_date": ["2024-06-01"] * 2, "race_time": ["2.00"] * 2, "track": ["York"] * 2,
                       "horse_name": ["A", "B"], "horse_age": [2, 2], "stallion": ["Frankel (GB)", "Kodiac (GB)"]})
    out = juv_studfee.build(df)
    assert np.isclose(out.loc[0, "sf_ln_fee"], np.log(200000))             # raced 2024 at 2: foaled 2022, covered 2021
    assert np.isclose(out.loc[1, "sf_ln_fee"], np.log(50000)) and out.loc[1, "sf_approx"] == 1   # 2019, two back
    juv_studfee._fees.cache_clear()

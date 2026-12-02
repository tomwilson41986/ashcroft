"""The sale (juv_sale) and vendor (juv_vendor) blocks and their lot reader (juvenile/lot_rows.py) on hand-made rows:
each reading is the number worked out by hand. Outcomes are set directly, shrinkage and decay switched off.
Fabricated lots and runners: mechanics only, never scored."""

import numpy as np
import pandas as pd
import pytest

from juvenile import lot_rows
from model.blocks import juv_sale, juv_vendor


def _lot(dam, year, price, vendor="Stud A", sale="Goffs Orby", status="sold", lot=1, sire="S", typ="yearling"):
    return {"dam_key": dam, "year": year, "sale": sale, "type": typ, "lot": lot, "sire": sire, "sex": "colt",
            "foaled": year - 1 if typ == "yearling" else year - 2, "vendor": vendor, "buyer": "B",
            "status": status, "price": price, "currency": "GBP", "price_gbp": price, "read_at": None}


def _runs(spec):
    """spec: (date, horse, dam, career_runs, lbsc, won)."""
    return pd.DataFrame([{"race_date": d, "race_time": f"{1 + i}.00", "track": "York", "horse_name": h,
                          "horse_age": 2, "career_runs": r, "dam": dam, "stallion": "S", "official_rating": 70.0,
                          "prize_money": 5000.0, "_lbsc": lbsc, "_won": won}
                         for i, (d, h, dam, r, lbsc, won) in enumerate(spec)])


@pytest.fixture
def exact(monkeypatch, tmp_path):
    def fake(df):
        lbsc = df["_lbsc"].to_numpy(float)
        won = df["_won"].to_numpy(float)
        return {"lbsc": lbsc, "nfp": lbsc / 10.0, "won": won, "ae": won - 0.1, "p_mkt": np.full(len(df), 0.1),
                "perf": lbsc + 50.0}
    for mod in (juv_sale, juv_vendor):
        monkeypatch.setattr(mod, "outcomes", fake)
        for name in ("K", "K_CELL", "K_DAM", "K_WTR"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, 0.0)
        for name in ("HALFLIFE", "RECENT"):
            monkeypatch.setattr(mod, name, 1e9)

    def lots(rows):
        p = tmp_path / "lots.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        for mod in (juv_sale, juv_vendor):
            monkeypatch.setattr(mod, "LOTS_PATH", str(p))
        from model.blocks import juv_sales
        juv_sales._lots.cache_clear()
    return lots


def test_sale_id_is_one_key_across_years_and_brackets_are_fixed():
    assert lot_rows.sale_id("Goffs Orby 2023") == lot_rows.sale_id("Goffs Orby 2024")
    assert lot_rows.bracket([5_000, 10_000, 50_000, 250_000, np.nan]).tolist() == [0, 1, 2, 4, -1]


def test_sale_table_medians_this_year_and_the_years_before():
    lots = pd.DataFrame([_lot("A", 2023, 10_000), _lot("B", 2023, 40_000), _lot("C", 2023, None, status="rna"),
                         _lot("D", 2022, 20_000), _lot("E", 2019, 999_000)])
    t = lot_rows.sale_table(lots).set_index("year")
    assert t.loc[2023, "med_ln"] == pytest.approx(np.log(20_000))       # median of the two that sold
    assert t.loc[2023, "rna_share"] == pytest.approx(1 / 3)
    assert t.loc[2023, "hist_med_ln"] == pytest.approx(np.log(20_000))  # 2020-2022 only: 2019 is out of reach


def test_price_against_the_sale_and_the_sale_s_graduates(exact):
    exact([_lot("DA", 2023, 10_000, lot=1), _lot("DB", 2023, 40_000, lot=4), _lot("DX", 2022, 20_000)])
    df = _runs([("2024-05-01", "a", "DA", 0, 4.0, 1), ("2024-06-01", "b", "DB", 0, 0.0, 0)])
    out = juv_sale.build(df).set_index("horse_name")
    b = out.loc["b"]
    assert b["sa_price"] == 40_000 and b["sa_ln_price"] == pytest.approx(np.log(40_000))
    assert b["sa_vs_sale_med"] == pytest.approx(np.log(40_000) - np.log(20_000))
    assert b["sa_vs_hist_med"] == pytest.approx(np.log(2.0))
    assert b["sa_sale_pct"] == pytest.approx(1.0) and out.loc["a", "sa_sale_pct"] == pytest.approx(0.5)
    assert b["sa_lot_pos"] == pytest.approx(1.0) and out.loc["a", "sa_lot_pos"] == pytest.approx(0.25)
    assert b["sa_bracket"] == 2
    assert b["sa_sale_lbsc"] == pytest.approx(4.0)                     # a's run, the earlier day only
    assert b["sa_sale_prize"] == pytest.approx(np.log1p(5000.0))
    assert out.loc["a", "sa_sale_n"] == 0                              # a sold, no earlier graduates


def test_a_horse_with_no_lot_reads_nothing(exact):
    exact([_lot("DA", 2023, 10_000)])
    df = _runs([("2024-05-01", "a", "DA", 0, 4.0, 1), ("2024-06-01", "z", "NOLOT", 0, 0.0, 0)])
    out = juv_vendor.build(df).set_index("horse_name")
    assert out.loc["z", juv_vendor.FEATURES].isna().all()


def test_vendor_by_run_number_and_the_dam_s_other_foals(exact):
    exact([_lot("DA", 2023, 10_000, vendor="Stud A, Ireland"), _lot("DA", 2022, 30_000, vendor="Stud A"),
           _lot("DC", 2023, 50_000, vendor="Stud A")])
    df = _runs([("2023-06-01", "older", "DA", 0, 6.0, 1),             # DA's 2022 yearling, foaled 2021
                ("2024-05-01", "a", "DA", 0, -2.0, 0), ("2024-05-15", "a", "DA", 1, 3.0, 1),
                ("2024-07-01", "c", "DC", 1, 0.0, 0)])
    df.loc[0, "horse_age"] = 2
    out = juv_vendor.build(df)
    c = out.iloc[3]
    assert c["vd_lbsc"] == pytest.approx((6.0 - 2.0 + 3.0) / 3)
    assert c["vd_fto_lbsc"] == pytest.approx((6.0 - 2.0) / 2)
    assert c["vd_k2_lbsc"] == pytest.approx(3.0)
    assert c["vd_now_lbsc"] == pytest.approx(3.0)                      # c is at its second run
    assert c["vd_runners"] == pytest.approx(2.0) and c["vd_wtr"] == pytest.approx(1.0)
    assert c["vd_step_lbsc"] == pytest.approx(5.0)                     # a: -2 then 3
    assert c["vd_price_gap"] == pytest.approx(np.log(50_000) - np.mean([np.log(30_000), np.log(10_000),
                                                                        np.log(10_000)]))
    a2 = out.iloc[2]
    assert a2["vd_dam_lbsc"] == pytest.approx(6.0)                    # its own debut (-2) left out
    assert a2["vd_dam_n"] == pytest.approx(1.0)


def test_vendor_rating_weights_sum_to_one_and_the_better_draft_rates_higher(exact):
    from model.blocks import juv_vendor_rating as vjr
    assert sum(vjr.WEIGHTS.values()) == pytest.approx(1.0) and sum(vjr.FTO_WEIGHTS.values()) == pytest.approx(1.0)
    exact([_lot("D1", 2023, 20_000, vendor="Good"), _lot("D2", 2023, 20_000, vendor="Poor"),
           _lot("D3", 2023, 20_000, vendor="Good"), _lot("D4", 2023, 20_000, vendor="Poor")])
    df = _runs([("2024-05-01", "g1", "D1", 0, 6.0, 1), ("2024-05-02", "p1", "D2", 0, -6.0, 0),
                ("2024-06-01", "g2", "D3", 0, 0.0, 0), ("2024-06-01", "p2", "D4", 0, 0.0, 0)])
    df.loc[2:, "race_time"] = "9.00"                                    # g2 and p2 in one race
    mp = pytest.MonkeyPatch()                                          # the fixture patched juv_vendor's names
    try:
        mp.setattr(vjr, "outcomes", juv_vendor.outcomes)
        mp.setattr(vjr, "LOTS_PATH", juv_vendor.LOTS_PATH)
        for name in ("K", "K_WTR"):
            mp.setattr(vjr, name, 0.0)
        for name in ("HALFLIFE", "RECENT_HALFLIFE"):
            mp.setattr(vjr, name, 1e9)
        out = vjr.build(df).set_index("horse_name")
    finally:
        mp.undo()
    g, p = out.loc["g2"], out.loc["p2"]
    assert g["vjr_rating"] > 0 > p["vjr_rating"]
    assert g["vjr_vs_field"] == pytest.approx(g["vjr_rating"] - p["vjr_rating"])
    assert g["vjr_lbs"] == pytest.approx(6.0) and g["vjr_n"] == pytest.approx(1.0)
    assert g["vjr_pct"] == 1.0


def test_sale_rating_ranks_the_better_sale_higher_and_shares_the_vendor_weights(exact):
    from model.blocks import juv_sale_rating as sjr
    from model.blocks import juv_vendor_rating as vjr
    assert sjr.WEIGHTS is vjr.WEIGHTS and sjr.FTO_WEIGHTS is vjr.FTO_WEIGHTS   # one blend, two keys
    exact([_lot("D1", 2023, 20_000, sale="Goffs Orby"), _lot("D2", 2023, 20_000, sale="Tattersalls Somerville"),
           _lot("D3", 2023, 20_000, sale="Goffs Orby"), _lot("D4", 2023, 20_000, sale="Tattersalls Somerville")])
    df = _runs([("2024-05-01", "g1", "D1", 0, 6.0, 1), ("2024-05-02", "p1", "D2", 0, -6.0, 0),
                ("2024-06-01", "g2", "D3", 0, 0.0, 0), ("2024-06-01", "p2", "D4", 0, 0.0, 0)])
    df.loc[2:, "race_time"] = "9.00"
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(sjr, "outcomes", juv_vendor.outcomes)
        mp.setattr(sjr, "LOTS_PATH", juv_vendor.LOTS_PATH)
        mp.setattr(sjr, "K", 0.0)
        for name in ("HALFLIFE", "RECENT_HALFLIFE"):
            mp.setattr(sjr, name, 1e9)
        out = sjr.build(df).set_index("horse_name")
    finally:
        mp.undo()
    g, p = out.loc["g2"], out.loc["p2"]
    assert g["sjr_rating"] > 0 > p["sjr_rating"]
    assert g["sjr_lbs"] == pytest.approx(6.0) and g["sjr_n"] == pytest.approx(1.0)
    assert g["sjr_cohort"] > 0 > p["sjr_cohort"]                     # the same sale and year: one earlier graduate each
    assert vjr.K == 20.0                                             # the borrowed components left the vendor's K alone

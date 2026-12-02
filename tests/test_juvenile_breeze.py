"""The breeze-up source (juvenile/sources/breeze.py) and block (juv_breeze) on hand-made rows. Fabricated sheet rows,
lots and runners: mechanics only, never scored."""

import numpy as np
import pandas as pd
import pytest

from juvenile.sources import breeze
from model.blocks import juv_breeze


def _sheet(rows):
    base = {"LOT": 1, "SEX": "M", "CONSIGNOR": "Kilminfoyle House Stud, Ireland", "OVERALL TIME": 23.0,
            "OVERALL DIFF/M": 0.0, "1F": 11.5, "1F DIFF/M": 0.0, "2F": 11.5, "2F DIFF/M": 0.0, "G/O": 4.0,
            "GO DIFF/M": 0.0, "SL 1F": 7.0, "SL GO": 6.9, "SL 1F Diff/M": 0.0, "SL GO Diff / M": 0.0,
            "2yoPrice": 50_000}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_clean_drops_a_sire_clash_keeps_a_horse_breezed_twice_and_ranks_within_the_sale():
    t, rep = breeze.clean(_sheet([
        {"YEAR": 2024, "SALE": "CRA", "SIRE": "Dark Angel", "DAM": "Alpha", "OVERALL TIME": 22.0},
        {"YEAR": 2024, "SALE": "CRA", "SIRE": "Kodiac", "DAM": "Beta", "OVERALL TIME": 24.0},
        {"YEAR": 2024, "SALE": "GNS", "SIRE": "Kodiac", "DAM": "Beta", "OVERALL TIME": 23.0},   # breezed twice
        {"YEAR": 2024, "SALE": "ARQ", "SIRE": "Frankel", "DAM": "Gamma"},
        {"YEAR": 2024, "SALE": "ARQ", "SIRE": "Dubawi", "DAM": "Gamma"}]))                     # one dam, two sires
    assert rep["sire_clash_keys_dropped"] == 1 and rep["horses_breezed_twice"] == 1
    assert sorted(t["dam_key"]) == ["ALPHA", "BETA", "BETA"]
    cra = t[t["code"] == "CRA"].set_index("sire_key")["overall_pct"]
    assert cra.max() == 1.0 and cra.min() == 0.5                        # the quicker of two is 1
    assert (t["foaled"] == 2022).all() and (t["consignor"] == "kilminfoylehousestud").all()


def test_a_code_is_dated_by_its_matched_lots_and_an_undated_code_is_dropped():
    t, _ = breeze.clean(_sheet([{"YEAR": 2024, "SALE": "CRA", "SIRE": "Kodiac", "DAM": "Beta"},
                                {"YEAR": 2024, "SALE": "ZZZ", "SIRE": "Kodiac", "DAM": "Delta"}]))
    beta = t.iloc[0]["dam_key"]
    lots = pd.DataFrame([{"dam_key": beta, "foaled": 2022, "year": 2024, "type": "2yo",
                          "sale": "Tattersalls Craven Breeze-Up Sale"}])
    out, rep = breeze.code_dates(t, lots)
    assert list(out["code"]) == ["CRA"]
    assert out.iloc[0]["public_from"] == pd.Timestamp("2024-05-01")    # the Craven is in April (calendar)
    assert rep["codes_dropped_no_date"] == ["ZZZ"]


def _runs(spec):
    return pd.DataFrame([{"race_date": d, "race_time": f"{1 + i}.00", "track": "York", "horse_name": h,
                          "horse_age": 2, "dam": dam, "stallion": sire, "_lbsc": lbsc, "_won": 0.0}
                         for i, (d, h, dam, sire, lbsc) in enumerate(spec)])


def test_the_block_reads_the_latest_breeze_public_before_the_race(monkeypatch, tmp_path):
    p = tmp_path / "breeze.csv"
    pd.DataFrame([{"dam_key": "BETA", "sire_key": "KODIAC", "foaled": 2022, "year": 2024, "code": "CRA",
                   "consignor": "c1", "public_from": "2024-05-01", "overall_d": -0.5, "f1_d": -0.2, "f2_d": 0.1,
                   "go_d": 0.0, "sl1f": 7.2, "slgo": 7.0, "sl1f_d": 0.3, "slgo_d": 0.1, "overall_pct": 0.9,
                   "f1_pct": 0.8, "sl1f_pct": 0.7, "price_local_pct": 0.4},
                  {"dam_key": "BETA", "sire_key": "KODIAC", "foaled": 2022, "year": 2024, "code": "ARQ",
                   "consignor": "c2", "public_from": "2024-06-01", "overall_d": 0.4, "f1_d": 0.3, "f2_d": 0.2,
                   "go_d": 0.0, "sl1f": 6.8, "slgo": 6.7, "sl1f_d": -0.2, "slgo_d": -0.1, "overall_pct": 0.2,
                   "f1_pct": 0.3, "sl1f_pct": 0.3, "price_local_pct": 0.6}]).to_csv(p, index=False)
    monkeypatch.setattr(juv_breeze, "BREEZE_PATH", str(p))
    juv_breeze._breezes.cache_clear()
    monkeypatch.setattr(juv_breeze, "outcomes", lambda df: {"lbsc": df["_lbsc"].to_numpy(float),
                                                            "won": df["_won"].to_numpy(float)})
    df = _runs([("2024-04-20", "b", "Beta", "Kodiac", 0.0), ("2024-05-20", "b", "Beta", "Kodiac", 0.0),
                ("2024-07-01", "b", "Beta", "Kodiac", 0.0), ("2024-07-01", "x", "Beta", "Dubawi", 0.0)])
    out = juv_breeze.build(df)
    assert out.iloc[0]["bz_known"] == 0 and np.isnan(out.iloc[0]["bz_overall_d"])   # nothing public yet
    assert out.iloc[1]["bz_overall_d"] == pytest.approx(-0.5)                       # the Craven only
    assert out.iloc[1]["bz_days_since"] == 19
    assert out.iloc[2]["bz_overall_d"] == pytest.approx(0.4)                        # the later Arqana
    assert out.iloc[2]["bz_best_f_d"] == pytest.approx(0.2)
    assert out.iloc[2]["bz_time_vs_price"] == pytest.approx(0.2 - 0.6)
    assert out.iloc[3]["bz_known"] == 0                                             # another sire: not this horse
    juv_breeze._breezes.cache_clear()


def test_breeze_rating_is_a_fixed_blend_of_percentiles_within_the_sale():
    from model.blocks import juv_breeze_rating as bzr
    assert sum(w for _, w, _ in bzr.WEIGHTS) == pytest.approx(1.0)
    base = {"dam_key": "D", "sire_key": "S", "foaled": 2022, "year": 2024, "code": "CRA", "consignor": "c",
            "public_from": pd.Timestamp("2024-05-01"), "f2_d": np.nan, "slgo": np.nan}
    t = pd.DataFrame([{**base, "dam_key": "A", "overall_d": -0.5, "f1_d": -0.3, "sl1f": 7.4, "go_d": -0.2},
                      {**base, "dam_key": "B", "overall_d": 0.5, "f1_d": 0.3, "sl1f": 6.6, "go_d": 0.2},
                      {**base, "dam_key": "C", "code": "GNS", "overall_d": 0.0, "f1_d": 0.0, "sl1f": 7.0,
                       "go_d": np.nan}])
    r = bzr.rate_table(t).set_index("dam_key")
    assert r.loc["A", "bzr"] == pytest.approx(100.0)                 # best on every reading at its sale
    assert r.loc["B", "bzr"] == pytest.approx(50.0)                  # rank 2 of 2 is the 50th percentile
    assert r.loc["A", "bzr_cover"] == pytest.approx(0.90)            # no gallop-out stride held: 0.10 left out
    assert np.isnan(r.loc["C", "bzr"])                               # alone at its sale: nothing to rank against

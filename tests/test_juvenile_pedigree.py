"""The 2yo pedigree block (juv_pedigree) and the foaling-date table on hand-made rows: each reading is the number
worked out by hand. Outcomes are set directly (the block's `outcomes` is stubbed), shrinkage and decay switched off,
so the arithmetic is exact. Mechanics only, never scored."""

import numpy as np
import pandas as pd
import pytest

from juvenile.sources import foal_dates
from model.blocks import juv_pedigree as jp


def _rows(spec):
    """spec: (date, horse, career_runs, lbsc, won, extra dict). One race a row."""
    out = []
    for i, (d, h, runs, lbsc, won, extra) in enumerate(spec):
        out.append({"race_date": d, "race_time": f"{1 + i % 9}.{i:02d}", "track": extra.get("track", "York"),
                    "horse_name": h, "horse_age": extra.get("age", 2), "horse_sex": extra.get("sex", "C"),
                    "career_runs": runs, "stallion": extra.get("sire", "S"), "dam": extra.get("dam", h + "mum"),
                    "dam_stallion": extra.get("ds", "DS"), "dist_furlongs": extra.get("dist", 5.0),
                    "surface_type": "Turf", "going_description": "Good", "_lbsc": lbsc, "_won": won})
    return pd.DataFrame(out)


@pytest.fixture
def exact(monkeypatch, tmp_path):
    def fake(df):
        lbsc = df["_lbsc"].to_numpy(float)
        won = df["_won"].to_numpy(float)
        return {"lbsc": lbsc, "nfp": lbsc / 10.0, "won": won, "ae": won - 0.1, "p_mkt": np.full(len(df), 0.1),
                "perf": lbsc + 50.0}
    monkeypatch.setattr(jp, "outcomes", fake)
    monkeypatch.setattr(jp, "_plc", lambda df: df["_won"].to_numpy(float))
    for name in ("K", "K_CELL", "K_DAM", "K_WTR"):
        monkeypatch.setattr(jp, name, 0.0)
    for name in ("HALFLIFE", "RECENT"):
        monkeypatch.setattr(jp, name, 1e9)
    monkeypatch.setattr(jp, "FOALS_PATH", str(tmp_path / "none.csv"))
    return monkeypatch


def test_sire_record_and_first_time_out(exact):
    df = _rows([("2024-05-01", "a", 0, 4.0, 1, {}), ("2024-05-08", "a", 1, 8.0, 0, {}),
                ("2024-05-02", "b", 0, 2.0, 0, {}), ("2024-05-20", "c", 0, 0.0, 0, {})])
    c = jp.build(df).set_index("horse_name").loc["c"]
    assert c["jp_sire_lbsc"] == pytest.approx((4 + 8 + 2) / 3)
    assert c["jp_sire_fto_lbsc"] == pytest.approx(3.0)             # debuts only: a 4, b 2
    assert c["jp_sire_fto_gap"] == pytest.approx(3.0 - 14 / 3)
    assert c["jp_sire_win"] == pytest.approx(1 / 3)
    assert c["jp_sire_runners"] == pytest.approx(2.0)              # distinct horses, not runs
    assert c["jp_sire_wtr"] == pytest.approx(0.5)                  # a won, b did not


def test_sire_steps_pair_each_horse_s_own_runs(exact):
    df = _rows([("2024-05-01", "a", 0, 1.0, 0, {}), ("2024-05-08", "a", 1, 5.0, 0, {}),
                ("2024-05-02", "b", 0, 3.0, 0, {}), ("2024-05-09", "b", 1, 2.0, 0, {}),
                ("2024-05-20", "c", 1, 0.0, 0, {})])
    c = jp.build(df).set_index("horse_name").loc["c"]
    assert c["jp_sire_step_lbsc"] == pytest.approx(((5 - 1) + (2 - 3)) / 2)
    assert c["jp_sire_step12_lbsc"] == pytest.approx(1.5)
    assert c["jp_sire_step_now_lbsc"] == pytest.approx(1.5)        # c's second run: the step into run 2


def test_dam_reads_her_other_foals_never_the_horse(exact):
    df = _rows([("2023-06-01", "older", 0, 6.0, 1, {"dam": "M"}),
                ("2024-05-01", "x", 0, -4.0, 0, {"dam": "M"}),
                ("2024-05-20", "x", 1, 2.0, 0, {"dam": "M"})])
    out = jp.build(df)
    later = out.iloc[2]
    assert later["jp_dam_lbsc"] == pytest.approx(6.0)               # x's own debut (-4) left out
    assert later["jp_dam_foals"] == pytest.approx(1.0)
    assert later["jp_dam_winners"] == pytest.approx(1.0)
    assert later["jp_dam_fto_lbsc"] == pytest.approx(6.0)
    first = out.iloc[1]
    assert first["jp_dam_n"] == pytest.approx(1.0)


def test_first_crop_and_damsire(exact):
    df = _rows([("2024-05-01", "a", 0, 3.0, 0, {"sire": "NEW", "ds": "D1"}),
                ("2025-05-01", "b", 0, 1.0, 0, {"sire": "NEW", "ds": "D1"})])
    out = jp.build(df)
    assert np.isnan(out.iloc[0]["jp_sire_crop"])                   # none of his runners seen before: first runners
    assert out.iloc[1]["jp_sire_crop"] == pytest.approx(1.0)        # foaled 2023 against his 2022 crop
    assert out.iloc[1]["jp_ds_lbsc"] == pytest.approx(3.0)


def test_age_in_days_from_the_foaling_date(exact, tmp_path):
    f = tmp_path / "foals.csv"
    pd.DataFrame({"horse_norm": ["a", "b"], "foal_year": [2022, 2022],
                  "foaling_date": ["2022-01-31", "2022-05-01"]}).to_csv(f, index=False)
    exact.setattr(jp, "FOALS_PATH", str(f))
    jp._foals.cache_clear()
    df = _rows([("2024-05-01", "a (IRE)", 0, 0.0, 0, {}), ("2024-05-01", "b", 0, 0.0, 0, {})])
    df["race_time"] = "2.00"                                         # one race
    out = jp.build(df)
    assert out["jp_age_days"].tolist() == [821.0, 731.0]
    assert out["jp_age_vs_field"].tolist() == [45.0, -45.0]
    assert out["jp_age_pct"].tolist() == [0.5, 1.0]                  # rank 1 the oldest
    assert out["jp_foal_doy"].tolist() == [31.0, 121.0]
    jp._foals.cache_clear()


def test_foal_table_drops_a_name_with_two_dates():
    feed = pd.DataFrame({"horse_name": ["Alpha (IRE)", "Alpha", "Beta", "Beta", "Gamma"],
                         "foaling_date": ["2022-03-01T00:00:00Z", "2022-03-01", "2022-02-01", "2022-04-01", None]})
    t, rep = foal_dates.build(feed)
    assert t["horse_norm"].tolist() == ["alpha"]
    assert rep["ambiguous_dropped"] == 1 and rep["null_date"] == 1 and rep["duplicates"] == 0

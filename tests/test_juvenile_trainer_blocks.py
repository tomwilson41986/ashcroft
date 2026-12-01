"""The trainer blocks (juv_trainer_runs, _intent, _ped, _imp, _rating) on hand-made rows: each reading is the number
worked out by hand. Outcomes are set directly (the blocks' `outcomes` is stubbed), shrinkage and decay switched off,
so the arithmetic is exact. Mechanics only, never scored."""

import numpy as np
import pandas as pd
import pytest

from model.blocks import juv_trainer_imp, juv_trainer_intent, juv_trainer_ped, juv_trainer_rating, juv_trainer_runs


def _rows(spec):
    """spec: (date, horse, trainer, career_runs, lbsc, won, extra dict). One race a row."""
    out = []
    for i, (d, h, t, runs, lbsc, won, extra) in enumerate(spec):
        r = {"race_date": d, "race_time": f"{1 + i % 9}.{i:02d}", "track": extra.get("track", "York"),
             "horse_name": h, "horse_age": 2, "career_runs": runs, "trainer": t, "jockey_name": extra.get("jockey", "J"),
             "stallion": extra.get("sire", "S"), "dam": extra.get("dam", h + "mum"), "dam_stallion": "DS",
             "days_since_lr": extra.get("gap", np.nan), "race_name": extra.get("name", "Maiden Stakes"),
             "race_type": "", "major": "", "race_class": "5", "prize_money": "5000", "official_rating": np.nan,
             "_lbsc": lbsc, "_won": won}
        out.append(r)
    return pd.DataFrame(out)


def _stub(monkeypatch, mod):
    def fake(df):
        lbsc = df["_lbsc"].to_numpy(float)
        won = df["_won"].to_numpy(float)
        return {"lbsc": lbsc, "nfp": lbsc / 10.0, "won": won, "ae": won - 0.1, "p_mkt": np.full(len(df), 0.1),
                "perf": lbsc + 50.0}
    monkeypatch.setattr(mod, "outcomes", fake)
    for name, v in (("K", 0.0), ("HALFLIFE", 1e9), ("RECENT_HALFLIFE", 1e9)):
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, v)


def test_first_time_out_record_reads_only_first_runs(monkeypatch):
    _stub(monkeypatch, juv_trainer_runs)
    df = _rows([("2024-05-01", "a", "T", 0, 4.0, 1, {}), ("2024-05-02", "a", "T", 1, -8.0, 0, {}),
                ("2024-05-03", "b", "T", 0, 2.0, 0, {}), ("2024-05-10", "c", "T", 0, 0.0, 0, {})])
    out = juv_trainer_runs.build(df)
    c = out.iloc[3]
    assert c["tn_k1_lbsc"] == pytest.approx(3.0)          # debuts of a (4) and b (2); a's second run (-8) not counted
    assert c["tn_k2_lbsc"] == pytest.approx(-8.0)
    assert c["tn_now_lbsc"] == pytest.approx(3.0)         # c debuts: its own run number is 1
    assert c["tn_k1_win"] == pytest.approx(0.5)


def test_improvement_pairs_each_horse_s_own_runs(monkeypatch):
    _stub(monkeypatch, juv_trainer_imp)
    df = _rows([("2024-05-01", "a", "T", 0, 1.0, 0, {}), ("2024-05-08", "a", "T", 1, 5.0, 0, {}),
                ("2024-05-02", "b", "T", 0, 3.0, 0, {}), ("2024-05-09", "b", "T", 1, 2.0, 0, {}),
                ("2024-05-20", "c", "T", 1, 0.0, 0, {})])
    out = juv_trainer_imp.build(df).set_index("horse_name")
    assert out.loc["c", "tim_next_dlbsc"] == pytest.approx(((5 - 1) + (2 - 3)) / 2)   # a +4, b -1


def test_family_reads_the_dam_s_other_produce_not_the_horse(monkeypatch):
    _stub(monkeypatch, juv_trainer_ped)
    df = _rows([("2023-06-01", "sib", "T", 0, 6.0, 1, {"dam": "Mum"}),
                ("2024-05-01", "x", "T", 0, -2.0, 0, {"dam": "Mum"}),
                ("2024-06-01", "x", "T", 1, 0.0, 0, {"dam": "Mum"})])
    out = juv_trainer_ped.build(df)
    assert out.iloc[2]["tpd_family_lbsc"] == pytest.approx(6.0)     # the sibling only, not x's own debut (-2)
    assert out.iloc[2]["tpd_family_win"] == pytest.approx(1.0)
    assert out.iloc[0]["tpd_family_n"] == 0                          # no family history yet


def test_gap_band_and_debut_timing(monkeypatch):
    _stub(monkeypatch, juv_trainer_intent)
    df = _rows([("2023-04-10", "a", "T", 0, 0.0, 0, {}), ("2023-04-20", "a", "T", 1, 0.0, 1, {"gap": 10}),
                ("2023-06-01", "b", "T", 1, 0.0, 0, {"gap": 45}),
                ("2024-04-15", "c", "T", 0, 0.0, 0, {}), ("2024-04-25", "d", "T", 0, 0.0, 0, {}),
                ("2024-05-01", "e", "T", 1, 0.0, 0, {"gap": 12})])
    out = juv_trainer_intent.build(df).set_index("horse_name")
    assert out.loc["e", "ti_gap_band_ae"] == pytest.approx(0.9)        # the 14-days-or-less band: a's 10-day win
    doy_a = pd.Timestamp("2023-04-10").dayofyear
    assert out.loc["d", "ti_debut_doy_vs_usual"] == pytest.approx(pd.Timestamp("2024-04-25").dayofyear - doy_a)
    # c debuted earlier THIS season: d's usual is the earlier season only (a), not c


def test_the_rating_ranks_the_better_yard_higher(monkeypatch):
    _stub(monkeypatch, juv_trainer_rating)
    spec = []
    for i, (t, l, w) in enumerate([("Good", 6.0, 1), ("Good", 4.0, 1), ("Poor", -6.0, 0), ("Poor", -4.0, 0)]):
        spec.append((f"2024-05-0{i + 1}", f"h{i}", t, 0, l, w, {}))
    spec += [("2024-06-01", "g", "Good", 0, 0.0, 0, {}), ("2024-06-01", "p", "Poor", 0, 0.0, 0, {})]
    df = _rows(spec)
    df.loc[df["horse_name"].isin(["g", "p"]), "race_time"] = "3.00"   # the two meet in one race
    out = juv_trainer_rating.build(df).set_index("horse_name")
    assert out.loc["g", "tjr_rating"] > 0 > out.loc["p", "tjr_rating"]
    assert out.loc["g", "tjr_pct"] == 1.0 and out.loc["p", "tjr_pct"] == 0.5
    assert out.loc["g", "tjr_vs_field"] == pytest.approx(out.loc["g", "tjr_rating"] - out.loc["p", "tjr_rating"])
    assert out.loc["g", "tjr_lbs"] == pytest.approx(5.0)


def test_the_screen_reads_lbsc_and_nfp_per_season():
    from juvenile.screen import screen
    rng = np.random.default_rng(1)
    rows = []
    for season in (2023, 2024):
        for r in range(60):
            n = 6
            x = rng.normal(size=n)
            order = np.argsort(-x)                       # the feature sorts the finish exactly
            for pos, i in enumerate(order):
                rows.append({"race_date": f"{season}-06-{1 + r % 28:02d}", "race_time": f"{r}", "track": "York",
                             "horse_name": f"h{season}{r}{i}", "number_of_runners": n, "placing_numerical": pos + 1,
                             "total_dst_bt": "0" if pos == 0 else str(pos * 1.0), "dist_furlongs": 6.0,
                             "official_rating": 70, "bfsp": 5.0, "x": x[i]})
    out = screen(pd.DataFrame(rows), ["x"], draws=50)
    assert out[0]["rho_nfp"] > 0.7 and out[0]["rho_lbsc"] > 0.7      # pooled across races, so below 1
    assert set(out[0]["rho_lbsc_by_season"]) == {"2023", "2024"}

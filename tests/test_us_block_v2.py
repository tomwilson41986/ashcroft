"""us/blocks/rating.py on a hand-built FIXTURE (labelled here, never market data)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from us import feature_cache as FC
from us.blocks import rating as R


def fixture(days: int = 12) -> pd.DataFrame:
    """Two races every other day over ten horses with a fixed strength each; every price follows from the strengths."""
    rng = np.random.default_rng(4)
    names = [f"horse {i}" for i in range(10)]
    strength = np.linspace(-1.2, 1.2, 10)
    rows, mid = [], 0
    for k in range(days):
        day = (pd.Timestamp("2026-01-01") + pd.Timedelta(days=2 * k)).strftime("%Y-%m-%d")
        order = rng.permutation(10)
        for race in (order[:5], order[5:]):
            mid += 1
            p = np.exp(strength[race]) / np.exp(strength[race]).sum()
            win = rng.choice(5, p=p)
            for j, h in enumerate(race):
                rows.append({"market_id": mid, "selection_id": int(h), "meeting_date": day, "track": f"T{mid % 2}",
                             "horse_norm": names[h], "bsp": 1.0 / p[j], "won": int(j == win), "strength": strength[h]})
    return pd.DataFrame(rows)


def built(st):
    st = st.drop(columns="strength", errors="ignore")
    return FC.run_block(R, st, FC.make_ctx(st))


def test_contract_and_leak_check():
    st = fixture().drop(columns="strength")
    FC.validate_block(R)
    rep = FC.leak_check("rating", st, ["2026-01-09", "2026-01-15"], FC.make_ctx(st))
    assert rep["pass"], rep
    assert any(rep[d]["moved_after"] > 0 for d in ("2026-01-09", "2026-01-15"))


def test_a_first_day_runner_is_unrated():
    st = fixture()
    first = built(st)[(st["meeting_date"] == st["meeting_date"].min()).to_numpy()]
    assert (first["rt_weight"] == 0).all() and (first["rt_rating"] == 0).all() and (first["rt_track_ae"] == 0).all()


def test_the_rating_sees_the_strength_of_the_field_where_the_raw_price_does_not():
    """The fixture's prices come from fixed strengths: the rating must order the horses by strength better than the
    mean of their raw log chances over the same earlier races."""
    st = fixture(days=6)
    out = built(st)
    late = (st["meeting_date"] == st["meeting_date"].max()).to_numpy()
    early = st[~late].assign(lp=lambda d: -np.log(d["bsp"]))
    raw = st["horse_norm"].map(early.groupby("horse_norm")["lp"].mean())[late]
    truth = st["strength"][late]
    fit = lambda x: np.corrcoef(x, truth)[0, 1]                 # noqa: E731
    assert fit(out["rt_slow"][late]) > 0.98
    assert fit(out["rt_slow"][late]) > fit(raw)


def test_race_columns():
    st = fixture()
    out = built(st)
    g = out.groupby("market_id")
    assert np.allclose(np.exp(out["rt_lse"]).groupby(out["market_id"]).sum(), 1.0)
    assert np.allclose(g["rt_c"].mean(), 0.0) and np.allclose(g["rt_gap_top"].min(), 0.0)


def test_a_name_back_after_the_new_horse_gap_starts_again():
    st = fixture(days=4)
    old = st[st["market_id"] == 1]
    back = old.assign(market_id=99, meeting_date="2031-01-01")
    out = built(pd.concat([st, back], ignore_index=True))
    assert (out[out["market_id"] == 99]["rt_weight"] == 0).all()


def test_a_non_runner_gets_a_rating_and_moves_no_one():
    st = fixture()
    extra = st.iloc[[0]].assign(selection_id=77, horse_norm="non runner", bsp=np.nan, won=np.nan)
    a, b = built(st), built(pd.concat([st, extra], ignore_index=True))
    cols = ["rt_rating", "rt_weight", "rt_fast", "rt_slow", "rt_result"]
    assert np.allclose(a[cols], b[cols].iloc[:len(a)])


# ------------------------------------------------------------------------------------------------- card and people

def carded(days: int = 14) -> pd.DataFrame:
    """The rating FIXTURE with a card: jockey j0 adds half a log to whatever he rides, the others nothing."""
    st = fixture(days)
    rng = np.random.default_rng(9)
    st["hrn_jockey"] = [f"j{k}" for k in rng.integers(0, 4, len(st))]
    st["hrn_trainer"] = "t" + (st["selection_id"] % 3).astype(str)
    lift = np.where(st["hrn_jockey"] == "j0", 0.5, 0.0)
    e = np.exp(st["strength"] + lift)
    st["bsp"] = e.groupby(st["market_id"]).transform("sum") / e
    st["hrn_ml_decimal"] = st["bsp"] * 0.85
    st["hrn_pp"] = st.groupby("market_id").cumcount() + 1.0
    return st


def test_card_and_people_pass_their_leak_checks():
    st = carded().drop(columns="strength")
    for name in ("card", "people"):
        FC.validate_block(FC.load_block(name))
        rep = FC.leak_check(name, st, ["2026-01-09", "2026-01-15"], FC.make_ctx(st))
        assert all(rep[d]["moved_on_day"] == 0 and rep[d]["starter_rows_on_day"] > 0 for d in ("2026-01-09", "2026-01-15"))


def test_the_card_line_is_a_share_of_the_race():
    from us.blocks import card
    st = carded().drop(columns="strength")
    out = FC.run_block(card, st, FC.make_ctx(st))
    assert np.allclose(np.exp(out["cd_ml_lp"]).groupby(out["market_id"]).sum(), 1.0)
    assert (out["cd_field"] == 5).all() and (out["cd_ml_held"] == 1).all()
    assert np.allclose(out.groupby("market_id")["cd_ml_gap"].min(), 0.0)
    assert out["cd_post_rel"].min() == 0 and out["cd_post_rel"].max() == 1
    none = FC.run_block(card, st.drop(columns="hrn_ml_decimal"), FC.make_ctx(st.drop(columns="hrn_ml_decimal")))
    assert none["cd_ml_lp"].isna().all() and (none["cd_field"] == 5).all()


def test_the_jockey_who_lifts_his_horses_rates_highest():
    from us.blocks import people
    st = carded(40)
    out = FC.run_block(people, st.drop(columns="strength"), FC.make_ctx(st.drop(columns="strength")))
    late = (st["meeting_date"] > "2026-03-01").to_numpy()
    by = out[late].groupby(st["hrn_jockey"][late].to_numpy())["pr_jk_up"].mean()
    assert by.idxmax() == "j0" and by["j0"] > by.drop("j0").max() + 0.05
    first = (st["meeting_date"] == st["meeting_date"].min()).to_numpy()
    assert (out[first]["pr_jk_up"] == 0).all() and out[first]["pr_jk_gain"].isna().all()


def test_a_runner_with_no_name_on_a_card_is_empty():
    from us.blocks import people
    st = carded().drop(columns="strength")
    st.loc[st.index[-1], ["hrn_jockey", "hrn_trainer"]] = None
    out = FC.run_block(people, st, FC.make_ctx(st)).iloc[-1]
    assert out[["pr_jk_up", "pr_tr_up", "pr_jk_gain", "pr_tr_debut"]].isna().all()

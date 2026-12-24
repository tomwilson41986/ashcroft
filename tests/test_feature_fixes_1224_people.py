"""The feature review's repairs of the connections, bookings and pedigree blocks (24 Dec 2026, model/feature_fixes.py at
1224): D5 connections_rating, D8 _resid and the blocks that read it, D9 pedigree_bayes, D13 bookings. Off, and at 1130,
every feature is what it was; on, the review's own toy cases read as they should, and no day's results reach that day.

Toy frames test mechanics only; nothing here is trained or evaluated for use.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model import blocks
from model.blocks import _resid, bookings, connections_rating as cr, market_metrics, pedigree_bayes as pb, placement as pl
from model.custom_metrics import CustomMetricsEngine
from model.feature_fixes import FLAG
from model.race_shape import day_index
from tests.test_feature_blocks import FLIP_DAY, KEY, _blanked, _history, _scrambled

NAMES = ["connections_rating", "pedigree_bayes", "bookings", "placement", "gear", "market_metrics", "forgiveness",
         "form_state", "schedule_strength", "sire_season"]
#: each feature's finite count and weighted sum on _history(), written by the code before the repairs (commit cb76bf89;
#: the values were also compared with it byte for byte, off and at 1130, when the repairs were made). ss_sos_*, ss_field_l1
#: and ss_hp_sos are written again: schedule_strength, which no model reads, was repaired without the switch (24 Dec 2026)
BEFORE = json.loads((Path(__file__).parent / "fixtures" / "feature_fixes_1224_people_off.json").read_text())


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(FLAG, "1224")


@pytest.fixture(scope="module")
def frames():
    base = _history()
    run = lambda f: CustomMetricsEngine().calculate_all(f)          # noqa: E731
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv(FLAG, raising=False)
        return {"base": run(base), "scrambled": run(_scrambled(base, np.random.default_rng(5))), "blanked": run(_blanked(base))}


def _built(frame, name):
    out, cols = blocks.attach(frame.copy(), [name])
    return out.set_index(KEY)[cols].apply(pd.to_numeric)


# ---------------------------------------------------------------------------
# off, 1130; the contract, the lag and the card at 1224
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("setting", [None, "0", "1130"])
def test_off_and_1130_are_as_before(setting, frames, monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    if setting is not None:
        monkeypatch.setenv(FLAG, setting)
    out, cols = blocks.attach(frames["base"].copy(), NAMES)
    assert set(cols) == set(BEFORE)                                 # no feature added, removed or renamed
    w = np.cos(np.arange(len(out)))
    for c in cols:
        x = pd.to_numeric(out[c]).to_numpy(float)
        f = np.isfinite(x)
        assert int(f.sum()) == BEFORE[c][0], c
        assert (np.where(f, x, 0.0) * w).sum() == pytest.approx(BEFORE[c][1], rel=1e-9, abs=1e-9), c


@pytest.mark.parametrize("name", NAMES)
def test_on_the_day_never_reads_itself(name, frames, on, monkeypatch):
    for c, v in getattr(blocks.load(name), "TEST_REACH", {}).items():
        monkeypatch.setattr(blocks.load(name), c, v)
    a = _built(frames["base"], name)
    assert list(a.columns) == list(blocks.features(name))
    today = a.index.get_level_values("race_date") == FLIP_DAY
    for change in ("scrambled", "blanked"):
        b = _built(frames[change], name)
        pd.testing.assert_frame_equal(a[today], b[today], check_exact=False, rtol=0, atol=1e-12)
        later = a.index.get_level_values("race_date") > FLIP_DAY
        assert not a[later].equals(b[later])                        # and later days do read it
    # the order of the rows does not matter
    b = _built(frames["base"].sample(frac=1.0, random_state=3), name)
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index(), check_exact=False, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("name", ["pedigree_bayes", "placement"])
def test_on_with_the_strengths_fitted_the_day_never_reads_itself(name, frames, on, monkeypatch):
    # the synthetic history is short of MIN_FIT and starts after FIT_UNTIL: here the fits do run, on its first 40 days
    monkeypatch.setattr(pb, "MIN_FIT", 200)
    monkeypatch.setattr(pb, "FIT_UNTIL", "2025-02-10")
    monkeypatch.setattr(pl, "FIT_UNTIL", "2025-02-10")
    a, b = _built(frames["base"], name), _built(frames["scrambled"], name)
    today = a.index.get_level_values("race_date") == FLIP_DAY
    pd.testing.assert_frame_equal(a[today], b[today], check_exact=False, rtol=0, atol=1e-12)
    assert np.isfinite(a["pb_ped_m" if name == "pedigree_bayes" else "pl_tr_prize_up_s"]).sum() > 100


@pytest.mark.parametrize("name", NAMES)
def test_on_reads_names_every_column(name, frames, on):
    mod = blocks.load(name)
    frame, _ = blocks.attach(frames["base"].copy(), list(getattr(mod, "AFTER", ())))
    full, narrow = mod.build(frame.copy()), mod.build(frame[list(dict.fromkeys(mod.READS))].copy())
    for c in mod.FEATURES:
        np.testing.assert_array_equal(pd.to_numeric(full[c]).to_numpy(float), pd.to_numeric(narrow[c]).to_numpy(float), c)


@pytest.mark.parametrize("name", NAMES[:6])
def test_on_the_live_card_reads_as_training_did(name, frames, on):
    f = frames["base"]
    held = f[f["race_date"] <= FLIP_DAY].reset_index(drop=True)
    card = held["race_date"] == FLIP_DAY
    live = held.copy()
    live.loc[card, ["placing_numerical", "bfsp", "total_dst_bt", "comptime_numeric"]] = np.nan
    a, cols = blocks.attach(held, [name])
    b, _ = blocks.attach_as_trained(live, [name], card=card.to_numpy())
    pd.testing.assert_frame_equal(a.loc[card, cols].astype(float), b.loc[card, cols].astype(float), rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# D8: the price's expectation by code and handicap
# ---------------------------------------------------------------------------

def _races(days, codes, field=4):
    """One race a day a code: every runner at 4.0; in a chase the last two do not finish."""
    rows = []
    for d in range(days):
        for rt in codes:
            for g in range(field):
                pos = np.nan if "Chase" in rt and g >= field - 2 else g + 1.0
                rows.append(dict(raceid=f"{d}{rt}", race_date=pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                                 race_time="2.00", track="York", horse_name=f"{rt}{d % 7}{g}", race_type=rt, surface_type="Turf",
                                 number_of_runners=field, bfsp=4.0, placing_numerical=pos))
    return pd.DataFrame(rows)


def test_d8_no_code_or_handicap_leans(monkeypatch):
    df = _races(40, ["Handicap", "Handicap Chase", "Maiden"])
    df.loc[(df.race_type == "Maiden") & (df.placing_numerical == 4), "placing_numerical"] = 1.0    # maidens run "better"
    day, race = day_index(df), pd.Series(pd.factorize(df.raceid)[0])
    # mean positions: handicap 0.5, chase (1 + 2/3) / 4 = 0.4167, maiden (1 + 2/3 + 1/3 + 1) / 4 = 0.75; pooled 0.5556
    late = (df.race_date >= "2024-02-01").to_numpy()
    for setting, want in (("1130", {"Handicap": -0.0556, "Handicap Chase": -0.1389, "Maiden": 0.1944}),
                          ("1224", {"Handicap": 0.0, "Handicap Chase": 0.0, "Maiden": 0.0})):
        monkeypatch.setenv(FLAG, setting)
        s, nfp = _resid.price_residual(df, day, race)
        for rt, w in want.items():
            assert s[late & (df.race_type == rt)].mean() == pytest.approx(w, abs=1e-4), (setting, rt)
    # a thin cell reads the price step alone: day 11 has 44 chasers behind it, day 14 has 56
    early = lambda d: s[((day == day.min() + d) & (df.race_type == "Handicap Chase")).to_numpy()].mean()    # noqa: E731
    assert early(11) == pytest.approx(-0.1389, abs=1e-4) and early(14) == pytest.approx(0.0, abs=1e-9)


def test_d8_the_tables_non_handicap_is_its_own_kind(on):
    # "Non-Handicap" holds the word handicap: read as one, its winners would lean on the handicappers' expectation
    df = _races(40, ["Handicap", "Maiden", "Non-Handicap"])
    df.loc[(df.race_type == "Non-Handicap") & (df.placing_numerical == 4), "placing_numerical"] = 1.0
    df.loc[(df.race_type == "Maiden") & (df.placing_numerical == 4), "placing_numerical"] = np.nan      # the same 0
    df.loc[(df.race_type == "Maiden") & (df.placing_numerical == 1), "placing_numerical"] = np.nan
    s, _ = _resid.price_residual(df, day_index(df), pd.Series(pd.factorize(df.raceid)[0]))
    late = (df.race_date >= "2024-02-01").to_numpy()
    for rt in ("Handicap", "Maiden", "Non-Handicap"):
        assert s[late & (df.race_type == rt)].mean() == pytest.approx(0.0, abs=1e-9), rt


def test_d8_reaches_the_market_metrics_position_record_only(monkeypatch):
    df = _races(40, ["Handicap", "Handicap Chase"])
    df["mr_lshare"] = 0.1 * (df["placing_numerical"].fillna(4) - 2)
    for c in market_metrics.READS:
        if c not in df:
            df[c] = np.nan
    got = {}
    for v in ("1130", "1224"):
        monkeypatch.setenv(FLAG, v)
        got[v] = market_metrics.build(df)
    moved = {c for c in market_metrics.FEATURES if not got["1130"][c].equals(got["1224"][c])}
    assert moved and moved <= {"mm_n_l1", "mm_n_m3", "mm_n_bayes", "mm_n_ss", "mm_n_t", "mm_deliver"}


# ---------------------------------------------------------------------------
# D5: the connections rating
# ---------------------------------------------------------------------------

def test_d5_a_new_name_starts_with_the_new_names():
    # one day: rider 0 has 60 rides at +1, rider 1 ten at -1; the next day riders 0, 1 and a first-ever rider 2
    day = np.r_[np.zeros(70, int), np.ones(3, int)]
    jk = np.r_[np.zeros(60, int), np.ones(10, int), [0, 1, 2]]
    r = np.r_[np.ones(60), -np.ones(10), [np.nan] * 3]
    none = np.full(73, -1)
    p, R = cr.PRIOR_VAR["m"], cr.NOISE["m"]
    many, few = 60 / (60 + R / p), -10 / (10 + R / p)               # 0.7059, -0.2857: the posterior means by hand
    (_, _, m, _), _ = cr._filter(day, none, jk, r, "m")
    np.testing.assert_allclose(m[-3:], [many, few, 0.0], atol=1e-3)                     # as served: 0, above rider 1
    (_, _, m, sd), _ = cr._filter(day, none, jk, r, "m", thin_start=True)
    np.testing.assert_allclose(m[-3:], [many, few, few], atol=1e-3)                     # the only rider under 50 rides
    assert sd[-1] == pytest.approx(np.sqrt(p))


def _yards(seed=0, days=300):
    """Nobody has an effect: a horse with no reading runs 0.8 under its rating, one with 5 or more 0.15 under; yard A has
    many of the first, yard B few. One race a day of ten."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        for g in range(10):
            yard = "A" if g < 5 else "B"
            new = rng.random() < (0.5 if yard == "A" else 0.05)
            rows.append(dict(raceid=str(d), race_date=pd.Timestamp("2024-01-01") + pd.Timedelta(days=d), race_time="2.00",
                             track="York", horse_name=f"{d}{g}", race_type="Handicap", surface_type="Turf", trainer=yard,
                             jockey_name=f"j{int(rng.integers(0, 8))}", number_of_runners=10, bfsp=10.0,
                             placing_numerical=float(g + 1), mr_n=0.0 if new else 6.0, mr_lshare=0.8 if new else 0.15))
    df = pd.DataFrame(rows)
    for c in cr.READS:
        if c not in df:
            df[c] = np.nan
    df.loc[df.index[-1], ["trainer", "jockey_name"]] = ["first yard", "first rider"]
    return df


def test_d5_the_market_half_does_not_rate_who_holds_new_horses(monkeypatch):
    df = _yards()
    monkeypatch.setenv(FLAG, "1130")
    o = cr.build(df).tail(10)
    a, b = o.loc[o.trainer == "A", "cr_tr_m"].iloc[0], o.loc[o.trainer == "B", "cr_tr_m"].iloc[0]
    assert a < b - 0.2 and o["cr_sum_m"].iloc[-1] == 0.0 and o["cr_sum_m_z"].iloc[-1] == o["cr_sum_m_z"].max() > 1.0
    monkeypatch.setenv(FLAG, "1224")
    o = cr.build(df).tail(10)
    np.testing.assert_allclose(o[["cr_tr_m", "cr_jk_m", "cr_sum_m"]].to_numpy(float), 0.0, atol=1e-9)


def test_d5_the_figure_half_does_not_rate_who_holds_improvers(monkeypatch):
    # every horse gains 6 lb a run on its own mean when 2, nothing when 5; yard A has the two-year-olds
    rows = []
    for h in range(400):
        yard = "A" if h % 2 else "B"
        for k in range(3):
            rows.append(dict(raceid=f"{h // 8}{k}", race_date=pd.Timestamp("2024-01-01") + pd.Timedelta(days=h // 8 * 2 + 30 * k),
                             race_time="2.00", track="York", horse_name=f"h{h}", race_type="Handicap", surface_type="Turf",
                             trainer=yard, jockey_name=f"j{h % 7}", number_of_runners=8, bfsp=8.0, placing_numerical=h % 8 + 1.0,
                             horse_age=2 if yard == "A" else 5, fig=6.0 * k if yard == "A" else 0.0, mr_n=k, mr_lshare=0.0))
    df = pd.DataFrame(rows).sort_values("race_date", ignore_index=True)
    monkeypatch.setattr(cr._tf, "figures", lambda d: {"fig": d["fig"].to_numpy(float)})
    end = df["race_date"] == df["race_date"].max()
    monkeypatch.setenv(FLAG, "1130")
    o = cr.build(df)[end]
    assert o.loc[o.trainer == "A", "cr_tr_f"].mean() > o.loc[o.trainer == "B", "cr_tr_f"].mean() + 3.0
    monkeypatch.setenv(FLAG, "1224")
    o = cr.build(df)[end]
    assert o.loc[o.trainer == "A", "cr_tr_f"].mean() == pytest.approx(o.loc[o.trainer == "B", "cr_tr_f"].mean(), abs=0.05)


# ---------------------------------------------------------------------------
# D13: the bookings
# ---------------------------------------------------------------------------

def test_d13_an_unknown_rider_reads_as_the_riders_new_like_him(monkeypatch):
    # every ride reads -0.6; thirty riders of twenty rides each; then a race of 29 of them and one never seen
    rows = [dict(race_date=pd.Timestamp("2024-01-01") + pd.Timedelta(days=d), horse_name=f"h{j}", jockey_name=f"j{j}",
                 trainer=f"t{j}", mkt=-0.6) for d in range(20) for j in range(30)]
    rows += [dict(race_date=pd.Timestamp("2024-02-01"), horse_name=f"h{j}", jockey_name=f"j{j}" if j else "new",
                  trainer=f"t{j}" if j else "new", mkt=np.nan) for j in range(30)]
    df = pd.DataFrame(rows)
    monkeypatch.setattr(bookings, "run_measures", lambda d: {"mkt": d["mkt"].to_numpy(float)})
    monkeypatch.setenv(FLAG, "1130")
    o = bookings.build(df).tail(30)
    assert o["bk_jk_mkt"].iloc[0] == 0.0 and o["bk_jk_mkt"].iloc[1] < -0.2 and o["bk_jk_upgrade"].iloc[0] > 0.05
    monkeypatch.setenv(FLAG, "1224")
    o = bookings.build(df).tail(30)
    np.testing.assert_allclose(o[["bk_jk_mkt", "bk_tr_mkt"]].to_numpy(float), -0.6, atol=1e-9)
    # his upgrade is against how the last three rides stood: all at -0.6 too
    assert o["bk_jk_upgrade"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_d13_the_prior_is_the_stages_mean(on):
    # 40 earlier runs by thin names at -1, 40 by established ones at 0.2
    day = np.r_[np.zeros(80, int), [1, 1, 1]]
    held = np.r_[np.full(40, 5.0), np.full(40, 200.0), [0.0, 100.0, 300.0]]
    got = bookings._prior(day, np.r_[np.full(40, -1.0), np.full(40, 0.2), [np.nan] * 3], held, 180.0)
    np.testing.assert_allclose(got[-3:], [-1.0, -0.4, 0.2])         # nobody in the middle band yet: everyone's mean


# ---------------------------------------------------------------------------
# D8 in the placement block: the yard's moves and the cycle
# ---------------------------------------------------------------------------

def _trips():
    """Yards X and Y step horses up from 5f to 8f; X's movers win, Y's are last; the last day Z, with no record, does too."""
    rows, d0 = [], pd.Timestamp("2024-01-01")
    for w in range(30):
        for k, trip in enumerate((5.0, 8.0)):
            for g, yard in enumerate(("X", "X", "Y", "Y")):
                rows.append(dict(raceid=f"{w}{k}", race_date=d0 + pd.Timedelta(days=w + 40 * k), race_time="2.00", track="York",
                                 horse_name=f"{w}{g}", trainer=yard, prize_money=5000.0, official_rating=70.0, dist_furlongs=trip,
                                 placing_numerical=g + 1.0, number_of_runners=4, bfsp=4.0, race_type="Handicap", surface_type="Turf"))
    rows = rows[:-4]                                                # the last week's horses have run at 5f only
    last = pd.DataFrame([{**r, "raceid": "L", "race_date": d0 + pd.Timedelta(days=75), "trainer": t, "placing_numerical": np.nan,
                          "bfsp": np.nan} for r, t in zip(rows[-4:], ("X", "Y", "Z", "X"))])
    last["dist_furlongs"] = [8.0, 8.0, 8.0, 5.0]                    # three step up, one stays at 5f
    return pd.concat([pd.DataFrame(rows), last], ignore_index=True)


def test_a_yards_move_is_read_against_every_yards(on):
    o = pl.build(_trips()).tail(4)["pl_tr_trip_up_s"].to_numpy(float)
    assert o[0] > 0.2 and o[1] == pytest.approx(-o[0], abs=0.02)    # X's movers do well, Y's badly
    assert o[2] == 0.0 and np.isnan(o[3])                           # Z has no record: ordinary; no move: no reading


def test_a_cycle_reading_is_against_the_other_stages_and_shrunk(monkeypatch):
    # the review's toy: a win first time out, last second time out; now first run back
    horse = [("2025-01-01", 1.0), ("2025-01-20", 4.0), ("2025-06-01", np.nan)]
    bg = [dict(horse_name=f"z{i}{g}", race_date=pd.Timestamp("2024-10-01") + pd.Timedelta(days=i), placing_numerical=g + 1.0)
          for i in range(30) for g in range(4)]
    df = pd.DataFrame(bg + [dict(horse_name="a", race_date=pd.Timestamp(d), placing_numerical=p) for d, p in horse])
    df["raceid"] = df["race_date"].astype(str)
    df = df.assign(race_time="2.00", track="York", trainer="t", prize_money=5000.0, official_rating=70.0, dist_furlongs=8.0,
                   number_of_runners=4, bfsp=4.0, race_type="Handicap", surface_type="Turf")
    monkeypatch.setenv(FLAG, "1130")
    assert pl.build(df)["pl_cycle_s"].iloc[-1] == pytest.approx(0.5, abs=0.02)
    monkeypatch.setenv(FLAG, "1224")
    assert pl.build(df)["pl_cycle_s"].iloc[-1] == pytest.approx(1.0 / 11.0, abs=0.003)       # (1 - 0) x 1 / (1 + 10)


# ---------------------------------------------------------------------------
# D9: the pedigree
# ---------------------------------------------------------------------------

def _pedigree(nh=120, rounds=10, field=10, seed=0, m=0.0, first=0):
    """Horses in rounds a fortnight apart; the market residual of every run is `m` (the review's toy.py)."""
    rng = np.random.default_rng(seed)
    who = [dict(horse_name=f"h{i}", stallion=f"s{i % 6}", dam=f"d{i // 3}", dam_stallion=f"g{(i // 3) % 5}") for i in range(nh)]
    rows = []
    for r in range(rounds):
        order = rng.permutation(nh)
        for k in range(0, nh, field):
            pos, bsp = rng.permutation(field) + 1.0, 1.0 / rng.dirichlet(np.ones(field) * 3).clip(0.005)
            for j, i in enumerate(order[k:k + field]):
                rows.append(dict(who[i], raceid=f"{r}|{k}", race_date=pd.Timestamp("2022-01-01") + pd.Timedelta(days=14 * r),
                                 race_time=f"{k}", track="York", bfsp=bsp[j], placing_numerical=pos[j], number_of_runners=field,
                                 dist_furlongs=8.0, going_description="Good", race_type="Handicap", surface_type="Turf",
                                 horse_age=4, career_runs=r + first))
    df = pd.DataFrame(rows)
    inv = 1.0 / df["bfsp"]
    df["mr_lshare"] = np.log(field * inv / inv.groupby(df["raceid"]).transform("sum")) - m
    for c in pb.READS:
        if c not in df:
            df[c] = np.nan
    return df


M = [c for c in pb.FEATURES if c.endswith("_m") and not c.endswith("_sd")]


def test_d9_with_nothing_to_learn_a_record_does_not_count_runs(monkeypatch):
    df = _pedigree(m=-0.3)
    monkeypatch.setenv(FLAG, "1130")
    o = pb.build(df).groupby("career_runs")[["pb_sire_m", "pb_ped_unexp_m"]].mean()
    assert o["pb_sire_m"].iloc[0] == 0.0 and o["pb_sire_m"].iloc[-1] < -0.2 and o["pb_ped_unexp_m"].iloc[1] < -0.03
    monkeypatch.setenv(FLAG, "1224")
    np.testing.assert_allclose(pb.build(df)[M].to_numpy(float), 0.0, atol=1e-9)


def test_d9_a_horses_own_runs_are_in_none_of_its_relations(on):
    df = _pedigree().assign(bfsp=10.0)
    last = df["race_date"].max()
    mine = df["horse_name"] == "h10"
    q = mine & (df["race_date"] == last)
    a = pb.build(df)
    own = df.copy()
    own.loc[mine & (df["race_date"] < last), "mr_lshare"] -= 1.0
    # only through the centring (the mean of all 120 runners at that count): 1/120 a run, not 1 in its own record
    moved = (pb.build(own).loc[q, M] - a.loc[q, M]).abs().to_numpy(float).max()
    assert moved < 0.02
    # a sibling's runs do move them
    sib = df.copy()
    sib.loc[(df["horse_name"] == "h9") & (df["race_date"] < last), "mr_lshare"] -= 1.0
    assert (pb.build(sib).loc[q, "pb_dam_m"] - a.loc[q, "pb_dam_m"]).iloc[0] > 0.2
    # the counts by hand: 40 foals of 6 sires, 20 a sire, nine earlier rounds: 19 others; two others of the dam
    n = 2.0 ** (-14.0 * np.arange(1, 10) / pb.HALF)
    usable = n[:-1].sum()                                           # the first round has nothing earlier to be read against
    assert a.loc[q, "pb_sire_n"].iloc[0] == pytest.approx(19 * usable, rel=0.03)
    assert a.loc[q, "pb_dam_n"].iloc[0] == pytest.approx(2 * usable, rel=0.03)


def test_d9_a_debut_is_the_careers_first_run(on):
    df = _pedigree(rounds=6)
    debuts = pb.build(df)["pb_sire_debut_m"].to_numpy(float)
    older = _pedigree(rounds=6, first=5)                            # the same runs by horses of five runs before the data
    late = older["career_runs"] == 10
    o = pb.build(older)
    np.testing.assert_allclose(o.loc[late, "pb_sire_debut_m"], o.loc[late, "pb_sire_m"], atol=1e-12)    # no debut held
    assert np.isfinite(debuts).all()


def test_d9_two_mares_of_one_name_are_two_dams(on):
    df = _pedigree()
    apart = df.copy()
    apart.loc[apart["dam"] == "d21", "mr_lshare"] -= 1.0
    same = apart.copy()
    same.loc[same["dam"].isin(["d20", "d21"]), "dam"] = "one name"
    q = (df["dam"] == "d20") & (df["race_date"] == df["race_date"].max())
    np.testing.assert_allclose(pb.build(same).loc[q, "pb_dam_m"], pb.build(apart).loc[q, "pb_dam_m"], atol=1e-12)


def test_d9_the_prior_strength_counts_foals():
    rng = np.random.default_rng(4)
    dams, foals, runs = 800, 4, 12

    def draw(sd_dam, sd_foal, sd_run):
        dam = np.repeat(np.arange(dams), foals * runs)
        foal = np.repeat(np.arange(dams * foals), runs)
        v = rng.normal(0, sd_dam, dams)[dam] + rng.normal(0, sd_foal, dams * foals)[foal] + rng.normal(0, sd_run, len(dam))
        return dam, foal, v
    every = np.ones(dams * foals * runs, bool)
    # K a run = 0.64 / 0.04 = 16; K a foal's repeated runs = 0.16 / 0.04 = 4; the horse's own 0.64 / 0.16 = 4
    k, k_foal, own, sd = pb._fit_nested(*draw(0.2, 0.4, 0.8), every, 8.0)
    assert k == pytest.approx(16, rel=0.35) and k_foal == pytest.approx(4, rel=0.35)
    assert own == pytest.approx(4, rel=0.1) and sd == pytest.approx(0.8, rel=0.02)
    # the review's toy: no dam effect. A dam of 4 foals x 12 runs keeps almost nothing (0.83 of it by runs alone)
    k, k_foal, _, _ = pb._fit_nested(*draw(0.0, 0.4, 0.8), every, 8.0)
    n = foals * runs
    assert n / (n + k + k_foal * runs) < 0.2
    # too few to fit: the default, and no foal term
    assert pb._fit_nested(np.zeros(20, int), np.arange(20), rng.normal(size=20), np.ones(20, bool), 8.0)[:2] == (8.0, 0.0)


def test_d9_the_foal_term_reads_the_average_foals_runs(on, monkeypatch):
    # a dam of three: one foal ran 6 times, one twice; seen from the third, 8 runs, (36 + 4) / 8 = 5 a foal; K 2 + 3 x 5
    monkeypatch.setattr(pb, "_fit_nested", lambda *a: (2.0, 3.0, 1.0, 1.0))
    monkeypatch.setattr(pb, "HALF", 1e9)
    df = _pedigree(rounds=9).assign(bfsp=10.0)
    df = df[~((df["horse_name"] == "h1") & (df["career_runs"] >= 3)) & ~((df["horse_name"] == "h0") & (df["career_runs"] >= 7))]
    o = pb.build(df.reset_index(drop=True))
    q = (o["horse_name"] == "h2") & (o["career_runs"] == 8)
    assert o.loc[q, "pb_dam_n"].iloc[0] == pytest.approx(8.0)       # round 0 has no reading: rounds 1-6 and 1-2
    k = 2.0 + 3.0 * 5.0
    assert o.loc[q, "pb_dam_s_sd"].iloc[0] == pytest.approx(np.sqrt(k / (2.0 * (8.0 + k))))


def test_d9_improvement_is_beyond_what_any_horse_gains(monkeypatch):
    df = _pedigree(rounds=9)
    df["fig"] = 3.0 * df["career_runs"]                             # every horse gains the same: nothing to learn
    monkeypatch.setattr(pb._tf, "figures", lambda d: {"fig": d["fig"].to_numpy(float)})
    end = df["career_runs"] == 8
    monkeypatch.setenv(FLAG, "1130")
    assert pb.build(df).loc[end, "pb_sire_impr"].min() > 1.0
    monkeypatch.setenv(FLAG, "1224")
    np.testing.assert_allclose(pb.build(df).loc[end, ["pb_sire_impr", "pb_dam_impr"]].to_numpy(float), 0.0, atol=1.0)


def test_d9_a_spread_of_one_run_is_not_that_run(monkeypatch):
    df = _pedigree(rounds=5).assign(bfsp=10.0)
    df.loc[df["horse_name"] == "h119", "stallion"] = "new sire"
    df = df[(df["horse_name"] != "h119") | (df["career_runs"] == 1)]
    df = pd.concat([df, df[df["horse_name"] == "h0"].tail(1).assign(horse_name="x", stallion="new sire", dam="xx", career_runs=0,
                                                                   race_date=pd.Timestamp("2022-04-01"), raceid="x")],
                   ignore_index=True)
    day = day_index(df)
    out = {}
    for v in ("1130", "1224"):
        monkeypatch.setenv(FLAG, v)
        s, _ = _resid.price_residual(df, day, pd.Series(pd.factorize(df["raceid"])[0]))
        one = abs(s[df.index[df["horse_name"] == "h119"][0]])
        out[v] = pb.build(df)["pb_sire_ss"].iloc[-1]
    assert out["1130"] == pytest.approx(one)
    usual = np.sqrt(np.nanmean(s[:-1] ** 2))
    k = pb.K_DEFAULT["sire"]
    assert out["1224"] == pytest.approx(np.sqrt((one ** 2 + k * usual ** 2) / (1 + k)), rel=0.02)

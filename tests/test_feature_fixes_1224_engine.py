"""The 24 Dec 2026 review's repairs in the metrics engine (model/feature_fixes.py, ASHCROFT_FEATURE_FIXES=1224): D2 the
prize columns, D7 the weight before the claim, D16 a time of 0, D18 runs counted by day and form_delta, and the
shrinkage of the jockeys' and yards' rates. Off, and at 1130, every column is what it was; on, the review's own
examples read as they should, nothing of a day's results enters that day, and the card reads as the table does.

Toy frames test mechanics only; nothing here is trained or evaluated for use.
"""
import numpy as np
import pandas as pd
import pytest

from model import blocks, custom_metrics as cm, feature_fixes
from model.bfsp_features import build_context_features
from model.custom_metrics import CustomMetricsEngine
from model.feature_fixes import CARD_ROW, FLAG, REVIEW
from tests.test_feature_blocks import FLIP_DAY, KEY, LEAK_ATOL, _blanked, _history, _scrambled

PRIZE = ["RACE_WPMRF"] + [f"{m}{w}" for m in ("WPMRF", "PMW") for w in (3, 5, 10)]
WEIGHT = ["weight_vs_avg", "weight_vs_min", "weight_range", "weight_change_lr", "pounds_num"]
COUNTS = ["totaljockeyrides", "totalLRPjockeyindex", "trainerpaceindex", "jockeypaceindex", "horse_track_runs",
          "horse_track_win_rate"]
RATES = [f"{e}_{f}" for e in ("trainer", "jockey") for f in ("track_runs", "track_win_rate", "form_delta")]
JOCKEY = ["preracejockeycareerWIV", "preracejockeycareerWAX", "preracejockeycareerWOA"]
SPEED = ["preracehorsecareerRSR", "LR_RSR", "LR3_RSR", "LR5_RSR", "best_RSR", "RSR_gap", "SFI", "SFI_3"]
RANKS = ["rWPMRF3", "rPMW3", "rWeightVsAvg", "jockeyWIVrank", "jockeyWAXrank", "jockeyWOArank", "jockeyLRIrank", "rRSR"]
TOUCHED = PRIZE + WEIGHT + COUNTS + RATES + JOCKEY + SPEED + RANKS


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(FLAG, REVIEW)


@pytest.fixture()
def off(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)


def _claims(h: pd.DataFrame) -> pd.DataFrame:
    """The synthetic history with claims on some rides and a few times recorded as 0."""
    rng = np.random.default_rng(3)
    h = h.copy()
    h["jockeys_claim"] = rng.choice([0, 0, 0, 3, 5, 7], len(h))
    race = h.groupby(["race_date", "track", "race_time"]).ngroup()
    h.loc[race % 17 == 0, "comptime_numeric"] = 0.0
    return h


def _build(h: pd.DataFrame) -> pd.DataFrame:
    return build_context_features(CustomMetricsEngine().calculate_all(h))


# ---------------------------------------------------------------------------
# the switch off, and at 1130: what it was
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [None, "1130"])
def test_off_and_at_1130_every_touched_column_is_the_old_formula(value, monkeypatch):
    """No repair's code runs, and the touched columns are the formulas as they stood, exactly."""
    monkeypatch.delenv(FLAG, raising=False)
    if value:
        monkeypatch.setenv(FLAG, value)

    def never(*a, **k):
        raise AssertionError("a 1224 repair ran with the switch off")
    for f in ("published_weight", "_run_worth", "_past_year", "_jockey_prior", "_strike_rates"):
        monkeypatch.setattr(cm, f, never)
    d = _build(_claims(_history()))

    same = lambda got, want, name: np.testing.assert_array_equal(            # noqa: E731
        np.asarray(d[got] if isinstance(got, str) else got, float), np.asarray(want, float), err_msg=name)
    lb = pd.to_numeric(d["pounds"])
    race = d.groupby("raceid")
    same("pounds_num", lb, "pounds_num")
    same("weight_vs_avg", lb - lb.groupby(d["raceid"]).transform("mean"), "weight_vs_avg")
    same("RACE_WPMRF", race["prize_money"].transform("sum"), "RACE_WPMRF")
    same("PMW_raw", d["prize_money"].fillna(0) / 100.0 * d["RB"].fillna(0) ** 2, "PMW_raw")
    same("preracejockeycareerWOA", d["preracejockeycareerWAX"], "WOA")

    h = d.sort_values(["horse_name", "race_date"])                           # a horse runs once a day
    hg = h.groupby("horse_name")
    same(h["weight_change_lr"], h["pounds_num"] - hg["pounds_num"].shift(1), "weight_change_lr")
    for name, src in (("WPMRF3", "prize_money"), ("PMW3", "PMW_raw")):
        lag = pd.DataFrame({i: hg[src].shift(i) for i in (1, 2, 3)})
        w = np.array([1.0, 0.5, 1 / 3])
        same(h[name], (lag.fillna(0) * w).sum(axis=1) / (lag.notna().astype(float) * w).sum(axis=1).replace(0, np.nan), name)
    for key, col in ((["trainer", "track"], "trainer_track_runs"), (["jockey_name", "track"], "jockey_track_runs"),
                     (["jockey_name"], "totaljockeyrides")):                 # counted by row: 0, 1, 2 ... in each group
        n = d.sort_values(key + ["race_date", col]).groupby(key)
        same(n[col].transform("max"), n[col].transform("size") - 1, col)
        same(d.sort_values(key + [col])[col], d.sort_values(key + [col]).groupby(key).cumcount(), col)
    for e, c in (("trainer", "trainer"), ("jockey", "jockey_name")):
        wins = cm._lag_cumsum(d, [c, "track"], "won")
        same(f"{e}_track_win_rate", wins / d[f"{e}_track_runs"].replace(0, np.nan), f"{e}_track_win_rate")
        same(f"{e}_form_delta", d[f"{e}_sr_14d"] - d[f"prerace{e}careerWIV"], f"{e}_form_delta")
    xwin = cm._lag_cumsum(d, "jockey_name", "xWINRAND").replace(0, np.nan)
    # the last bit of a sum of 1/N depends on the order of the rows, which the engine sorts anew at each step
    np.testing.assert_allclose(d["preracejockeycareerWIV"], d["preracejockeycareerWins"] / xwin, rtol=1e-13)
    np.testing.assert_allclose(d["preracejockeycareerWAX"], cm._lag_expand_mean(d, "jockey_name", "WAX_raw"), atol=1e-13)
    assert d["RSR"].max() == 100.0                                           # the time of 0, as it was read


def test_no_column_is_added_dropped_or_renamed(monkeypatch):
    h = _claims(_history(n_days=12))
    monkeypatch.delenv(FLAG, raising=False)
    old = list(_build(h).columns)
    monkeypatch.setenv(FLAG, REVIEW)
    assert list(_build(h).columns) == old


# ---------------------------------------------------------------------------
# nothing of the day's own results; the card as the table
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def frames():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(FLAG, REVIEW)
        mod = blocks.load("expected_time")
        for name in blocks.build_order(["expected_time"]):
            for const, v in getattr(blocks.load(name), "TEST_REACH", {}).items():
                mp.setattr(blocks.load(name), const, v)
        base = _claims(_history())
        # the 06:00 card: the day's rows as printed (before the claim), no result, nothing after them
        card = _blanked(base[base["race_date"] <= FLIP_DAY])
        today = card["race_date"] == FLIP_DAY
        card.loc[today, "pounds"] += card.loc[today, "jockeys_claim"]
        card[CARD_ROW] = np.where(today, 1.0, np.nan)

        def run(f):
            d = _build(f)
            is_card = (d["race_date"] == FLIP_DAY).to_numpy()
            d, _ = blocks.attach_as_trained(d, ["expected_time"], card=is_card)
            return d.set_index(KEY)[TOUCHED + mod.FEATURES].sort_index().astype(float)
        return {"base": run(base), "scrambled": run(_scrambled(base, np.random.default_rng(5))),
                "blanked": run(_blanked(base)), "card": run(card)}


@pytest.mark.parametrize("change", ["scrambled", "blanked", "card"])
def test_a_days_own_results_move_none_of_its_features(change, frames):
    a = frames["base"].loc[FLIP_DAY]
    b = frames[change].loc[FLIP_DAY]
    assert len(a) == len(b) > 10
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=0, atol=LEAK_ATOL * 1000 if change == "card" else LEAK_ATOL)
    assert a[TOUCHED].notna().any().all(), a.columns[~a.notna().any()].tolist()


def test_later_days_read_the_days_results(frames):
    a, b = (frames[k][frames[k].index.get_level_values(0) > FLIP_DAY] for k in ("base", "scrambled"))
    moved = [c for c in TOUCHED if not np.allclose(a[c], b[c], equal_nan=True)]
    assert {"PMW3", "trainer_track_win_rate", "jockey_form_delta", "preracejockeycareerWIV", "LR_RSR"} <= set(moved)
    assert "RACE_WPMRF" not in moved and "weight_vs_avg" not in moved


# ---------------------------------------------------------------------------
# D2: prize money
# ---------------------------------------------------------------------------

def _race(day, prize, n=11, track="York", tag="", stopped=None, rtype="Handicap"):
    """n runners a length apart; `stopped` adds a runner with that comment and no finishing position."""
    rows = [{"horse_name": f"{tag}{track}{i}", "placing_numerical": float(i), "total_dst_bt": str(i - 1), "comment": "led"}
            for i in range(1, n + 1)]
    if stopped:
        rows.append({"horse_name": "stopped", "placing_numerical": np.nan, "total_dst_bt": "", "comment": stopped})
    d = pd.DataFrame(rows)
    return d.assign(race_date=pd.Timestamp("2025-01-01") + pd.Timedelta(days=day), race_time="2.00", track=track,
                    raceid=f"{track}{day}", number_of_runners=float(n), prize_money=float(prize), dist_furlongs=6.0,
                    race_type=rtype, surface_type="Flat", RB=0.5)


def _worth(races):
    d = pd.concat(races, ignore_index=True)
    d["worth"], d["klass"] = cm._run_worth(d)
    return d


def test_a_races_class_is_its_prize_against_its_own_code_country_and_year(on):
    usual = [_race(i, 5000) for i in range(30)] + [_race(i, 20000, track="Curragh") for i in range(30)]
    d = _worth([_race(-400, 900)] + usual + [_race(40, 10000), _race(41, 20000, track="Curragh"),
                                             _race(42, 5000, rtype="Handicap Chase"), _race(43, np.nan)])
    k = d.groupby("raceid")["klass"].first()
    assert k["York40"] == pytest.approx(np.log(2))          # twice the usual; the GBP900 race 13 months back has gone
    assert k["Curragh41"] == pytest.approx(0.0, abs=1e-12)  # the usual there, whatever its currency
    assert np.isnan(k["York42"])                            # no chase to compare it with
    assert np.isnan(k["York43"]) and np.isnan(k["York29"])  # no prize; 29 races are too few to say


def test_field_size_does_not_make_a_race_richer(on):
    # the review's toy: GBP5,000 for ten runners and GBP10,000 for five both summed to 50,000
    d = pd.concat([_race(i, 5000) for i in range(30)] + [_race(40, 5000, n=10), _race(41, 10000, n=5)])
    out = CustomMetricsEngine()._calc_prize_money(d.assign(horse_name=d["horse_name"] + d["raceid"]))
    k = out.groupby("raceid")["RACE_WPMRF"].agg(["min", "max"])
    assert k.loc["York40"].tolist() == pytest.approx([0.0, 0.0], abs=1e-12)
    assert k.loc["York41"].tolist() == pytest.approx([np.log(2)] * 2)


def test_a_runs_worth_adds_class_and_performance(on):
    d = _worth([_race(i, 5000) for i in range(35)] + [_race(40, 10000, stopped="led, pulled up before last"),
                                                      _race(41, 5000, stopped="fell 2nd, pulled up"),
                                                      _race(42, 5000, stopped="slowly away, no show")])
    size = np.sqrt(10.0)                                    # 11 runners a length apart: 5, 4 ... -5, root mean square
    at = d.set_index(["raceid", "placing_numerical"])["worth"]
    assert at["York40", 1.0] == pytest.approx(np.log(2) + 5 / size)
    assert at["York40", 11.0] == pytest.approx(np.log(2) - 5 / size)       # last in a rich race is not last in a seller
    assert at["York41", 11.0] == pytest.approx(-5 / size - np.log(2) / 36)  # the rich race is now one of the usual 36
    stopped = d[d["horse_name"] == "stopped"].set_index("raceid")["worth"]
    # the ninth and tenth of eleven are 80% and 90% down the field: -3 and -4 lengths
    assert stopped["York40"] == pytest.approx(np.log(2) - 3.5 / size)
    assert np.isnan(stopped["York41"]) and np.isnan(stopped["York42"])     # a fall, and no word of why: no reading


def test_a_pulled_up_run_no_longer_reads_as_no_run(on):
    """The prototype's fault: a win then two pulled up must not read better than a win then two beaten horses."""
    def pmw(after):
        races = [_race(i, 5000, tag=f"{i}-") for i in range(35)]
        for day, pos in ((40, 1.0), (41, after), (42, after), (43, 5.0)):
            r = _race(day, 5000, tag=f"{day}-", stopped="pulled up")
            if np.isfinite(pos):
                r = r[r["horse_name"] != "stopped"]
                r.loc[r["placing_numerical"] == pos, "horse_name"] = "stopped"
            races.append(r)
        out = CustomMetricsEngine()._calc_prize_money(pd.concat(races, ignore_index=True))
        return float(out.loc[(out["horse_name"] == "stopped") & (out["raceid"] == "York43"), "PMW3"].iloc[0])
    size, w = np.sqrt(10.0), 1 + 0.5 + 1 / 3
    assert pmw(np.nan) == pytest.approx((-3.5 / size * 1.5 + 5 / size / 3) / w)
    assert pmw(11.0) < pmw(np.nan) < pmw(5.0)


# ---------------------------------------------------------------------------
# D7: the weight before the claim
# ---------------------------------------------------------------------------

def _weights(pounds, claims, card=None, day="2025-01-01"):
    d = pd.DataFrame({"raceid": day, "race_date": pd.Timestamp(day), "race_time": "2.00", "pounds": pounds,
                      "jockeys_claim": claims, "horse_name": list("abc")[:len(pounds)]})
    return d if card is None else d.assign(**{CARD_ROW: card})


def test_the_weight_is_the_cards_in_training_as_live(on):
    calc = lambda d: CustomMetricsEngine()._calc_weight_differential(d).set_index("horse_name")      # noqa: E731
    table = calc(_weights([128, 131, 126], [5, 0, np.nan]))                 # a 5 lb claimer on a published 133
    card = calc(_weights(["133", "131", "126"], [5, 0, 0], card=1.0))
    for d in (table, card):
        assert d["weight_vs_avg"].tolist() == [3.0, 1.0, -4.0]              # after the claim he read second top
        assert d["weight_vs_min"].tolist() == [7.0, 5.0, 0.0] and d["weight_range"].tolist() == [7.0] * 3
    # last run in the table with a 5 lb claim, today on the card at the same published weight: no change
    two = pd.concat([_weights([128, 131, 126], [5, 0, 0]), _weights([133, 131, 126], [0, 0, 0], 1.0, "2025-01-20")],
                    ignore_index=True)
    out = CustomMetricsEngine()._calc_weight_differential(two)
    assert out.loc[out[CARD_ROW] == 1, "weight_change_lr"].tolist() == [0.0, 0.0, 0.0]


def test_the_weight_off_is_as_recorded(off):
    out = CustomMetricsEngine()._calc_weight_differential(_weights([128, 131, 126], [5, 0, 0], card=0.0))
    assert out["weight_vs_min"].tolist() == [2.0, 5.0, 0.0]


@pytest.mark.parametrize("value, want", [("1130", 128.0), (REVIEW, 133.0)])
def test_expected_time_and_the_context_read_the_same_weight(value, want, monkeypatch):
    from model.blocks import expected_time as et
    monkeypatch.setenv(FLAG, value)
    h = _history(n_days=3).assign(pounds=128, jockeys_claim=5)
    assert build_context_features(h.copy())["pounds_num"].unique().tolist() == [want]
    assert et.inputs(h)[0]["weight"].unique().tolist() == [want]
    assert "jockeys_claim" in et.READS and et.CARD_FLAG == CARD_ROW


# ---------------------------------------------------------------------------
# D16: a time of 0
# ---------------------------------------------------------------------------

def _times(times):
    return pd.DataFrame({"raceid": [f"r{i}" for i in range(len(times))], "race_time": "2.00", "track": "York",
                         "race_date": pd.date_range("2025-01-01", periods=len(times)), "dist_furlongs": 6.0,
                         "going_description": "Good", "comptime_numeric": times, "horse_name": "a"})


def test_a_time_of_zero_is_missing(on, monkeypatch):
    d = _times([72.0] * 5 + [0.0] + [72.0] * 3)
    got = CustomMetricsEngine()._calc_speed_figures(d.copy())
    assert np.isnan(got["RSR"][5]) and got["RSR"][6:].tolist() == [0.0, 0.0, 0.0]
    assert got["best_RSR"].iloc[-1] == 0.0
    monkeypatch.setenv(FLAG, "1130")                        # as it was: the fastest race ever run, and the standard with it
    was = CustomMetricsEngine()._calc_speed_figures(d.copy())
    assert was["RSR"][5] == 100.0 and was["RSR"][6] == pytest.approx(-20.0) and was["best_RSR"].iloc[-1] == 100.0


# ---------------------------------------------------------------------------
# D18: runs counted by day; form_delta
# ---------------------------------------------------------------------------

def _rows(day, name, won, track="York", n=1, col="trainer"):
    d = pd.DataFrame({"race_date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=day), "race_time": "2.00", "track": track,
                      "raceid": f"{track}{day}", "won": np.broadcast_to(np.asarray(won, float), (n,)), "trainer": "T",
                      "jockey_name": "J", "NFP": 0.5, "horse_name": [f"h{day}{name}{i}" for i in range(n)]})
    d[col] = name
    return d


def _last_day(d):
    return d[d["race_date"] == d["race_date"].max()]


def test_todays_other_runners_are_not_losers(on, monkeypatch):
    # the review's toy: one winner from one earlier runner, three runners today
    d = pd.concat([_rows(0, "A", 1), _rows(1, "A", 0, n=3)], ignore_index=True)
    monkeypatch.setenv(FLAG, "1130")
    was = CustomMetricsEngine()._calc_track_preference(d.copy())
    assert sorted(was["trainer_track_win_rate"].dropna()) == pytest.approx([1 / 3, 0.5, 1.0])
    monkeypatch.setenv(FLAG, REVIEW)
    got = CustomMetricsEngine()._calc_track_preference(d.copy()).sort_values("race_date")
    n = 2 ** (-1 / 730)
    own = (n + 20 * 0.1) / (n + 20)                         # the yard's rate, pulled to 10%; its rate here, to that
    assert got["trainer_track_win_rate"].tolist()[1:] == pytest.approx([(n + 20 * own) / (n + 20)] * 3)
    assert got["trainer_track_runs"].tolist() == pytest.approx([0.0, n, n, n])
    assert np.isnan(got["trainer_track_win_rate"].iloc[0])  # a yard with no earlier run has no rate


def test_a_course_with_no_record_reads_the_names_own_rate(on):
    d = pd.concat([_rows(0, "J1", [1, 0, 0, 0], n=4, col="jockey_name"), _rows(1, "J1", 0, "Ayr", col="jockey_name")],
                  ignore_index=True)
    got = CustomMetricsEngine()._calc_track_preference(d).set_index("track").loc["Ayr"]
    n = 4 * 2 ** (-1 / 730)
    assert got["jockey_track_runs"] == 0.0
    assert got["jockey_track_win_rate"] == pytest.approx((n / 4 + 2) / (n + 20))


def test_the_jockey_and_pace_indices_do_not_fall_through_a_card(on, monkeypatch):
    # the review's toys: ten earlier runners all at EPF 3, five today: 3.00, 2.73, 2.50, 2.31, 2.14 by row
    d = pd.concat([_rows(0, "A", 0, n=10), _rows(1, "A", 0, n=5)], ignore_index=True)
    d = d.assign(EPF=3.0, EPF_expected=3.0, number_of_runners=10.0)
    pace = lambda: CustomMetricsEngine()._calc_pace(d.copy())["trainerpaceindex"].dropna().round(2)      # noqa: E731
    assert pace().tolist() == [3.0] * 5
    monkeypatch.setenv(FLAG, "1130")
    assert sorted(pace(), reverse=True) == [3.0, 2.73, 2.5, 2.31, 2.14]
    # a rider's index: four earlier rides on last-time winners, four today
    j = pd.concat([_rows(0, "A", 1, n=4), _rows(1, "A", 0, n=4), _rows(2, "A", 0, n=4)], ignore_index=True)
    j["horse_name"] = [f"h{i % 4}" for i in range(12)]
    j["placed"], j["placing_numerical"] = j["won"], np.where(j["won"] == 1, 1.0, 9.0)
    index = lambda: _last_day(CustomMetricsEngine()._calc_lrp(j.copy()))                                  # noqa: E731
    by_row = index()["totalLRPjockeyindex"]
    assert by_row.nunique() == 4
    monkeypatch.setenv(FLAG, REVIEW)
    assert index()["totalLRPjockeyindex"].tolist() == pytest.approx([4 * 17.41 / 8 * 10] * 4)
    assert index()["totaljockeyrides"].tolist() == [8.0] * 4


def test_form_delta_is_the_recent_wins_above_the_names_own_rate(on, monkeypatch):
    # the review's toy: two yards running at their own rates, 10% and 20%, read -0.90 and -1.80
    def yard(name, wins):
        return [_rows(i, name, [1.0] * wins + [0.0] * (10 - wins), n=10) for i in range(400)] + [_rows(400, name, 0)]
    d = pd.concat(yard("A", 1) + yard("B", 2) + [_rows(400, "New", 0)], ignore_index=True)
    d["preracetrainercareerWIV"] = d["trainer"].map({"A": 1.0, "B": 2.0})
    d["preracejockeycareerWIV"] = 1.0
    last = lambda: _last_day(CustomMetricsEngine()._calc_hot_form(d.copy())).set_index("trainer")["trainer_form_delta"]    # noqa: E731
    got = last()
    assert got["A"] == pytest.approx(0.0, abs=1e-9) and got["B"] == pytest.approx(0.0, abs=2e-3)
    assert np.isnan(got["New"])
    # two winners from two in the fortnight, against a 10% yard: (2 - 0.2) / 42 or so
    hot = pd.concat([_rows(i, "A", [1.0] + [0.0] * 9, n=10) for i in range(300)] + [_rows(330, "A", 1, n=2), _rows(331, "A", 0)],
                    ignore_index=True).assign(preracetrainercareerWIV=1.0, preracejockeycareerWIV=1.0)
    out = _last_day(CustomMetricsEngine()._calc_hot_form(hot))
    assert out["trainer_form_delta"].iloc[0] == pytest.approx(1.8 / 42, abs=1e-3)
    monkeypatch.setenv(FLAG, "1130")
    assert last()["A"] == pytest.approx(-0.9) and last()["B"] == pytest.approx(-1.8)


# ---------------------------------------------------------------------------
# the jockeys' career rates
# ---------------------------------------------------------------------------

def _rides(races):
    """(day, jockey, won) rides in fields of ten."""
    d = pd.DataFrame(races, columns=["day", "jockey_name", "won"])
    d["race_date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(d["day"], unit="D")
    d = d.assign(race_time="2.00", number_of_runners=10.0, placed=d["won"], trainer="T", won=d["won"].astype(float),
                 raceid=d["day"].astype(str) + d["jockey_name"], horse_name=[f"h{i}" for i in range(len(d))])
    e = CustomMetricsEngine()
    return e._calc_wax_woa_cwo(e._calc_xwinrand_wiv(d)).sort_values(["race_date", "jockey_name"])


def test_one_win_from_one_ride_is_not_the_best_jockey_in_the_race(on, monkeypatch):
    races = [(0, "one", 1), (1, "one", 0), (1, "new", 0)]
    got = _rides(races).set_index(["day", "jockey_name"]).loc[(1, "one")]
    assert got["preracejockeycareerWIV"] == pytest.approx(7 / 6.1)          # (1 + 60 x 0.1) / (0.1 + 60 x 0.1)
    assert got["preracejockeycareerWAX"] == pytest.approx(0.9 / 61) == got["preracejockeycareerWOA"]
    assert got["preracejockeycareerCWO"] == pytest.approx(0.9)
    new = _rides(races).set_index(["day", "jockey_name"]).loc[(1, "new")]
    assert np.isnan(new["preracejockeycareerWIV"]) and np.isnan(new["preracejockeycareerWAX"])
    trainer = _rides(races)["preracetrainercareerWIV"].max()
    assert trainer == pytest.approx(10.0)                                   # the yards' career rates are left alone
    monkeypatch.setenv(FLAG, "1130")
    was = _rides(races).set_index(["day", "jockey_name"]).loc[(1, "one")]
    assert was["preracejockeycareerWIV"] == pytest.approx(10.0) and was["preracejockeycareerWAX"] == pytest.approx(0.9)


def test_the_jockeys_prior_is_fitted_before_2023_only(on):
    """Drawn jockeys whose true rates have a known spread: k is the within over the between variance, and no later
    ride moves it."""
    rng = np.random.default_rng(4)
    who = np.repeat(np.arange(300), rng.integers(5, 800, 300))
    p = np.clip(0.1 + rng.normal(0, 0.04, 300), 0.005, 0.5)[who]
    d = pd.DataFrame({"jockey_name": who.astype(str), "won": (rng.random(len(who)) < p).astype(float), "xWINRAND": 0.1,
                      "race_date": pd.Timestamp("2022-06-01")})
    k, a_ride = cm._jockey_prior(d)
    assert a_ride == pytest.approx(0.1) and k == pytest.approx(0.1 * 0.9 / 0.04 ** 2, rel=0.35)
    later = d.assign(race_date=pd.Timestamp("2023-01-01"), won=1.0 - d["won"])
    assert cm._jockey_prior(pd.concat([d, later], ignore_index=True)) == (k, a_ride)
    assert cm._jockey_prior(later) == (cm.JOCKEY_K, cm.WINS_A_RIDE)         # nothing before 2023: the default


def test_the_registry_names_every_fault_repaired_here():
    for fault in ("D2", "D7", "D16", "D18"):
        assert f"    {fault} " in feature_fixes.__doc__

"""research/greyhound/night_columns.py: the frame is the repaired engine's, no column of a day reads that day or later,
the rivals' news and the re-rank against brute force, the cells of earlier years, the neighbours, the early screen on
planted and empty columns, and the files. Made-up races: unit checks of the mechanics, never a result."""

import json

import numpy as np
import pandas as pd
import pytest

from greyhound.data import clean
from research.greyhound import night_columns as nc
from research.greyhound import residual_swaps as rs

SIZES = {"map_runs": 200, "cost_runs": 300, "code_runs": 20, "cell_runs": 5, "te_runs": 300}
TREES = {"params": {"min_child_samples": 20, "num_leaves": 7, "num_threads": 1}, "rounds": 15}
CODES = ["QAw,Rls,ALd", "SAw,Crd1,Mid,RanOn", "EP,Wide", "", "Bmp1&2,Fdd,W", "MsdBrk,Blk1,Rls"]


def _runs(n_days=112, start="2020-01-05", step=15, seed=0, dogs=48):
    """Six-runner races over four and a half years, trouble costing time, lengths from the times; a handicap now and
    then, an empty box, a dog that did not finish, and a dog twice on one day."""
    rng = np.random.default_rng(seed)
    rows, race_id = [], 1000
    ability = rng.normal(0, 0.12, dogs + 1)
    for day in range(n_days):
        date = (pd.Timestamp(start) + pd.Timedelta(days=step * day)).strftime("%Y-%m-%d")
        for k, track in enumerate(("Romford", "Hove")):
            for r in range(3):
                n = 5 if (day + r) % 4 == 0 else 6
                field = rng.choice(np.arange(1, dogs + 1), n, replace=False)
                traps = np.sort(rng.choice(np.arange(1, 7), n, replace=False))
                code = rng.choice(len(CODES), n, p=(0.3, 0.25, 0.22, 0.02, 0.15, 0.06))
                t = np.round(28.5 + ability[field] + rng.normal(0, 0.12, n) + np.array([0, .25, 0, 0, .4, .2])[code], 2)
                pos = pd.Series(t).rank(method="first").to_numpy()
                gap = np.r_[0.0, np.diff(np.sort(t))][pos.astype(int) - 1] / 0.08
                dnf = day % 9 == 0 and r == 1
                race_id += 1
                for i in range(n):
                    out = dnf and pos[i] == n
                    rows.append({"race_date": date, "race_time": f"1{6 + r}:{10 * k:02d}:00",
                                 "meeting_id": day * 10 + k,
                                 "track": track, "race_id": race_id,
                                 "race_class": "HP" if r == 2 and day % 7 == 0 else "A4",
                                 "distance_m": 480.0, "going": 0.0, "runners": n, "trap": int(traps[i]),
                                 "dog_id": int(field[i]), "dog_name": f"Dog{field[i]}", "sire": f"S{field[i] % 5}",
                                 "trainer": f"T{field[i] % 4}", "born": "Jan-2018", "sex": "d", "sp_decimal": 6.0,
                                 "position": 0.0 if out else pos[i], "beaten": "",
                                 "beaten_lengths": np.round(gap[i], 2),
                                 "sectional": round(4.6 + 0.02 * rng.integers(0, 6), 2), "run_time": t[i],
                                 "adjusted_time": t[i], "weight_kg": 32.0, "comment": CODES[code[i]]})
    return pd.DataFrame(rows)


def _prices(runs, seed=1):
    p = runs[["race_date", "race_time", "track", "trap"]].assign(market="win", country="GB")
    p["race_time"] = p.race_time.str[:5]
    return p.assign(bsp=np.round(np.random.default_rng(seed).uniform(3, 12, len(p)), 2))


def _made(raw, prices, blocks=("fp", "rr", "te")):
    df = nc.make_frame(clean(raw), prices)
    s, _ = nc.surprise(df, SIZES["map_runs"])
    cols, notes = {}, {}
    for b in blocks:
        cols[b], notes[b] = nc.BLOCKS[b](df, s, SIZES, **(TREES if b == "te" else {}))
    return df, s, pd.concat([df[["race_id", "dog_id", "race_date"]], *cols.values()], axis=1), notes


def _rewritten(raw, cut):
    """The results of ``cut`` and after changed: the order turned round, the lengths, times and comments others."""
    late = (raw.race_date >= cut).to_numpy()
    chg, rng = raw.copy(), np.random.default_rng(9)
    chg.loc[late, "position"] = chg[late].groupby("race_id").position.transform(lambda x: x.to_numpy()[::-1])
    first = chg.loc[late, "position"] == 1
    chg.loc[late, "beaten_lengths"] = np.where(first, 0.0, rng.choice([0.5, 1.0, 4.0], late.sum()))
    chg.loc[late, "comment"] = rng.choice(["Led1,BCrd1,Fdd", "Rls", "Bmp1,Wide"], late.sum())
    chg.loc[late, "sectional"] = np.round(4.5 + rng.uniform(0, 0.3, late.sum()), 2)
    for c in ("run_time", "adjusted_time"):
        chg.loc[late, c] = chg.loc[late, c] + 0.3
    prices = _prices(raw)
    prices.loc[(prices.race_date >= cut).to_numpy(), "bsp"] = 5.0
    return chg, prices


@pytest.fixture(scope="module")
def raw():
    return _runs()


@pytest.fixture(scope="module")
def made(raw):
    return _made(raw, _prices(raw))


def test_the_frame_is_the_repaired_engines(raw, made):
    df = made[0]
    was, form = rs.repaired_frame(clean(raw), _prices(raw), set(nc.FORM))
    for c in ("race_id", "dog_id", "lbw", "gsr", "trouble", "bsp_p_norm", "position"):
        pd.testing.assert_series_equal(df[c], was[c], check_names=False)
    for c in nc.FORM:
        np.testing.assert_array_equal(df[c].to_numpy(np.float32), form[c].to_numpy())
    # and s is new_signals' own figure: its race-centred lengths less the map's
    s, about = nc.surprise(df, 200)
    assert about["map_years"] == [2021, 2022, 2023, 2024] and s[nc.years(df) == 2020].isna().all()
    _, outcomes, fitted = rs.new_signals(was, min_map=200)
    race = nc.race_codes(df)
    known = outcomes.y_lbsc.notna().to_numpy()
    B = rs.basis(df.bsp_p_norm.to_numpy(float), df.field.to_numpy(float), race, known)
    want = outcomes.y_lbsc - rs.map_value(fitted["maps"]["lbsc"], nc.years(df), outcomes.cell.to_numpy(), B)
    np.testing.assert_array_equal(s.to_numpy(), want.to_numpy())


def test_no_column_reads_its_own_day_or_a_later_one(raw, made):
    _, _, a, na = made
    days = sorted(raw.race_date.unique())
    cut = days[-8]
    assert cut >= nc.CONST_TO                              # the constants are chosen on runs before 2024
    chg, prices = _rewritten(raw, cut)
    _, _, b, nb = _made(chg, prices)
    for k in ("fp", "rr", "te"):
        assert na[k]["constants"] == nb[k]["constants"]
    on, after = (a.race_date <= cut).to_numpy(), (a.race_date > cut).to_numpy()
    cols = [c for v in nc.COLUMNS.values() for c in v]
    pd.testing.assert_frame_equal(a[on], b[on], check_exact=True)
    assert a.loc[(a.race_date == cut).to_numpy(), cols].notna().any().all()     # the day itself is not empty
    # the change reaches the days after it, in every column made of results; te_today reads the form, changed too
    x, y = a.loc[after, cols].astype(float), b.loc[after, cols].astype(float)
    same = [c for c in cols if np.allclose(x[c], y[c], equal_nan=True)]
    assert same in ([], ["fp_n"])
    # and with the later days not there at all
    _, _, c_, nc_ = _made(raw[raw.race_date <= cut], _prices(raw)[(raw.race_date <= cut).to_numpy()])
    pd.testing.assert_frame_equal(a[on].reset_index(drop=True), c_.reset_index(drop=True), check_exact=True)


def test_the_yearly_parts_read_no_later_day_either_before_2024(raw, made):
    df = made[0]
    cut = "2022-06-01"
    cdf = nc.make_frame(*(lambda r, p: (clean(r), p))(*_rewritten(raw, cut)))
    before, on = (df.race_date < cut).to_numpy(), (df.race_date <= cut).to_numpy()
    s, s2 = nc.surprise(df, 200)[0], nc.surprise(cdf, 200)[0]
    pd.testing.assert_series_equal(s[before], s2[before], check_exact=True)
    (g, _), (g2, _) = nc.gift_figures(df, SIZES), nc.gift_figures(cdf, SIZES)
    assert g[before].notna().any().all() and not g[~before].equals(g2[~before])
    pd.testing.assert_frame_equal(g[before], g2[before], check_exact=True)
    (f, _), (f2, _) = nc.expected_trouble(df, SIZES, **TREES), nc.expected_trouble(cdf, SIZES, **TREES)
    assert f[before].notna().any() and f[nc.years(df) == 2020].isna().all()
    pd.testing.assert_series_equal(f[on], f2[on], check_exact=True)
    for x, y in zip(nc.rival_news(df, s), nc.rival_news(cdf, s2)):
        np.testing.assert_array_equal(x[on], y[on])


def test_the_rivals_news_against_brute_force(made):
    df, s = made[0].copy(), made[1]
    # a dog twice on one day, as heats and finals do
    twice = df.index[(df.race_date == df.race_date.iloc[-400]).to_numpy()]
    df.loc[twice[-1], "dog_id"] = df.dog_id[twice[0]]
    news, n = nc.rival_news(df, s)
    day = pd.to_datetime(df.race_date)
    per = df.assign(_s=s, _d=day).groupby(["dog_id", "_d"])
    mean, last = per._s.mean(), per.race_id.last()
    ran = {d: list(g.index.get_level_values(1)) for d, g in mean.groupby(level=0)}
    field = df.groupby("race_id").dog_id.unique()
    when = day.groupby(df.race_id).first()
    rng = np.random.default_rng(0)
    for i in [*rng.choice(len(df), 250, replace=False), twice[0], twice[-1], len(df) - 1]:
        dog, today = df.dog_id[i], day[i]
        past = [d for d in ran[dog] if d < today]
        want, count = 0.0, 0
        for d in past[-3:]:
            race = last[(dog, d)]
            for rival in field[race]:
                for later in [x for x in ran[rival] if x > when[race]][:3]:
                    v = mean[(rival, later)]
                    if past[-1] < later < today and np.isfinite(v):
                        assert rival != dog
                        want, count = want + v, count + 1
        assert n[i] == count and news[i] == pytest.approx(want, abs=1e-4)
    assert n.max() > 3


def test_a_race_reranked_with_the_rivals_trouble_given_back():
    df = pd.DataFrame({"race_id": [1] * 4 + [2] * 4 + [3] * 4 + [4] * 3,
                       "handicap": [False] * 8 + [True] * 4 + [False] * 3,
                       "position": [1.0, 2, 3, 4, 1, 2, 3, np.nan, 1, 2, 3, 4, 1, 2, 3],
                       "lbw": [0.0, 1, 2, 4, 0, 1, 2, np.nan, 0, 1, 2, 3, 0, 1, 2]})
    df["field"] = df.groupby("race_id").lbw.transform("size")
    cost = np.array([0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.5, np.nan, 0, 0, 0, 0, 0, 0, 0])
    gift, finishers, kept = nc.reranked(df, cost)
    # race 1: the winner is tied by the second (half a place) and passed by the third; the second is passed by the third
    np.testing.assert_allclose(gift[:4], [1.5 / 3, 1 / 3, 0, 0])
    np.testing.assert_allclose(gift[4:7], [0, 1 / 2, 0])               # a dog that did not finish is no finisher
    assert np.isnan(gift[7]) and finishers[4] == 3 and kept[4]
    assert not kept[8:].any() and np.isnan(gift[8:]).all()             # a handicap, a field of three
    assert not nc.reranked(df, np.where(np.arange(15) == 1, np.nan, cost))[2][:4].any()     # a blank comment
    rng = np.random.default_rng(2)
    big = pd.DataFrame({"race_id": np.repeat(np.arange(50), 6), "handicap": False, "field": 6,
                        "lbw": np.round(rng.uniform(0, 8, 300), 0)})
    big["position"] = big.groupby("race_id").lbw.rank(method="first")
    c = np.round(rng.uniform(0, 3, 300), 0)
    got = nc.reranked(big, c)[0]
    for i in range(300):
        j = np.flatnonzero((big.race_id == big.race_id[i]).to_numpy())
        given = (big.lbw[j] - np.where(j == i, 0, c[j])).rank()
        assert got[i] == pytest.approx((given[i] - big.lbw[j].rank()[i]) / 5) and got[i] >= 0


def test_what_is_usual_comes_from_earlier_years():
    year = np.array([2020, 2020, 2020, 2021, 2021, 2022, 2022])
    fine, coarse = np.array([1, 1, 2, 1, 2, 1, 3]), np.zeros(7, int)
    x = np.array([1.0, 3.0, 5.0, 10.0, 10.0, np.nan, 4.0])
    out = nc.less_usual(x, year, fine, coarse, 2)
    assert np.isnan(out[:3]).all() and np.isnan(out[5])
    assert out[3] == 10 - 2 and out[4] == 10 - 3              # its cell's two; one behind it, so the coarse cell
    assert out[6] == pytest.approx(4 - 29 / 5)


def test_a_blank_comment_has_no_cost_and_the_handicaps_are_left_out(made):
    df, _, _, notes = made
    cost, _ = nc.trouble_cost(df, SIZES)
    blank, year = rs.blank_comment(df.comment).to_numpy(), nc.years(df)
    assert blank.any() and np.isnan(cost[blank | (year == 2020)]).all()
    assert np.isfinite(cost[~blank & (year > 2020)]).all()
    assert (cost[np.isfinite(cost)] >= 0).all() and np.nanmax(cost) > 0
    checks = notes["rr"]["checks"]
    assert checks["races_kept_share_by_year"]["2020"] == 0 and checks["races_kept_share_by_year"]["2023"] > 0.5
    assert checks["kept_enough"]["passes"] is False


def test_the_neighbours():
    df = pd.DataFrame({"race_id": 1, "track": "Hove", "trap": [5, 1, 3, 2], "field": 4, "distance_m": 480.0,
                       "path_mean6": [3.0, 1.0, np.nan, 2.0], "esr_mean3": [0.0, 1.0, 0.5, np.nan], "brk_mean6": 0.0})
    x = nc.neighbour_inputs(df)
    assert x.empty_in.tolist() == [1, 0, 0, 0] and x.empty_out.tolist() == [1, 0, 1, 0]     # box 4 empty, box 6 too
    assert x.conflict.round(3).tolist()[:2] == [1.0, 0.0] and x.conflict_in[3] == 0.0
    assert x.esr_mean3_in[0] == 0.5 and np.isnan(x.esr_mean3_in[1]) and np.isnan(x.esr_mean3_out[0])
    assert x.esr_diff_in[0] == -0.5 and x.trip.eq(1).all()
    assert x.same_pace[0] == 1 and x.same_pace[1] == 1 and x.same_pace[2] == 2 and np.isnan(x.same_pace[3])
    assert not [c for c in x if "trouble" in c]


def _panel(n_races=3000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(6, 6.0), n_races)
    x = rng.normal(0, 1, (n_races, 6))
    q = p * np.exp(0.4 * x)
    won = np.zeros((n_races, 6))
    won[np.arange(n_races), (rng.random((n_races, 1)) > np.cumsum(q / q.sum(1, keepdims=True), 1)[:, :-1]).sum(1)] = 1
    y = 0.5 * x + rng.normal(0, 3, x.shape)
    day = pd.Timestamp("2022-01-01") + pd.to_timedelta(np.repeat(np.arange(n_races) // 10, 6), "D")
    return pd.DataFrame({"race_id": np.repeat(np.arange(n_races), 6), "race_date": day.strftime("%Y-%m-%d"),
                         "bsp_p_norm": p.ravel(), "won": won.ravel(), "x": x.ravel(), "noise": rng.normal(0, 1, x.size),
                         "s": (y - y.mean(1, keepdims=True)).ravel()})


def test_the_screen_finds_a_planted_column_and_not_an_empty_one():
    d = _panel()
    d.loc[::7, "x"] = np.nan
    r = nc.screen(d, d.s, d[["x", "noise"]].assign(none=np.nan), ("x", "noise", "none"), ("x",))["columns"]
    assert r["x"]["goes_on"] and r["x"]["s_slope"] == pytest.approx(0.5, abs=0.12)
    assert r["x"]["win_slope"] == pytest.approx(0.4, abs=0.1) and r["x"]["win_slope_z"] > 5 and r["x"]["in_the_rule"]
    assert r["x"]["win_gain_a_race_in_sample"] > 0
    assert not r["noise"]["goes_on"] and abs(r["noise"]["win_slope_z"]) < 3 and not r["noise"]["in_the_rule"]
    assert not r["none"]["goes_on"]
    # the days from 2024 are not read
    late = d.assign(race_date="2024-02-01", race_id=d.race_id + 10_000, x=-d.x)
    both = pd.concat([d, late], ignore_index=True)
    again = nc.screen(both, both.s, both[["x"]], ("x",))["columns"]["x"]
    assert all(again[k] == r["x"][k] for k in ("s_slope", "win_slope", "races"))


def test_the_forecasts_check_wants_more_than_the_cells(made):
    df = made[0]
    T = nc.trouble_target(df)
    assert nc.forecast_check(df, T.fillna(0.0))["passes"] is True
    flat = nc.forecast_check(df, pd.Series(float(T.mean()) + 5.0, index=df.index))
    assert flat["passes"] is False and flat["days"] == ["2020-01-01", nc.CONST_TO]


def test_the_constants_refuse_a_run_from_2024():
    df = pd.DataFrame({"race_date": ["2023-12-31", "2024-01-01"], "dog_id": [1, 1]})
    with pytest.raises(ValueError, match="before 2024-01-01"):
        nc.choose_against(df, pd.Series([0.0, 1.0]), pd.Series([0.0, 1.0]))


class _Store:
    """A store of year tables in memory: what the job reads of the sources store."""

    def __init__(self, tables):
        self.tables = tables

    def listing(self, prefix):
        return [k for k in self.tables if k.startswith(prefix)]

    def get_parquet(self, key):
        return self.tables.get(key)


def test_the_job_writes_each_block_and_a_failed_one_loses_no_other(raw, tmp_path, monkeypatch):
    prices, last = _prices(raw), "2024-02-15"
    tables = {}
    for y in range(2020, 2025):
        tables[f"gbgb/runs_{y}.parquet"] = raw[raw.race_date.str[:4] == str(y)]
        tables[f"greyhound_prices/prices_{y}.parquet"] = prices[prices.race_date.str[:4] == str(y)]
    monkeypatch.setattr("sources.common.Store", lambda root=None: _Store(tables))
    monkeypatch.setattr(nc, "SIZES", SIZES)
    monkeypatch.setattr(rs, "MAP_MIN", 200)
    monkeypatch.setattr(nc, "surprise", lambda df, f=nc.surprise: f(df, 200))
    monkeypatch.setattr(nc, "TE_PARAMS", {**nc.TE_PARAMS, **TREES["params"]})
    monkeypatch.setattr(nc, "TE_ROUNDS", 15)

    def broken(*a, **k):
        raise RuntimeError("no")
    monkeypatch.setitem(nc.BLOCKS, "rr", broken)
    assert nc.main(["--blocks", "fp,rr,te", "--last", last, "--out", str(tmp_path)]) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["columns_fp.parquet", "columns_te.parquet", "notes_fp.json",
                                                          "notes_te.json"]
    for b in ("fp", "te"):
        t = pd.read_parquet(tmp_path / f"columns_{b}.parquet")
        n = json.loads((tmp_path / f"notes_{b}.json").read_text())
        assert list(t.columns) == ["race_id", "dog_id", *nc.COLUMNS[b]]
        assert not t.duplicated(["race_id", "dog_id"]).any()
        assert (t.dtypes.iloc[2:] == np.float32).all() and len(t) == n["rows"] == (raw.race_date <= last).sum()
        assert n["last_day"] <= last and set(n["null_share_by_year"]) == set(nc.COLUMNS[b]) and "constants" in n
        assert set(n["screen"]["columns"]) == set(nc.SCREENED[b])
    df = nc.make_frame(clean(raw), prices)
    with pytest.raises(SystemExit, match="after"):
        nc.write_block("fp", df, nc.surprise(df)[0], last, tmp_path)
    with pytest.raises(SystemExit, match="unknown block"):
        nc.main(["--blocks", "ph"])

"""model/blocks/class_move.py by hand, by its definition worked the slow way, and against closed_form's fixed point.

Made-up races, for the code only. The lag, order, cut and card tests every block passes are in test_feature_blocks.py."""
import numpy as np
import pandas as pd
import pytest

from model import blocks
from model.blocks import class_move as cm
from model.blocks import closed_form as cf

LEVEL = [c for c in cm.FEATURES if c != "cm_field_co"]


def _frame(rows, names=("d", "race", "horse_name", "v", "cf_c_h")) -> pd.DataFrame:
    """A row a runner: day of January 2018 from 0, race, horse, its reading, closed_form's rating of it that morning."""
    df = pd.DataFrame(rows, columns=list(names))
    df["race_date"] = pd.Timestamp("2018-01-01") + pd.to_timedelta(df["d"], unit="D")
    df["raceid"] = df["d"].astype(str).str.zfill(4) + df["race"]
    n = df.groupby("raceid")["horse_name"].transform("size")
    df["number_of_runners"] = n.astype(float)
    df["placing_numerical"] = df.groupby("raceid")["v"].rank(ascending=False)
    return df


@pytest.fixture
def one_metric(monkeypatch):
    """Only the first metric, its readings as written; no decay to speak of; a snapshot on day 10 and every ten after."""
    monkeypatch.setattr(cm, "metrics", lambda df, race: {"c": df["v"].to_numpy(float), "t": np.full(len(df), np.nan),
                                                         "x": np.full(len(df), np.nan)})
    monkeypatch.setattr(cm, "HALF", 1e12)


def test_by_hand(one_metric, monkeypatch):
    """One step, K = 1. A beat B and C on day 1, D beat E on day 2, B beat D on day 5; A, E and a newcomer on day 12."""
    monkeypatch.setattr(cm, "PASSES", 1)
    df = _frame([(1, "x", "A", 1.0, 0.0), (1, "x", "B", 0.5, 0.0), (1, "x", "C", 0.0, 0.0), (2, "y", "D", 1.0, 0.0),
                 (2, "y", "E", 0.0, 0.0), (5, "z", "B", 1.0, 0.2), (5, "z", "D", 0.0, 0.4),
                 (12, "t", "A", np.nan, 0.1), (12, "t", "E", np.nan, 0.1), (12, "t", "new", np.nan, 0.0)])
    # above the field, x n / (n - 1): day 1 +0.75, 0, -0.75; day 2 +1, -1; day 5 +1, -1. Held last: B 0.2, D 0.4, else 0
    A = ((0.2 + 0.0) / 2 + 0.75) / 2                                             # = 0.425
    B = (0.0 + (0.4 + 1.0)) / 3                                                  # = 0.4667
    C = ((0.0 + 0.2) / 2 - 0.75) / 2                                             # = -0.325
    D = ((0.0 + 1.0) + (0.2 - 1.0)) / 3                                          # = 0.0667
    E = (0.4 - 1.0) / 2                                                          # = -0.3
    unit = np.std([(A + B + C) / 3, (D + E) / 2, (B + D) / 2])
    met_a, met_e = (B + C) / 2, D                                                # today A meets E: the newcomer is left out
    out = cm.build(df)
    card = out[out["d"] == 12].set_index("horse_name")
    want = {"cm_co_res": (met_a - met_e) / unit, "cm_drop_l1": (met_a - E) / unit, "cm_held": (met_a - E) / unit,
            "cm_own_riv": (0.75 + 1.0) / unit, "cm_known": (2 / 7 + 1 / 6) / 2, "cm_field_co": (met_a + met_e) / 2 / unit}
    for c, v in want.items():
        np.testing.assert_allclose(card.loc["A", c], v, rtol=1e-9, err_msg=c)
    np.testing.assert_allclose(card.loc["E", "cm_co_res"], -want["cm_co_res"], rtol=1e-9)
    np.testing.assert_allclose(card.loc["E", "cm_drop_l1"], (met_e - A) / unit, rtol=1e-9)
    assert np.isnan(card.loc["E", "cm_held"])                                    # last of two: never in the front half
    assert card.loc["new", LEVEL].isna().all()
    np.testing.assert_allclose(card.loc["new", "cm_field_co"], want["cm_field_co"], rtol=1e-9)
    assert out.loc[out["d"] < 10, cm.FEATURES].isna().all().all()                 # nothing before the first snapshot


def _mean(x):
    x = [v for v in x if np.isfinite(v)]
    return np.mean(x) if x else np.nan


def _slowly(df, held) -> pd.DataFrame:
    """The docstring worked one runner at a time. held: closed_form's ratings, a column a metric."""
    day, race, name = df["d"].to_numpy(), df["raceid"].to_numpy(), df["horse_name"].to_numpy()
    n, p = df["number_of_runners"].to_numpy(float), df["placing_numerical"].to_numpy(float)
    in_order, who = np.argsort(day, kind="stable"), {r: list(np.flatnonzero(race == r)) for r in dict.fromkeys(race)}
    own = {}                                                   # a run less the mean of the others: the same as x n / (n - 1)
    for m, v in cm.metrics(df, pd.factorize(race)[0]).items():
        for i in range(len(df)):
            rest = _mean([v[k] for k in who[race[i]] if k != i])
            if np.isfinite(v[i]) and np.isfinite(rest):
                own[m, i] = v[i] - rest

    def ratings(snap):
        """({metric: {horse: rating}}, with "all" their mean; the units; the evidence behind each horse)."""
        window, got, units = [i for i in range(len(df)) if snap - cm.WINDOW <= day[i] < snap], {}, {}
        weight = {i: 2.0 ** (-(snap - day[i]) / cm.HALF) for i in window}
        for m in cm.METRICS:
            now = {name[i]: held[m][i] for i in in_order if day[i] < snap and np.isfinite(held[m][i])}
            for _ in range(cm.PASSES):
                sums = {}
                for i in window:
                    if (m, i) in own:
                        field = np.mean([now.get(name[k], 0.0) for k in who[race[i]] if k != i and (m, k) in own])
                        a, b = sums.get(name[i], (0.0, 0.0))
                        sums[name[i]] = a + weight[i] * (field + own[m, i]), b + weight[i]
                now = {h: a / (b + cm.K) for h, (a, b) in sums.items()}
            unit = np.std([x for x in (_mean([now[name[k]] for k in q if name[k] in now]) for q in who.values() if q[0] in weight)
                           if np.isfinite(x)])
            got[m], units[m] = {h: x / unit for h, x in now.items()}, unit
        got["all"] = {h: np.mean([t[h] for t in got.values() if h in t]) for h in set(name) if any(h in t for t in got.values())}
        runs = {h: sum(w for i, w in weight.items() if name[i] == h) for h in set(name)}
        return got, units, {h: r / (r + 5.0) for h, r in runs.items()}

    def others(i, table):
        return [table[name[k]] for k in who[race[i]] if k != i and name[k] in table]

    def depth(i, table):
        x = sorted(others(i, table), reverse=True)
        return np.mean(x[:2]) - np.mean(x) if len(x) >= 3 else np.nan

    table, then, cache = {}, {}, {}
    for i in in_order:
        row = table[i] = dict.fromkeys([*cm.FEATURES, "co"], np.nan)
        snap = day[i] // cm.SNAP_DAYS * cm.SNAP_DAYS            # days from 1 January 2018
        if not (day < snap).any():
            continue
        if snap not in cache:
            cache[snap] = ratings(snap)
        got, units, known = cache[snap]
        then[i] = _mean(others(i, got["all"]))
        runs = sorted((k for k in range(len(df)) if name[k] == name[i] and day[k] < day[i]), key=lambda k: -day[k])[:cm.LAST]
        runs = [k for k in runs if day[k] >= snap - cm.WINDOW]

        def over(f):
            x = [(2.0 ** (-(day[i] - day[k]) / cm.HALF), f(k)) for k in runs if np.isfinite(f(k))]
            return sum(w * v for w, v in x) / sum(w for w, _ in x) if x else np.nan
        for m, tag in cm.METRICS.items():
            row[f"cm_co_{tag}"] = over(lambda k: _mean(others(k, got[m])))
        co = [_mean(others(k, got["all"])) for k in runs]
        today = _mean(others(i, got["all"]))
        well = [c for c, k in zip(co, runs) if day[i] - day[k] <= cm.YEAR and n[k] - p[k] >= 0.5 * (n[k] - 1) and np.isfinite(c)]
        row["co"] = over(lambda k: _mean(others(k, got["all"])))
        row["cm_news"] = over(lambda k: _mean(others(k, got["all"])) - then.get(k, np.nan))
        row["cm_drop_l1"] = co[0] - today if co else np.nan
        row["cm_trend"] = _mean(co[:2]) - _mean(co[2:5])
        row["cm_held"] = max(well) - today if well else np.nan
        row["cm_depth"] = over(lambda k: depth(k, got["all"])) - depth(i, got["all"])
        row["cm_known"] = over(lambda k: _mean(others(k, known)))
        row["cm_own_riv"] = over(lambda k: own.get(("c", k), np.nan) / units["c"])
    t = pd.DataFrame.from_dict(table, orient="index").sort_index()
    for c in ("cm_co_res", "cm_co_clk", "cm_co_mkt", "cm_news", "cm_own_riv"):
        t[c] -= [_mean([t.at[k, c] for k in who[race[i]] if k != i]) for i in t.index]
    t["cm_field_co"] = [_mean([t.at[k, "co"] for k in who[race[i]]]) for i in t.index]
    return t[cm.FEATURES]


def test_against_the_definition_worked_slowly(monkeypatch):
    """Three metrics with gaps, thirty horses, ninety days, a window and a year both shorter than the history."""
    rng = np.random.default_rng(4)
    rows = [(d, r, f"h{h}", rng.normal(), rng.normal()) for d in range(0, 90, 2) for r in "ab"
            for h in rng.choice(15, int(rng.integers(3, 9)), replace=False) + (15 if r == "b" and d % 4 else 0)]
    df = _frame(rows).drop_duplicates(["d", "horse_name"]).reset_index(drop=True)
    df["number_of_runners"] = df.groupby("raceid")["v"].transform("size").astype(float)
    vals = {m: np.where(rng.random(len(df)) < miss, np.nan, rng.normal(size=len(df))) for m, miss in (("c", .1), ("t", .4), ("x", 0))}
    df["vc"], df["vt"], df["vx"] = vals["c"], vals["t"], vals["x"]
    for m in cm.METRICS:
        df[f"cf_{m}_h"] = np.where(df["d"] < 6, np.nan, rng.normal(size=len(df)))
    monkeypatch.setattr(cm, "metrics", lambda f, race: {m: f[f"v{m}"].to_numpy(float) for m in "ctx"})
    for k, v in {"HALF": 25.0, "WINDOW": 40, "YEAR": 20, "LAST": 4}.items():
        monkeypatch.setattr(cm, k, v)
    want = _slowly(df, {m: df[f"cf_{m}_h"].to_numpy() for m in cm.METRICS})
    got = cm.build(df.sample(frac=1.0, random_state=1)).loc[df.index, cm.FEATURES]
    assert (want.notna().mean() > 0.5).all()
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=0, atol=1e-9, check_names=False)


def test_the_steps_lead_to_closed_forms_fixed_point(monkeypatch):
    """From any start, enough steps give closed_form.solve's rating at the same shrink; three from a fit a month old give
    most of the way."""
    rng = np.random.default_rng(2)
    strength = rng.normal(size=60)
    race = np.repeat(np.arange(150), 8)
    horse = np.concatenate([rng.choice(np.arange(60)[(g % 3) * 10:(g % 3) * 10 + 40], 8, replace=False) for g in range(150)])
    y, w = strength[horse] + rng.normal(size=len(race)), np.linspace(0.5, 1.0, len(race))
    monkeypatch.setattr(cf, "K", cm.K)
    monkeypatch.setattr(cf, "ITERS", 3000)
    want = cf.solve(race, horse, y, w, 60)
    old = cf.solve(race[:900], horse[:900], y[:900], w[:900], 60)
    own = cm.above(y, race)
    near, runs = cm.steps(old, race, horse, own, w)
    assert np.std(near - want) < 0.5 * np.std(old - want)
    np.testing.assert_allclose(runs, np.bincount(horse, weights=w, minlength=60))
    monkeypatch.setattr(cm, "PASSES", 3000)
    np.testing.assert_allclose(cm.steps(old, race, horse, own, w)[0], want, atol=1e-6)


def test_a_rivals_later_runs_re_rate_the_race_it_was_met_in(one_metric):
    """A ran against B and E against D, alike; then B beat four and D was beaten by four: A has kept the better company."""
    base = [(1, "x", "A", 0.5, 0.0), (1, "x", "B", 0.5, 0.0), (2, "y", "E", 0.5, 0.0), (2, "y", "D", 0.5, 0.0)]
    since = [(11, "s", h, v, 0.0) for h, v in (("B", 1.0), ("p", .5), ("q", .5), ("r", .5), ("D", 0.0))]
    card = [(d, "t", h, np.nan, 0.0) for d in (10, 20) for h in ("A", "E")]
    out = cm.build(_frame(base + since + [c for c in card if c[0] == 20])).query("d == 20").set_index("horse_name")
    assert out.loc["A", "cm_co_res"] > 0 > out.loc["E", "cm_co_res"]
    with_, without = (cm.build(_frame(base + rows)) for rows in (since + card, card))
    ten = lambda f: f.query("d == 10").set_index("horse_name")[cm.FEATURES]        # noqa: E731
    pd.testing.assert_frame_equal(ten(with_), ten(without))                         # the 11th's race is not known on the 10th


def test_the_same_field_twice_is_no_change_of_class(one_metric):
    """A, B and C meet, and meet again: no drop for any of them, whatever each is itself. A alone among newcomers: today's
    field is not known, and its own rating is not read for it."""
    past = [(1, "x", "A", 1.0, 0.0), (1, "x", "B", 0.6, 0.0), (1, "x", "C", 0.0, 0.0), (3, "y", "D", 1.0, 0.4), (3, "y", "E", 0.0, 0.4)]
    card = lambda *names: cm.build(_frame(past + [(12, "t", h, np.nan, 0.0) for h in names])).query("d == 12").set_index("horse_name")  # noqa: E731
    again, alone = card("A", "B", "C"), card("A", "n1", "n2")
    np.testing.assert_allclose(again["cm_drop_l1"], 0.0, atol=1e-12)
    np.testing.assert_allclose(again.loc[["A", "B"], "cm_held"], 0.0, atol=1e-12)
    assert alone.loc["A", ["cm_drop_l1", "cm_held"]].isna().all() and np.isfinite(alone.loc["A", "cm_field_co"])


@pytest.mark.parametrize("lost", ["horse_name", "race_date", "raceid"])
def test_a_row_without_a_name_a_day_or_a_race_harms_no_other(one_metric, lost):
    """Such a runner once left its rival in a race of two with nobody to be rated against: 0 / 0, and three steps on no horse
    linked to it was rated while the race was in the window. Now the row is as if it were not there (or its race its own)."""
    rng = np.random.default_rng(3)
    df = _frame([(d, "x", f"h{h}", rng.normal(), 0.0) for d in range(0, 40, 2) for h in rng.choice(12, 5, replace=False)]
                + [(d, "z", f"h{h}", rng.normal(), 0.0) for d in (5, 7) for h in (d, d + 1)])
    at = df.index[[-3, -1]]
    bad = df.astype({"raceid": object})
    bad.loc[at, lost] = pd.NaT if lost == "race_date" else None
    want = cm.build(df.assign(raceid=df["raceid"].where(~df.index.isin(at), df["raceid"] + "own")) if lost == "raceid" else df.drop(at))
    got = cm.build(bad).loc[want.index, cm.FEATURES]
    assert got.notna().any(axis=1).sum() > 50
    pd.testing.assert_frame_equal(got, want[cm.FEATURES], check_exact=False, rtol=0, atol=1e-12)


def test_no_name_is_shared_with_another_block():
    others = {f for n in blocks.names() if n != "class_move" for f in blocks.features(n)}
    assert not others & set(cm.FEATURES) and len(cm.FEATURES) <= 18

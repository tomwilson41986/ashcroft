"""The pool, the lagged memory and the last mile (research/lab/pool.py, lastmile.py). Every frame here is MADE UP: it checks code, never horses."""
import numpy as np
import pandas as pd
import pytest

from model import miss_memory as mm
from research.lab import lastmile as lm
from research.lab import pool


@pytest.fixture(scope="module")
def made():
    r = np.random.default_rng(5)
    n = r.integers(4, 12, 900)
    race = np.repeat(np.arange(900), n)
    s, f = pool.starts(race), r.normal(0, 1, (n.sum(), 5)).astype(np.float32)
    y = pool.soft(1.1 * f[:, 0] + 0.5 * f[:, 1] + 0.3 * f[:, 2] + r.normal(0, .3, len(race)), s)
    a, b = pool.soft(1.1 * f[:, 0] + r.normal(0, .2, len(race)), s), pool.soft(1.0 * f[:, 0] + 0.5 * f[:, 1] + r.normal(0, .2, len(race)), s)
    f[r.random(len(race)) < .2, 3] = np.nan
    return dict(race=race, s=s, f=f, y=y, lb=-y, L=np.column_stack([a, b]), fold=race // 180, date=np.array([f"2025-{1 + k // 75:02d}-{1 + k % 25:02d}" for k in race]))


def test_soft_and_centre(made):
    u, s, race = pool.soft(made["f"][:, 0].astype(float), made["s"]), made["s"], made["race"]
    assert np.allclose(pd.Series(np.exp(u)).groupby(race).sum(), 1)
    assert np.allclose(pd.Series(pool.centre(u, s)).groupby(race).mean(), 0)
    with pytest.raises(ValueError):
        pool.starts([0, 0, 1, 0])


def test_forms_and_what_a_fold_may_read(made):
    m = made
    for form in pool.FORMS:
        u, fits = pool.pool_smooth(m["L"], m["lb"], m["race"], m["fold"], form)
        assert sorted(fits) == [1, 2, 3, 4] and np.isfinite(u).all()
        later = m["lb"] + np.where(m["fold"] >= 3, 5.0 * np.random.default_rng(0).random(len(u)), 0)      # later results changed
        v, _ = pool.pool_smooth(m["L"], later, m["race"], m["fold"], form)
        assert np.array_equal(u[m["fold"] <= 3], v[m["fold"] <= 3]) and not np.allclose(u[m["fold"] == 4], v[m["fold"] == 4])
        if form == "pos":
            assert min(p.weights(np.linspace(pool.LO, pool.HI, 9)).min() for p in fits.values()) >= 0
    e = lambda u: np.abs(u - m["y"])[m["fold"] > 0].mean()  # noqa: E731
    assert e(pool.pool_smooth(m["L"], m["lb"], m["race"], m["fold"])[0]) < min(e(m["L"][:, 0]), e(m["L"][:, 1]))
    assert abs(pool.Pool().fit(m["y"], m["lb"], m["s"]).weights()[0] - 1).max() < 0.02      # the right price needs no curve
    with pytest.raises(ValueError):
        pool.Pool().fit(np.where(m["race"] == 3, np.nan, m["y"]), m["lb"], m["s"])


def test_memory_lag():
    r, rows = np.random.default_rng(2), []
    for k in range(420):
        day = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(k // 6))
        for h in r.choice(150, 8, replace=False):
            rows.append(dict(race_date=day.strftime("%Y-%m-%d"), race=k, horse_name=f"H{h}", track="A", code="flat", dist=8.0, bfsp=float(np.exp(r.normal(2, .5))), jockey=f"J{h % 9}"))
    m = pd.DataFrame(rows).drop_duplicates(["race_date", "horse_name"], keep=False).reset_index(drop=True)
    u = pool.soft(r.normal(0, 1, len(m)), pool.starts(m["race"].to_numpy()))
    past = pd.DataFrame({"date": m["race_date"], "race": m["race"], "horse": m["horse_name"], "track": "A", "race_type": "", "code": "flat", "dist": 8.0, "price": np.exp(-u) + 1e-9,
                         "jockey": m["jockey"], "trainer": "", "bsp": m["bfsp"]})
    one, two = pool.Memory(m, lag=1), pool.Memory(m, lag=2)
    one.on(u), two.on(u)
    assert np.allclose(one.shift, mm.backtest(past, one.coef).reindex(m.index).fillna(0), atol=1e-6)
    d = m["race_date"] == "2025-02-20"                       # yesterday's results changed: today's price at lag 2 does not move
    w = m.copy()
    w.loc[w["race_date"] == "2025-02-19", "bfsp"] *= r.uniform(.3, 3, int((w["race_date"] == "2025-02-19").sum()))
    o2, o1 = pool.Memory(w, lag=2), pool.Memory(w, lag=1)
    o2.on(u), o1.on(u)
    assert np.allclose(o2.shift[d], two.shift[d]) and not np.allclose(o1.shift[d], one.shift[d])
    assert "jky" in two.coef and "jky" not in pool.Memory(m.assign(jockey=""), lag=2).coef                   # blank names are no jockey, and it says so


def test_ridge_chunks_and_last_mile(made):
    m = made
    names, P = list("abcde"), m["L"][:, 0]
    read = lambda r, c: m["f"][np.ix_(r, [names.index(x) for x in c])]  # noqa: E731
    at = np.arange(len(P))
    big, small = lm.Ridge(read, names, 10.0).fit(at, P, m["y"], m["race"]), lm.Ridge(read, names, 10.0, chunk=500, block=2).fit(at, P, m["y"], m["race"])
    assert np.allclose(big.w, small.w, rtol=1e-3, atol=1e-5) and len(big.flag) == 1
    c = small.correction(at, P, m["race"])
    assert np.allclose(pd.Series(c).groupby(m["race"]).mean(), 0, atol=1e-5) and np.allclose(c, big.correction(at, P, m["race"]), atol=1e-4)
    X = np.random.default_rng(1).permutation(len(at))        # the same rows elsewhere in a larger matrix
    moved = np.empty_like(m["f"])
    moved[X] = m["f"]
    deal = lm.dealt(m["race"], 1)
    assert (m["race"][deal] == m["race"]).all() and sorted(deal) == list(at)
    kw = dict(lam=10.0, seeds=(1, 2), say=lambda *a: None)
    a = lm.walk(read, names, P, m["y"], m["lb"], m["race"], m["fold"], m["date"], placebo=lambda r, c: read(deal[r], c), **kw)
    b = lm.walk(lambda r, c: moved[np.ix_(r, [names.index(x) for x in c])], names, P, m["y"], m["lb"], m["race"], m["fold"], m["date"], rows=X, **kw)
    assert np.allclose(a["mean"], b["mean"]) and np.allclose(a["both"], b["both"])
    e = lambda u: np.abs(u - m["y"])[m["fold"] > 0].mean()  # noqa: E731
    assert e(a["ridge"]) < e(a["ridge curve"]) - .02 and e(a["trees"]) < e(a["curve"]) - .02 and e(a["placebo mean"]) > e(a["curve"]) - .01
    lam, err = lm.choose_penalty(read, names, at[m["fold"] == 0], *(m[k][m["fold"] == 0] if k != "P" else P[m["fold"] == 0] for k in ("P", "y", "lb", "race", "date")))
    assert lam in err and len(err) == 6


def test_beside_the_bsp():
    r = np.random.default_rng(3)
    n, k = 9, 4000
    race, s = np.repeat(np.arange(k), n), np.arange(k) * n
    lq, knows = pool.soft(r.normal(0, 1, n * k), s), r.normal(0, 1, n * k)
    v = lq + .3 * knows + r.gumbel(0, 1, n * k)
    won = v == np.maximum.reduceat(v, s)[race]
    w, se = pool.beside_bsp(won, lq, knows, s)
    assert abs(w - .3) < 4 * se < .3
    w, se = pool.beside_bsp(won, lq, r.normal(0, 1, n * k), s)
    assert abs(w) < 4 * se

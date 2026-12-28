"""The repairs of 24 Dec 2026 to mm_ratings and head_to_head_x (the review of iteration 136's seven blocks).

tests/test_feature_blocks.py runs both through the lag, card, order and READS tests. These check what it cannot see: that
a later start of the history or its later rows change nothing, that a name's place in the alphabet does not matter,
that a field with non-runners reads the same stall third as the declared one, that the all-weather and the turf draws
at one course are apart, that the price fits do not lean with the price and give a known effect back, and that the
head-to-head expectancy is the market's own record. Made-up racing: a check of the code, never evidence about horses.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import log_ndtr

from model import blocks
from model.blocks import head_to_head_x as hx
from model.blocks import mm_ratings as mm
from model.blocks._origin import ORIGIN

RESULTS = ["placing_numerical", "bfsp"]
BOTH = ["mm_ratings", "head_to_head_x"]
START = pd.Timestamp("1970-01-01") + pd.Timedelta(days=ORIGIN)


def _races(n_days=200, first=900, seed=3, per_day=3) -> pd.DataFrame:
    """n_days of racing from ORIGIN + first: three courses (turf, all-weather and turf at one of them, jumps), horses
    that come and go, non-finishers, a few unnamed riders."""
    rng = np.random.default_rng(seed)
    ability, rows = rng.normal(0, 0.8, 400), []
    for d in range(n_days):
        pool = np.arange(d, d + 150)                                   # names keep arriving
        for t in range(per_day):
            code = ("Turf", "Polytrack", "Jumps")[(d + t) % 3]
            jumps = code == "Jumps"
            n = int(rng.integers(5, 13))
            h = rng.choice(pool, n, replace=False)
            chance = np.exp(ability[h] + rng.normal(0, 0.3, n))
            pos = np.argsort(np.argsort(-(ability[h] + rng.gumbel(size=n)))) + 1.0
            if jumps and rng.random() < 0.4:
                pos[pos == n] = np.nan
            stalls = rng.permutation(n) + 1.0
            for i in range(n):
                rows.append({
                    "raceid": f"{d:04d}{t}", "race_date": START + pd.Timedelta(days=first + d),
                    "race_time": f"{1 + t}.10", "track": "Cheltenham" if jumps else "Lingfield", "surface_type": code,
                    "race_type": "Handicap Hurdle" if jumps else "Handicap", "dist_furlongs": 16.0 if jumps else 7.0,
                    "horse_name": f"{(h[i] * 7919) % 997:03d}h{h[i]}", "trainer": f"T{(h[i] * 31) % 23}",
                    "jockey_name": f"J{int(rng.integers(0, 30))}" if rng.random() > 0.01 else "",
                    "stallion": f"S{h[i] % 17}", "placing_numerical": pos[i], "number_of_runners": float(n),
                    "stall": np.nan if jumps else stalls[i], "bfsp": max(1.02, chance.sum() / chance[i])})
    return pd.DataFrame(rows)


@pytest.fixture
def short_reach(monkeypatch):
    monkeypatch.setattr(mm, "WINDOW", 60)


def _built(df, name):
    return blocks.load(name).build(df)[list(blocks.load(name).FEATURES)]


@pytest.mark.parametrize("name", BOTH)
def test_the_later_rows_do_not_matter(name, short_reach):
    """A block built to a day gives that day what the block built on everything gives it: later names, prices and
    results are not there, not even as a numbering."""
    df = _races()
    full = _built(df, name)
    for cut in (30, 89, 90, 91, 150):                                   # day 90 is ORIGIN + 990, a snapshot
        on = (df["race_date"] <= df["race_date"].min() + pd.Timedelta(days=cut)).to_numpy()
        pd.testing.assert_frame_equal(_built(df[on], name), full[on], check_exact=True)


def test_the_snapshots_count_from_the_origin(short_reach):
    """A history that starts nine days later gives the same strengths once the window is inside both."""
    df = _races()
    late = df[df["race_date"] >= df["race_date"].min() + pd.Timedelta(days=9)]
    after = (late["race_date"] >= df["race_date"].min() + pd.Timedelta(days=9 + mm.WINDOW + mm.SNAP_DAYS)).to_numpy()
    assert after.sum() > 500
    full = _built(df, "mm_ratings")
    pd.testing.assert_frame_equal(_built(late, "mm_ratings")[after], full.loc[late.index[after]], check_exact=True)
    rated = full["mmr_h"].groupby(df["race_date"]).apply(lambda s: s.notna().any())
    first = rated.index[rated][0]
    assert (first - START).days % mm.SNAP_DAYS == 0


@pytest.mark.parametrize("name", BOTH)
def test_the_card_reads_what_training_read(name, short_reach):
    df = _races()
    full = _built(df, name)
    for d in (89, 90, 131):
        day = df["race_date"].min() + pd.Timedelta(days=d)
        live = df[df["race_date"] <= day].reset_index(drop=True)
        card = (live["race_date"] == day).to_numpy()
        live.loc[card, RESULTS] = np.nan
        live.loc[live.index[~card][::101], "bfsp"] = np.nan           # runs with no price are in the table, not the matrix
        keep = card | live["bfsp"].notna().to_numpy()
        out, cols = blocks.attach_as_trained(live, [name], card=card)
        same = _built(df[df["race_date"] <= day].reset_index(drop=True)[keep], name)
        pd.testing.assert_frame_equal(out.loc[card, cols], same.loc[card[keep]], check_exact=True)
        assert full.loc[(df["race_date"] == day).to_numpy()].notna().any().all()


# ---- mm_ratings

def test_an_unseen_name_reads_the_same_wherever_it_sorts():
    df = _races(n_days=80)
    day = df["race_date"].max()
    new = df[df["race_date"] == day].groupby("raceid").head(3).index
    df.loc[new, "horse_name"] = [("aaa", "mmm", "zzz")[k % 3] + str(k) for k in range(len(new))]
    df.loc[new, "trainer"] = [("aaa", "mmm", "zzz")[k % 3] for k in range(len(new))]
    out = mm.build(df)
    assert (out.loc[new, ["mmr_h", "mmr_h_w", "mmr_tr"]] == 0).all().all()
    df.loc[new[0], "horse_name"] = ""
    assert np.isnan(mm.build(df).loc[new[0], "mmr_h"])


def test_the_stall_third_is_of_the_declared_field():
    """Twelve declared, two withdrawn: the results say ten ran, the card said twelve. The same runner, the same third."""
    df = _races(n_days=80, seed=4)
    day = df["race_date"].max()
    flat = df[(df["race_date"] == day) & (df["track"] == "Lingfield")]
    race = flat[flat["raceid"] == flat["raceid"].iloc[0]].iloc[[0] * 10].reset_index(drop=True)
    race["horse_name"], race["stall"] = [f"new{i}" for i in range(10)], [1.0, 2, 3, 4, 5, 7, 8, 9, 10, 12]
    ran = pd.concat([df[df["race_date"] < day], race.assign(number_of_runners=10.0)], ignore_index=True)
    card = pd.concat([df[df["race_date"] < day], race.assign(number_of_runners=12.0)], ignore_index=True)
    a, b = mm.build(ran)["mmr_draw"].tail(10).to_numpy(), mm.build(card)["mmr_draw"].tail(10).to_numpy()
    np.testing.assert_array_equal(a, b)
    assert len(set(a[:4])) == 1 and len(set(a[4:7])) == 1 and len(set(a[7:])) == 1 and len(set(a)) == 3


def test_the_turf_and_the_all_weather_draws_are_apart():
    """One course, low stalls win on the turf and high ones on the all-weather."""
    df = _races(n_days=120, seed=5)
    df = df[df["track"] == "Lingfield"].reset_index(drop=True)
    sign = np.where(df["surface_type"] == "Turf", 1.0, -1.0)
    rng = np.random.default_rng(0)
    df["placing_numerical"] = (sign * df["stall"] + rng.normal(0, 3, len(df))).groupby(df["raceid"]).rank()
    df["bfsp"] = df["number_of_runners"]
    out = mm.build(df)
    last = df["race_date"] >= df["race_date"].max() - pd.Timedelta(days=20)
    low, turf = df["stall"] <= df["number_of_runners"] / 3, df["surface_type"] == "Turf"
    assert out.loc[last & low & turf, "mmr_draw"].mean() > 0.3 > -0.3 > out.loc[last & low & ~turf, "mmr_draw"].mean()


def test_the_fit_is_the_maximum_of_its_likelihood():
    """Against a direct maximisation coded from the definition: two entity lists, one with missing names, a price share
    and its exponents."""
    rng = np.random.default_rng(0)
    R, E, n = 80, 12, 6
    race = np.repeat(np.arange(R), n)
    one = np.concatenate([rng.choice(E, n, replace=False) for _ in range(R)])
    two = np.where(rng.random(R * n) < 0.1, -1, rng.integers(0, 5, R * n))
    pos = np.concatenate([rng.permutation(n) + 1.0 for _ in range(R)])
    pos[rng.random(R * n) < 0.1] = np.nan
    pos[:2] = 1.0                                                       # a dead heat: that race has no choice to read
    w = np.repeat(rng.random(R), n)
    x = np.log(rng.dirichlet(np.ones(n), R).ravel())
    (g1, g2), _, lam = mm.fit(race, pos, w, [one, two], x)
    assert lam[0] == 1.0 and all(0 < a < 1.5 for a in lam)

    def loss(q):
        s, total = x + q[one] + np.where(two >= 0, q[E + np.maximum(two, 0)], 0.0), 0.0
        for r in range(R):
            left = list(range(r * n, r * n + n))
            for t, a in enumerate(lam, start=1):
                took = [i for i in left if pos[i] == t]
                if len(took) != 1 or len(left) < 2:
                    break
                total += w[took[0]] * (a * s[took[0]] - np.log(np.exp(a * s[left]).sum()))
                left.remove(took[0])
        return -(total + mm.PRIOR * (q - np.exp(q)).sum())

    best = minimize(loss, np.zeros(E + 5), method="BFGS", options={"gtol": 1e-7}).x
    np.testing.assert_allclose(np.r_[g1, g2], best, atol=2e-6)


@pytest.mark.parametrize("sign", [-1.0, 0.0, 1.0])
def test_a_price_that_says_nothing_or_the_reverse_still_gives_a_fit(sign):
    """Wild prices that the finishing order follows, ignores or reverses: the exponents stop at 0 and 2, no strength is NaN."""
    rng = np.random.default_rng(6)
    race, q = np.repeat(np.arange(300), 10), rng.normal(0, 4, 3000)
    x = q - np.log(np.bincount(race, np.exp(q)))[race]
    pos = pd.Series(-sign * q + (sign == 0) * rng.random(3000)).groupby(race).rank().to_numpy()
    (g,), _, lam = mm.fit(race, pos, np.ones(3000), [rng.integers(0, 40, 3000)], x)
    assert np.isfinite(g).all() and np.abs(g).max() < 3 and lam[0] == 1.0 and all(0.0 <= a <= 2.0 for a in lam)


def _normal_races(seed, races=6000, yards=80, effect=0.0):
    """Races where performances are normal and the price is the exact chance of winning, blind to the yard's effect;
    yards differ in the class of their horses. Returns race, yard, log share, position, the effects."""
    rng = np.random.default_rng(seed)
    size = rng.integers(5, 14, races)
    race = np.repeat(np.arange(races), size)
    first = np.r_[0, np.cumsum(size)[:-1]]
    yard = rng.integers(0, yards, len(race))
    seen = 0.62 * (rng.normal(size=len(race)) + rng.normal(0, 0.6, yards)[yard])
    share = np.zeros(len(race))
    for z in np.arange(-6, 9, 0.15):
        c = log_ndtr(z - seen)
        share += np.exp(-0.5 * (z - seen) ** 2 + np.add.reduceat(c, first)[race] - c)
    share /= np.bincount(race, share)[race]
    true = rng.normal(0, effect, yards) if effect else np.zeros(yards)
    lat = seen + true[yard] + rng.normal(size=len(race))
    order = np.lexsort((-lat, race))
    pos = np.empty(len(race))
    pos[order] = np.arange(len(race)) - first[race[order]] + 1.0
    return race, yard, np.log(share), pos, true, size[race]


def test_the_price_fit_does_not_lean_with_the_price(monkeypatch):
    race, yard, x, pos, _, n = _normal_races(1)
    price = np.bincount(yard, x + np.log(n)) / np.bincount(yard)
    ones = np.ones(len(race))
    (g,), _, lam = mm.fit(race, pos, ones, [yard], x)
    assert lam[0] == 1.0 and 0.65 < lam[1] < 0.85 and lam[1] > lam[2] > lam[3] > 0.4
    assert abs(np.polyfit(price, g, 1)[0]) < 0.05
    monkeypatch.setattr(mm, "_exponents", lambda *a: [1.0] * mm.STAGES)            # as first written
    (g,), _, _ = mm.fit(race, pos, ones, [yard], x)
    assert np.polyfit(price, g, 1)[0] < -0.12


def test_the_price_fit_gives_a_known_effect_back_better_than_the_winner_alone(monkeypatch):
    race, yard, x, pos, true, _ = _normal_races(2, effect=0.1)
    ones = np.ones(len(race))
    all_four = np.corrcoef(mm.fit(race, pos, ones, [yard], x)[0][0], true)[0, 1]
    monkeypatch.setattr(mm, "STAGES", 1)
    winner = np.corrcoef(mm.fit(race, pos, ones, [yard], x)[0][0], true)[0, 1]
    assert all_four > 0.85 and all_four > winner


# ---- head_to_head_x

def _by_hand(df, name, against_price=True):
    """hx_<..> as the docstring says it, pair by pair (a small frame)."""
    day = (df["race_date"] - START).dt.days.to_numpy()
    p, who = 1.0 / df["bfsp"].to_numpy(), df[name].to_numpy()
    rank = df["placing_numerical"].fillna(np.inf).to_numpy()
    pairs = [(i, j) for _, g in df.groupby("raceid") for i in g.index for j in g.index if i != j]
    won = {(i, j): float(rank[i] < rank[j]) for i, j in pairs if rank[i] != rank[j]}
    decay = lambda d, e: 0.5 ** ((d - e) / hx.HALF)                                          # noqa: E731
    cell = lambda i, j: (min(int(abs(np.log(p[i] / p[j])) / hx.STEP), hx.STEPS - 1),         # noqa: E731
                         int(np.digitize(1 / max(p[i], p[j]), hx.LEVELS)))
    table: dict = {}
    for (i, j), a in won.items():
        if p[i] > p[j]:
            table.setdefault(cell(i, j), []).append((day[i], a - p[i] / (p[i] + p[j])))

    def expect(i, j):
        if not against_price:
            return 0.5
        old = [(decay(day[i], d), v) for d, v in table.get(cell(i, j), []) if d < day[i]]
        miss = sum(w * v for w, v in old) / (sum(w for w, _ in old) + hx.PRIOR)
        return p[i] / (p[i] + p[j]) + np.sign(p[i] - p[j]) * miss

    met: dict = {}
    for (i, j), a in won.items():
        met.setdefault((who[i], who[j]), []).append((day[i], a - expect(i, j)))
    out: dict = {}
    for i, j in pairs:
        if who[i] and who[j] and who[i] != who[j]:
            old = [(decay(day[i], d), v) for d, v in met.get((who[i], who[j]), []) if d < day[i]]
            k = sum(w for w, _ in old)
            out.setdefault(i, []).append((sum(w * v for w, v in old) / (k + hx.K), k))
    return pd.DataFrame({i: (np.mean([e for e, _ in v]), np.mean([k for _, k in v]), min(e for e, _ in v))
                         for i, v in out.items()}, index=["edge", "n", "min"]).T.reindex(df.index)


@pytest.mark.parametrize("block", [40, 10 ** 6])
def test_the_head_to_head_is_what_it_says_whatever_the_block(block, monkeypatch):
    monkeypatch.setattr(hx, "BLOCK", block)
    df = _races(n_days=30, per_day=2)
    out = hx.build(df)
    for tag, name in (("jk", "jockey_name"), ("tr", "trainer")):
        want = _by_hand(df, name)
        for col, v in ((f"hx_{tag}", "edge"), (f"hx_{tag}_n", "n"), (f"hx_{tag}_min", "min")):
            np.testing.assert_allclose(out[col].to_numpy(), want[v].to_numpy(), atol=1e-12, err_msg=col)
    raw = _by_hand(df, "jockey_name", against_price=False)["edge"]
    np.testing.assert_allclose(out["hx_jk_raw"].to_numpy(), raw.to_numpy(), atol=1e-12)


def test_the_pairs_are_held_a_block_at_a_time(monkeypatch):
    monkeypatch.setattr(hx, "BLOCK", 2000)
    rng = np.random.default_rng(0)
    race = np.repeat(np.arange(3000), rng.integers(1, 33, 3000))
    code = rng.integers(-1, 200, len(race))
    n = np.bincount(race)[race]
    whole, seen, sizes = np.where((code >= 0) & (n <= hx.MAX_FIELD), n - 1, 0), np.zeros(len(race), dtype=int), []
    done: set = set()
    for i, j in hx._pairs(race, code):
        assert (race[i] == race[j]).all() and (i != j).all()
        assert not done & set(code[i])                                  # a code's pairs are all in one block
        done |= set(code[i])
        seen += np.bincount(i, minlength=len(race))
        sizes.append(len(i))
    np.testing.assert_array_equal(seen, whole)
    assert max(sizes) <= 2000 + np.bincount(code[code >= 0], whole[code >= 0]).max() * 1.2


def test_the_expectation_is_the_markets_own_record():
    """Where performances are normal, p_i / (p_i + p_j) has the shorter price ahead too often; the rate of earlier days
    does not. With no history the expectation is p_i / (p_i + p_j)."""
    race, _, x, pos, _, _ = _normal_races(3, races=4000)
    day, p = race // 10 + ORIGIN, np.exp(x)
    miss, days = hx.market_miss(race, day, p, pos)
    assert (miss[:, 0] == 0).all()
    prices, record = [], []
    for i, j in hx._pairs(race, race):
        keep = (p[i] > p[j]) & (day[i] >= ORIGIN + 200)
        i, j = i[keep], j[keep]
        ahead, e = (pos[i] < pos[j]).astype(float), p[i] / (p[i] + p[j])
        prices.append(ahead - e)
        record.append(ahead - e - miss[hx._step(p, i, j), np.searchsorted(days, day[i])])
    assert np.concatenate(prices).mean() < -0.05 and abs(np.concatenate(record).mean()) < 0.01


def test_a_rider_on_the_shorter_price_is_not_marked_down_for_it(monkeypatch):
    """Riders alike in all but the prices of their mounts: the edge does not follow the price."""
    race, _, x, pos, _, n = _normal_races(4, races=4000)
    rng = np.random.default_rng(1)
    rider = np.clip((x + np.log(n) + rng.normal(0, 0.7, len(x)) + 3) * 5, 0, 29).astype(int)
    df = pd.DataFrame({"raceid": race, "race_date": START + pd.to_timedelta(race // 10, unit="D"), "race_time": "1.10",
                       "track": "York", "horse_name": [f"h{i}" for i in range(len(x))], "trainer": "",
                       "jockey_name": [f"J{r}" for r in rider], "placing_numerical": pos,
                       "bfsp": np.maximum(1.01, np.exp(-x))})
    late = (df["race_date"] >= START + pd.Timedelta(days=300)).to_numpy()
    now = np.polyfit(rider[late], hx.build(df)["hx_jk"].to_numpy()[late], 1)[0]
    record = hx.market_miss
    monkeypatch.setattr(hx, "market_miss", lambda *a: (0.0 * record(*a)[0], record(*a)[1]))        # as first written
    then = np.polyfit(rider[late], hx.build(df)["hx_jk"].to_numpy()[late], 1)[0]
    assert then < 0 and abs(now) < 0.25 * abs(then)

"""Every drop-in block in model/blocks, through the same tests, automatically.

A block is found by being a module in model/blocks; nothing registers it. Each is
built on the metrics engine's output for a synthetic history -- three courses,
flat, all-weather and jumps, several goings and stall positions, non-finishers,
recurring horses, trainers and jockeys -- and must:

- keep the contract (FEATURES added, none of them post-race, the row count kept);
- move none of a day's features when that day's results, margins, comments and
  prices are scrambled, or blanked as they are on the 06:00 card;
- move some later day's features when they are (the block reads history at all;
  a block with no results-driven feature says so with READS_RESULTS = False);
- give each row the same values whatever order the rows arrive in;
- give each row the same values whether or not later days are on the frame: the rows
  are removed, not only their results changed;
- produce something: no feature entirely empty over the history.

Synthetic frames test mechanics only; nothing is trained or evaluated on them.
"""
import numpy as np
import pandas as pd
import pytest

from model import blocks
from model.blocks import _origin
from model.custom_metrics import CustomMetricsEngine
from model.race_shape import day_index

#: a leak moves a feature by its own scale; a pandas release that sums a group in another order moves it in the
#: last bit (pandas 3.1.1 against 2.2.3: at most 1.8e-15, outputs/horse_v0_20261118/report.md). The tests look for
#: the first, not the second.
LEAK_ATOL = 1e-12

KEY = ["race_date", "track", "race_time", "horse_name"]
RESULTS = ["placing_numerical", "place", "total_dst_bt", "distbt", "comment", "comptime",
           "comptime_numeric", "bfsp", "bfsp_place", "odds"]
COMMENTS = ["led, kept on", "made all", "prominent, weakened", "tracked leaders, one pace",
            "chased leaders, no extra", "mid-division, stayed on", "held up, headway 2f out",
            "in rear, never dangerous", "towards rear, short of room, ran on late", "pulled up"]
TRACKS = [("York", "Turf", "Flat", 6.0, "Handicap"), ("Kempton", "Standard", "Flat", 7.0, "Handicap"),
          ("Cheltenham", "Turf", "Hurdle", 16.0, "Handicap Hurdle")]
FLIP_DAY = pd.Timestamp("2025-02-20")
#: the frame is cut after this day, the 45th of 60: TEST_REACH's snapshots of 3 days fall on it and on FLIP_DAY, and a new
#: sire season of 15 days begins after it
CUT_DAY = pd.Timestamp("2025-02-14")


def _history(n_days=60, seed=11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2025-01-01") + pd.Timedelta(days=d)
        for t, (track, surface, rtype, dist, rname) in enumerate(TRACKS):
            if rng.random() < 0.3 and day != FLIP_DAY:        # every course races on the flip day
                continue
            n = int(rng.integers(6, 11))
            horses = rng.choice(70, n, replace=False) + 100 * t      # each course its own pool
            order = rng.permutation(n)
            finishers = n - int(rng.random() < 0.3)                  # now and then one pulls up
            going = rng.choice(["Good", "Soft", "Good to Firm", "Heavy"]) if surface == "Turf" else "Standard"
            cum = 0.0
            for rank, i in enumerate(order):
                h = int(horses[i])
                fin = rank < finishers
                if fin and rank > 0:
                    cum += float(rng.choice([0.1, 0.5, 1.0, 2.0, 4.0, 9.0]))
                rows.append({
                    "race_date": day, "race_time": f"{1 + t}.{15 * (d % 3):02d}", "track": track,
                    "horse_name": f"h{h}", "jockey_name": f"j{int(rng.integers(0, 15))}",
                    "trainer": f"T{h % 9}", "stall": i + 1 if rtype == "Flat" else np.nan,
                    "draw": i + 1 if rtype == "Flat" else np.nan, "number_of_runners": n,
                    "dist_furlongs": dist, "race_distance": f"{int(dist)}f", "yards": int(dist * 220),
                    "going_description": going, "race_type": rname, "race_code": "F" if rtype == "Flat" else "H",
                    "race_class": str(int(rng.integers(2, 7))), "race_name": rname, "major": "N",
                    "race_restrictions_age": "3yo+", "prize_money": str(int(rng.integers(3, 30)) * 1000),
                    "placing_numerical": rank + 1 if fin else np.nan, "place": str(rank + 1) if fin else "PU",
                    "total_dst_bt": ("0" if rank == 0 else f"{cum:.2f}") if fin else "",
                    "distbt": "" if rank == 0 or not fin else "1",
                    "comment": COMMENTS[-1] if not fin else COMMENTS[int(rng.integers(0, len(COMMENTS) - 1))],
                    "comptime_numeric": 72.0 + rng.normal(), "comptime": "1:12.00",
                    "official_rating": 60 + h % 40, "median_or": 75, "max_or_in_race": 99,
                    "pounds": 120 + int(rng.integers(0, 20)), "jockeys_claim": 0, "card_no": i + 1,
                    "odds": float(rng.uniform(2, 30)), "fav": "", "bfsp": float(rng.uniform(1.5, 60)),
                    "bfsp_place": float(rng.uniform(1.1, 10)), "plcs_paid": 3, "bf_plcs_paid": 3,
                    "horse_age": 3 + h % 6, "horse_sex": "G", "days_since_lr": int(rng.integers(7, 90)),
                    "career_runs": h % 20, "stallion": f"S{h % 7}", "dam": f"D{h % 11}",
                    "dam_stallion": f"S{(h + 3) % 7}", "surface_type": surface, "horse_prizewin": "1000",
                    "headgear": "b" if h % 5 == 0 else "", "rail_move": "", "track_direction": "L",
                    "stall_positioning": rng.choice(["Stands", "Far", "Centre"]) if rtype == "Flat" else "",
                    "horse_code": f"hc{h}",
                })
    return pd.DataFrame(rows)


def _scrambled(df: pd.DataFrame, rng) -> pd.DataFrame:
    out = df.copy()
    on = out["race_date"] == FLIP_DAY
    for _, idx in out[on].groupby(["track", "race_time"]).groups.items():
        idx = list(idx)
        p = rng.permutation(len(idx))
        out.loc[idx, RESULTS] = out.loc[idx, RESULTS].to_numpy()[p]
    return out


def _blanked(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.loc[out["race_date"] == FLIP_DAY, RESULTS] = np.nan
    return out


def _grown(frame: pd.DataFrame) -> pd.DataFrame:
    """After CUT_DAY every third horse, sire, dam, rider and yard is one not seen before, its name before all others in
    the alphabet: codes and keys numbered over the whole frame move, and no earlier row may notice."""
    out = frame.copy()
    late = out["race_date"] > CUT_DAY
    for c in ("horse_name", "jockey_name", "trainer", "stallion", "dam", "dam_stallion"):
        new = late & (pd.factorize(out[c], sort=True)[0] % 3 == 0)
        out.loc[new, c] = "0" + out.loc[new, c].astype(str)
    return out


@pytest.fixture(scope="module")
def engine_frames():
    base = _history()
    assert (base["race_date"] == FLIP_DAY).sum() > 10
    rng = np.random.default_rng(5)
    run = lambda f: CustomMetricsEngine().calculate_all(f)          # noqa: E731
    out = {"base": run(base), "scrambled": run(_scrambled(base, rng)), "blanked": run(_blanked(base))}
    return out | {"grown": _grown(out["base"]), "cut": out["base"][out["base"]["race_date"] <= CUT_DAY]}


@pytest.fixture(scope="module")
def built(engine_frames):
    """A block's features on one of the frames, built once: every test of a block runs on the same TEST_REACH."""
    held: dict = {}

    def get(name, which="base"):
        if (name, which) not in held:
            held[name, which] = _block_on(engine_frames[which], name)
        return held[name, which]
    return get


@pytest.fixture(autouse=True)
def _reach(request, monkeypatch):
    """A block whose readings reach further back than this 60-day history (a year, for seasonality)
    names the constants that set the reach in TEST_REACH, with values the history exercises: the
    lag, card, order and READS tests then run the same code on a reach they can see. Its own tests
    check the real reach."""
    name = getattr(getattr(request.node, "callspec", None), "params", {}).get("name")
    for block in blocks.build_order([name]) if name in BLOCKS else ():      # and the blocks it reads (AFTER)
        mod = blocks.load(block)
        for const, value in getattr(mod, "TEST_REACH", {}).items():
            assert hasattr(mod, const), f"TEST_REACH names {const}, which {block} does not define"
            monkeypatch.setattr(mod, const, value)


def _block_on(frame, name):
    out, cols = blocks.attach(frame.copy(), [name])
    return out.set_index(KEY)[cols].sort_index()


BLOCKS = blocks.names()


def test_the_package_has_blocks():
    assert "form_variants" in BLOCKS


@pytest.mark.parametrize("name", BLOCKS)
def test_the_contract(name, engine_frames):
    mod = blocks.load(name)
    assert mod.__doc__ and len(mod.__doc__.strip()) > 40, "say what the block measures"
    frame = engine_frames["base"]
    out, cols = blocks.attach(frame.copy(), [name])
    assert cols == list(mod.FEATURES) and set(cols) <= set(out.columns)
    assert len(out) == len(frame)
    assert not set(cols) & set(frame.columns), "a block adds columns, it does not overwrite the engine's"
    assert not set(cols) & blocks.post_race(name)
    empty = [c for c in cols if not np.isfinite(pd.to_numeric(out[c], errors="coerce")).any()]
    assert not empty, f"entirely empty on the history: {empty[:10]}"


@pytest.mark.parametrize("change", ["scrambled", "blanked"])
@pytest.mark.parametrize("name", BLOCKS)
def test_a_days_own_results_move_none_of_its_features(name, change, built):
    a, b = built(name), built(name, change)
    day = a.index.get_level_values("race_date") == FLIP_DAY
    assert day.sum() > 10
    pd.testing.assert_frame_equal(a[day], b[day], check_exact=False, rtol=0, atol=LEAK_ATOL)


@pytest.mark.parametrize("name", BLOCKS)
def test_later_days_read_the_days_results(name, built):
    if not getattr(blocks.load(name), "READS_RESULTS", True):
        pytest.skip("the block reads no results")
    a, b = built(name), built(name, "scrambled")
    later = a.index.get_level_values("race_date") > FLIP_DAY
    moved = [c for c in a.columns
             if not np.array_equal(a.loc[later, c].to_numpy(float), b.loc[later, c].to_numpy(float), equal_nan=True)]
    assert moved, "no feature of any later day moved: the block does not read history"


@pytest.mark.parametrize("name", BLOCKS)
def test_the_row_order_does_not_matter(name, engine_frames, built):
    frame = engine_frames["base"]
    a = built(name)
    shuffled = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)
    b = _block_on(shuffled, name)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", BLOCKS)
def test_later_days_change_no_earlier_row(name, built):
    """The matrix holds the days after a row's, the 06:00 card does not: a value that reads which later rows exist (a
    code, a key or a constant made over the whole frame) differs between the two. Scrambling results, as above, removes
    no row, and missed sire_season's (24 Dec 2026)."""
    full, cut = built(name, "grown"), built(name, "cut")
    day = full.index.get_level_values("race_date")
    assert (day == CUT_DAY).any() and (day > CUT_DAY).sum() > 100
    assert 2 * getattr(blocks.load(name), "SNAP_DAYS", 0) < (CUT_DAY - day.min()).days, "too short to refit in"
    pd.testing.assert_frame_equal(full[day <= CUT_DAY], cut, check_exact=False, rtol=0, atol=LEAK_ATOL)


@pytest.mark.parametrize("name", [n for n in BLOCKS if getattr(blocks.load(n), "READS", None) is not None])
def test_reads_names_every_column_the_block_reads(name, engine_frames):
    """The live path copies only a block's READS; built on those alone it must give
    exactly what it gives on the whole frame (a column read but not declared comes
    back as NaN or a KeyError, and fails here)."""
    mod = blocks.load(name)
    frame, _ = blocks.attach(engine_frames["base"].copy(), list(getattr(mod, "AFTER", ())))
    assert all(c in frame.columns for c in mod.READS), [c for c in mod.READS if c not in frame.columns]
    full = mod.build(frame.copy())
    narrow = mod.build(frame[list(dict.fromkeys(mod.READS))].copy())
    for c in mod.FEATURES:
        np.testing.assert_array_equal(pd.to_numeric(full[c]).to_numpy(float),
                                      pd.to_numeric(narrow[c]).to_numpy(float), err_msg=c)


@pytest.mark.parametrize("name", BLOCKS)
def test_what_a_block_declares_for_serving_is_real(name):
    """ENGINE names engine flags, AFTER names blocks: a typo would leave the live
    path building a block on columns nobody made."""
    import inspect
    from model.custom_metrics import CustomMetricsEngine as E
    mod = blocks.load(name)
    flags = set(inspect.signature(E.__init__).parameters) - {"self"}
    assert set(getattr(mod, "ENGINE", ())) <= flags
    assert set(getattr(mod, "AFTER", ())) <= set(BLOCKS) - {name}


# ---- single precision as the features are written (20 Nov 2026: the fits lost at the matrix's memory peak)

def test_features_stored_single_are_the_double_ones_cast_once(engine_frames):
    """blocks.attach(single_unless=reads) writes each float64 feature no named block reads as float32. It must be
    the value a float64 build cast afterwards gives, and a feature another block reads must stay double (a block
    computing from a rounded input would move its features)."""
    named = ["debut", "pace_v2", "market_rating"]              # debut reads market_rating and three more (AFTER)
    reads = blocks.reads_of(named)
    assert reads is not None and "mr_lshare" in reads and "rs_epf" in reads
    double, cols = blocks.attach(engine_frames["base"].copy(), named)
    single, cols2 = blocks.attach(engine_frames["base"].copy(), named, single_unless=reads)
    assert cols == cols2
    built = [f for n in blocks.build_order(named) for f in blocks.load(n).FEATURES]
    cast = [c for c in built if single[c].dtype == np.float32]
    assert cast and all(c not in reads for c in cast)
    for c in built:
        want = double[c].to_numpy()
        if c in cast:
            want = want.astype(np.float32)
        else:
            assert single[c].dtype == double[c].dtype, c
        np.testing.assert_array_equal(single[c].to_numpy(), want, err_msg=c)


def test_reads_of_is_unknown_when_a_block_declares_none(monkeypatch):
    mod = blocks.load("pace_v2")
    assert blocks.reads_of(["pace_v2"]) == set(mod.READS)
    monkeypatch.delattr(mod, "READS")
    assert blocks.reads_of(["pace_v2"]) is None


# ---- the repairs of 24 Dec 2026 (sire_season, public_r2, closed_form, time_projection, schedule_strength)

def _from_origin(frame: pd.DataFrame) -> pd.DataFrame:
    """The history moved to begin on 1 January 2018, as the matrix does."""
    return frame.assign(race_date=frame["race_date"] - (frame["race_date"].min() - pd.Timestamp("2018-01-01")))


def test_the_calendar_starts_on_1_january_2018():
    d0 = int(day_index(pd.DataFrame({"race_date": ["2018-01-01"]}))[0])
    assert _origin.ORIGIN == d0
    days = lambda first, last: np.array([-1, last, first])                       # noqa: E731
    assert list(_origin.snapshots(days(d0, d0 + 95), 30)) == [d0 + 30, d0 + 60, d0 + 90]       # as from the first day
    assert list(_origin.snapshots(days(d0 - 33, d0 + 60), 30)) == [d0 - 30, d0, d0 + 30, d0 + 60]      # earlier, and ...
    assert list(_origin.snapshots(days(d0 + 30, d0 + 95), 30)) == [d0 + 60, d0 + 90]                  # later: the same days
    assert not list(_origin.snapshots(np.array([-1]), 30))
    for reach in (blocks.load(n).TEST_REACH["SNAP_DAYS"] for n in ("closed_form", "mm_ratings", "time_projection", "class_move")):
        assert all((int(day_index(pd.DataFrame({"race_date": [t]}))[0]) - d0) % reach == 0 for t in (FLIP_DAY, CUT_DAY))


#: the columns that read the WINDOW and no further (a time figure reads the course's standards from every earlier day)
@pytest.mark.parametrize("name, cols", [
    ("closed_form", [f"cf_{m}_{e}" for m in "ncx" for e in ("h", "tr", "jk", "sr", "h_z", "field")]),
    ("time_projection", ["tp_h_n"]),
    ("sire_season", ["ss2_season", "ss2_volume"])])
def test_a_history_starting_later_keeps_the_calendar(name, cols, engine_frames, monkeypatch):
    """Seven days fewer, all outside the WINDOW of 15: the same snapshots and seasons, so the same values."""
    frame = _from_origin(engine_frames["base"])
    first = frame["race_date"].min()
    if hasattr(blocks.load(name), "WINDOW"):
        monkeypatch.setattr(blocks.load(name), "WINDOW", 15)
    a = _block_on(frame, name)
    b = _block_on(frame[frame["race_date"] >= first + pd.Timedelta(days=7)], name)
    a, b = (x.loc[x.index.get_level_values("race_date") >= first + pd.Timedelta(days=30), cols] for x in (a, b))
    assert len(a) > 100 and a.notna().any().all()
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0, atol=LEAK_ATOL)


@pytest.mark.parametrize("name", ["sire_season", "closed_form", "time_projection", "class_move"])
def test_a_history_from_the_origin_cut_at_a_day(name, engine_frames):
    """As the matrix lies: the same with the history beginning on the first day the calendar counts from."""
    full, cut = (_block_on(_from_origin(engine_frames[k]), name) for k in ("grown", "cut"))
    pd.testing.assert_frame_equal(full.loc[cut.index], cut, check_exact=False, rtol=0, atol=LEAK_ATOL)


def test_last_season_is_the_same_sires(monkeypatch):
    """A: one runner a day for 30 days of the first season, two a day in the second; B: the second season only."""
    mod = blocks.load("sire_season")
    runs = [("A", d) for d in range(30)] + [(s, 365 + d) for d in range(30) for s in ("A", "A", "B")]
    df = pd.DataFrame(runs, columns=["stallion", "d"])
    df["race_date"] = pd.Timestamp("2018-01-01") + pd.to_timedelta(df["d"], unit="D")
    df["raceid"], df["horse_name"] = df["d"], [f"h{i}" for i in range(len(df))]
    s = np.where(df["stallion"] == "B", 0.9, np.where(df["d"] < 365, 0.1, 0.3))
    monkeypatch.setattr(mod._resid, "price_residual", lambda *a: (s, s))
    out = mod.build(df)
    at = out[(out["d"] == 380) & (out["stallion"] == "A")]
    np.testing.assert_allclose(at["ss2_volume"], np.log(30 / 15))
    np.testing.assert_allclose(at["ss2_trend_s"], 0.3 - 0.1)
    assert out.loc[out["stallion"] == "B", ["ss2_volume", "ss2_trend_s"]].isna().all().all()


@pytest.mark.parametrize("first", ["2017-07-01", "2018-01-01", "2020-01-01"])
def test_a_sires_season_whatever_year_the_frame_starts(first):
    """O runs from the first day: established, not new, even where the frame starts years after 2018. N starts later."""
    df = pd.DataFrame([(s, d) for d in range(0, 1500, 20) for s in ("O", "N") if s == "O" or d >= 500], columns=["stallion", "d"])
    df["race_date"] = pd.Timestamp(first) + pd.to_timedelta(df["d"], unit="D")
    df["raceid"], df["horse_name"] = df["d"], "h"
    out = blocks.load("sire_season").build(df)
    year = (df["race_date"] - pd.Timestamp("2018-01-01")).dt.days // 365
    new = df["stallion"] == "N"
    assert (out.loc[~new, "ss2_season"] == 4).all()
    np.testing.assert_array_equal(out.loc[new, "ss2_season"], (year - year[new].min() + 1).clip(upper=4)[new])


@pytest.mark.parametrize("switch", ["", "1224"])
def test_public_r2_files_non_handicap_with_the_non_handicaps(switch, engine_frames, monkeypatch):
    monkeypatch.setenv(blocks.feature_fixes.FLAG, switch)
    base = engine_frames["base"]
    other = base["race_time"].str.endswith("0.00") | base["race_time"].str.endswith(".15")

    def on(kind):
        return _block_on(base.assign(race_type=base["race_type"].where(~other, kind), race_name=""), "public_r2")
    a, b, c = on("Non-Handicap"), on("Conditions"), on("Handicap")
    assert a["pr_hcap"].notna().sum() > 100 and not a["pr_hcap"].equals(c["pr_hcap"])
    pd.testing.assert_frame_equal(a, b)


def test_a_margin_is_read_by_the_parser_and_an_unknown_one_left_out(engine_frames):
    from model.blocks.closed_form import capped_margin
    df = pd.DataFrame({"placing_numerical": [1, 2, 3, 4, 5, np.nan], "number_of_runners": 6,
                       "total_dst_bt": ["", "1/2", "2.50", "3 nk", "", ""]})
    want = 1.0 - np.tanh(np.array([0.0, 0.5, 2.5, 3.3, np.nan, np.nan]) / 15.0)
    want[-1] = 0.0                                                               # pulled up
    np.testing.assert_allclose(capped_margin(df, 15.0), want, atol=0.02)
    np.testing.assert_allclose(capped_margin(df.assign(LB=[0, 9, 9, 9, 9, np.nan]), 15.0)[1:5], 1.0 - np.tanh(9 / 15.0))
    # a last run without a margin: no reading, where the finisher at the limit reads 0
    base = engine_frames["base"]
    lost = base["LB"].where(base["placing_numerical"] != 2)
    out, _ = blocks.attach(base.assign(LB=lost), ["schedule_strength"])
    prev = out.sort_values("race_date").groupby("horse_name")["placing_numerical"].shift(1)
    assert (prev == 2).sum() > 50 and out.loc[prev == 2, "ss_cap_l1"].isna().all()
    assert out.loc[prev == 3, "ss_cap_l1"].notna().all()


def test_schedule_strength_by_pool_and_by_the_runners_ranked(engine_frames):
    mod = blocks.load("schedule_strength")
    frame, _ = blocks.attach(engine_frames["base"].copy(), ["market_rating"])
    jumps = frame["race_type"].str.contains("Hurdle")
    a = mod.build(frame.copy())
    b = mod.build(frame.assign(mr_field=frame["mr_field"] + 5.0 * jumps))        # the pools' levels mean nothing
    late = a["race_date"] > "2025-01-10"                                         # a pool's first days have no spread
    pd.testing.assert_frame_equal(a.loc[late, mod.FEATURES], b.loc[late, mod.FEATURES], check_exact=False, atol=1e-9)
    assert a.loc[late, "ss_sos_dec"].notna().sum() > 500

    g = a.groupby("raceid" if "raceid" in a else ["race_date", "track"])["ss_sos_dec"]
    n, rows, best = g.transform("count"), g.transform("size"), a["ss_sos_dec"] == g.transform("max")
    some = best & (n < rows)
    assert some.sum() > 10 and a["ss_hp_sos"].isna().equals(a["ss_sos_dec"].isna())
    np.testing.assert_allclose(a.loc[some, "ss_hp_sos"], [np.sum(1.0 / np.arange(1, m + 1)) for m in n[some]] / rows[some])
    total = a["ss_hp_sos"].fillna(1.0 / rows).groupby(g.ngroup()).sum()                 # no record: an average chance
    assert np.isclose(total, 1.0).mean() > 0.95                                         # so a race's sum to 1, bar ties


@pytest.mark.parametrize("name", ["sire_season", "public_r2", "closed_form", "time_projection", "schedule_strength", "class_move"])
def test_two_runs_on_one_day_read_the_same_in_any_order(name, engine_frames):
    twice = engine_frames["base"].copy()
    for _, day in twice.groupby("race_date"):                                    # York's first four run at Kempton too
        york, kempton = (day.index[day["track"] == t][:4] for t in ("York", "Kempton"))
        k = min(len(york), len(kempton))
        twice.loc[kempton[:k], "horse_name"] = twice.loc[york[:k], "horse_name"].to_numpy()
    assert twice.duplicated(["race_date", "horse_name"]).sum() > 100
    a = _block_on(twice, name)
    for order in (twice.iloc[::-1], twice.sample(frac=1.0, random_state=8)):
        pd.testing.assert_frame_equal(a, _block_on(order, name), check_exact=False, rtol=1e-12, atol=1e-12)

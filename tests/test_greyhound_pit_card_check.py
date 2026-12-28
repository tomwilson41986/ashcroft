"""research/greyhound/pit_card_check.py on small hand-made frames (unit checks, not data): the agreement measure, the
difference's reading against the result, the link from a card race to GBGB's, the last file before the off, the as-of
build, the rule, and that nothing is ever written to the store."""

import json
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from greyhound import live, pit
from greyhound.card import _race_id
from research.greyhound import pit_card_check as pc
from sources.common import Store
from tests.test_greyhound_pit import synth


def _toy(days=40, races=20, size=6, seed=0):
    rng = np.random.default_rng(seed)
    n = days * races
    race = np.repeat(np.arange(n), size)
    day = np.repeat(np.repeat([f"d{i:03d}" for i in range(days)], races), size)
    skill = rng.normal(size=n * size)
    u = skill + rng.gumbel(size=n * size)
    won = (u == pd.Series(u).groupby(race).transform("max")).to_numpy(float)
    return race, day, skill, won, rng


# --------------------------------------------------------------------------------------------------------------------
# One column
# --------------------------------------------------------------------------------------------------------------------

def test_a_column_that_agrees_passes_and_the_share_is_of_runners_with_a_value():
    race, day, x, won, _ = _toy()
    x = x.copy()
    x[: len(x) // 2] = np.nan                                   # empty on both sides: not evidence of agreement
    z = x.copy()
    i = np.flatnonzero(np.isfinite(x))
    z[i[:20]] += 1.0
    r = pc.compare_column(x, z, race, day, {"won": won})
    assert r["runners"] == len(i) and r["agree"] == pytest.approx(1 - 20 / len(i), abs=1e-5) and r["verdict"] == "pass"
    z[i[: len(i) // 50]] = np.nan                                # a value on one side only is a disagreement
    r = pc.compare_column(x, z, race, day, {"won": won})
    assert r["verdict"] == "fail" and r["only_first"] == len(i) // 50


def test_the_tolerance_is_relative_above_one_and_small_columns_need_their_ranks():
    race, day, x, won, rng = _toy()
    big = 1000.0 + 100 * x
    assert pc.compare_column(big, big * 1.0005, race, day, {"won": won})["verdict"] == "pass"
    assert pc.compare_column(big, big * 1.01, race, day, {"won": won})["verdict"] == "fail"
    small = 1e-4 * x                                             # every gap is under 1e-3: the ranks say it changed
    r = pc.compare_column(small, 1e-4 * rng.normal(size=len(x)), race, day, {"won": won})
    assert r["agree"] == 1.0 and r["verdict"] == "fail"
    assert pc.compare_column(small, small * (1 + 1e-9), race, day, {"won": won})["verdict"] == "pass"


def test_float_noise_on_the_ties_of_a_small_column_is_not_a_change_of_rank():
    race, day, x, won, rng = _toy()
    a = np.where(rng.random(len(x)) < 0.9, 0.0, 1e-3 * x)                # mostly exact zeros
    r = pc.compare_column(a, a + rng.normal(0, 1e-17, len(x)), race, day, {"won": won})
    assert r["sd"] < pc.SMALL_SD and r["rank_corr"] == 1.0 and r["verdict"] == "pass"


def test_too_few_runners_or_no_value_is_not_read():
    race, day, x, won, _ = _toy(days=3)
    assert pc.compare_column(x, x, race, day, {"won": won})["verdict"] == "not read"          # 3 days
    nan = np.full(len(x), np.nan)
    assert pc.compare_column(nan, nan, race, day, {"won": won})["verdict"] == "not read"


def test_a_leak_predicts_the_result_and_a_rescaling_does_not():
    race, day, x, won, rng = _toy()
    cols = {}
    for name, z in (("leak", x + 0.3 * won), ("rescaled", 1.05 * x), ("noise", x + rng.normal(0, 0.1, len(x)))):
        cols[name] = pc.compare_column(x, z, race, day, {"won": won})
    pc.class_failures(cols)
    assert all(v["verdict"] == "fail" for v in cols.values())
    assert cols["leak"]["class"] == "predicts the result"
    # the rescaling's raw difference is the value itself, which predicts winning: the saved value is taken out first
    assert cols["rescaled"]["raw_corr_won"] > 0.1 and cols["rescaled"]["class"] == "no sign of the result"
    assert cols["noise"]["class"] == "no sign of the result"


def test_presence_that_follows_the_result_is_found():
    race, day, x, won, _ = _toy()
    a = x.copy()
    a[(np.arange(len(x)) % 5) == 0] = np.nan
    b = np.where(np.isnan(a) & (won > 0), 1.0, a)               # filled in after the race for the winners
    cols = {"c": pc.compare_column(a, b, race, day, {"won": won})}
    pc.class_failures(cols)
    assert cols["c"]["class"] == "predicts the result" and "presence:won" in cols["c"]["tests"]


def test_a_race_constant_difference_says_nothing_about_the_winner():
    race, day, x, won, _ = _toy()
    r = pc.predicts(np.asarray(race % 7, float), won, race, day)
    assert r["corr"] is None


def test_holm():
    got = pc.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert got == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}


# --------------------------------------------------------------------------------------------------------------------
# The saved file and the link
# --------------------------------------------------------------------------------------------------------------------

def _utc(h, m=0):
    return pd.Timestamp(datetime(2026, 12, 1, h, m, tzinfo=timezone.utc))


def test_the_last_file_before_each_races_own_off():
    files = pd.DataFrame({"path": ["a", "b", "c"], "built": [_utc(8), _utc(12), _utc(15)]})
    races = {"a": [1, 2], "b": [1, 2], "c": [2]}
    assert pc.latest_before_off(files, races, {1: _utc(11), 2: _utc(16)}) == {1: "a", 2: "c"}
    assert pc.latest_before_off(files, races, {1: _utc(8), 2: _utc(12)}) == {2: "a"}       # at the off is not before it


def _market(mid, hour, dogs, track="Romford", name="A5 480m"):
    return [{"market_id": mid, "market_type": "WIN", "country": "GB", "market_start_utc": f"2026-12-01T{hour:02d}:04:00Z",
             "venue": track, "market_name": name, "selection_id": sel, "runner_name": f"{t}. {n}"}
            for t, (sel, n) in enumerate(dogs, 1)]


def _result(rid, hour, dogs, track="Romford"):
    return [{"race_id": rid, "dog_id": d, "dog_name": n, "trap": t, "track": track, "race_class": "A5",
             "distance_m": 480.0, "t": pd.Timestamp(f"2026-12-01 {hour:02d}:02")} for t, (d, n) in enumerate(dogs, 1)]


def test_the_card_race_finds_gbgbs_race_and_a_changed_field_is_named():
    names = lambda k: [(100 * k + i, f"Dog {k}{i}") for i in range(1, 5)]  # noqa: E731
    mk = _market("1.1", 18, names(1)) + _market("1.2", 19, names(2)) + _market("1.3", 20, names(3)) + \
        _market("1.4", 21, names(4)) + _market("1.5", 22, names(5))
    card = pc.card_runners(pd.DataFrame(mk))
    saved = pd.DataFrame([{"race_id": _race_id(f"1.{k}"), "dog_id": (-(100 * k + i) if (k, i) == (3, 4) else 10 * k + i)}
                          for k in (1, 2, 3, 4, 5, 6) for i in range(1, 5)])
    ids = lambda k, keep=(1, 2, 3, 4): [(10 * k + i, f"Dog {k}{i}") for i in keep]  # noqa: E731
    runs = pd.DataFrame(_result(901, 18, ids(1)) + _result(902, 19, ids(2, (1, 2, 3)))         # 2: one withdrawn
                        + _result(903, 20, ids(3)) + _result(904, 21, ids(4), track="Hove"))     # 3: a debutant; 4: elsewhere
    got = pc.link_races(saved, card, runs)
    st = got.groupby("race_id").status.first()
    assert [st[_race_id(f"1.{k}")] for k in range(1, 6)] == ["whole", "runners changed", "id differs", "no result held",
                                                             "no result held"]
    assert st[_race_id("1.6")] == "no catalogue row"
    one = got[got.race_id == _race_id("1.1")]
    assert (one.g_race == 901).all() and list(one.g_dog) == [11, 12, 13, 14] and one.card_same.all()
    debut = got[(got.race_id == _race_id("1.3")) & (got.dog_id == -304)]
    assert debut.g_dog.iloc[0] == 34                                          # by name, and not in the reading


def test_a_whole_race_moved_to_another_trap_is_noted():
    dogs = [(101, "Ann"), (102, "Bob"), (103, "Cat")]
    card = pc.card_runners(pd.DataFrame(_market("1.1", 18, dogs)))
    saved = pd.DataFrame({"race_id": _race_id("1.1"), "dog_id": [1, 2, 3]})
    runs = pd.DataFrame(_result(9, 18, [(2, "Bob"), (1, "Ann"), (3, "Cat")]))
    got = pc.link_races(saved, card, runs)
    assert (got.status == "whole").all() and not got.card_same.any()


# --------------------------------------------------------------------------------------------------------------------
# Arm card, end to end on a local store
# --------------------------------------------------------------------------------------------------------------------

def _raw_runs(days=12):
    r = synth(days=days, seed=3)
    keep = ["race_date", "race_time", "meeting_id", "track", "race_id", "race_class", "distance_m", "trap", "dog_id",
            "dog_name", "sire", "dam", "born", "sex", "season", "trainer", "sp_decimal", "market_pos", "position",
            "beaten_lengths", "sectional", "run_time", "adjusted_time", "weight_kg", "comment"]
    return r, r[keep]


class _Code:
    def __init__(self, h):
        self.h = h

    def at(self, built):
        return self.h


@pytest.fixture
def card_store(tmp_path):
    runs, raw = _raw_runs()
    store = Store(root=tmp_path)
    store.put_parquet("gbgb/runs_2025.parquet", raw)
    pre = pit.module("life").PREFIX
    val = lambda d: d.dog_id * 0.37 + d.race_id * 0.01  # noqa: E731
    night = runs[pc.KEY].assign(**{f"{pre}same": val(runs), f"{pre}leak": val(runs) + 0.5 * (runs.position == 1)})
    store.put_parquet(f"{pit.STORE_PREFIX}/life.parquet", night)
    store.put(f"{pit.STORE_PREFIX}/life.meta.json", json.dumps({"hash": "h1", "engine": "e1"}).encode())
    cats = {}
    races = runs[~runs.is_trial]
    for day, d in races.groupby("race_date"):
        mk = []
        for rid, g in d.groupby("race_id"):
            off = pd.Timestamp(f"{day} {g.race_time.iloc[0]}")                  # January: UK time is UTC
            mk += [{"market_id": f"1.{rid}", "market_type": "WIN", "country": "GB",
                    "market_start_utc": f"{off:%Y-%m-%dT%H:%M:%SZ}", "venue": x.track,
                    "market_name": f"{x.race_class} 480m", "selection_id": 5000 + x.dog_id,
                    "runner_name": f"{x.trap}. {x.dog_name}"} for x in g.itertuples()]
        cats[day] = pd.DataFrame(mk)
        s = pd.DataFrame({"race_id": [_race_id(f"1.{r}") for r in d.race_id], "dog_id": d.dog_id.to_numpy(),
                          f"{pre}same": val(d).to_numpy(), f"{pre}leak": val(d).to_numpy(), "_card_row": "x"})
        for key, at, bad in (("aa", "09:00", 9.0), ("bb", "12:00", 0.0), ("cc", "23:30", 7.0)):   # only 'bb' is right
            k = f"{live.CARD_TABLES_PREFIX}/{day}/b0/{key}.parquet"
            store.put_parquet(k, s.assign(**{f"{pre}same": s[f"{pre}same"] + bad}))
            ts = datetime.fromisoformat(f"{day}T{at}:00+00:00").timestamp()
            os.utime(tmp_path / k, (ts, ts))
    return store, cats, pre


def test_the_card_arm_reads_the_last_file_before_the_off_and_finds_the_leak(card_store, tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "MIN_RACES", 50)
    store, cats, pre = card_store
    ro = pc.ReadOnlyStore(root=store.root)
    before = {k: (tmp_path / k).stat().st_mtime for k in store.listing("")}
    arm = pc.card_arm(ro, lambda d: cats.get(str(d)), _Code({"life": "h1", "engine": "e1"}), tables=("life",), prices=False)
    assert {k: (tmp_path / k).stat().st_mtime for k in store.listing("")} == before            # nothing written
    assert arm["read"] and len(arm["days"]) == 12 and all(d["files"] == 3 for d in arm["days"])
    assert arm["columns"][f"{pre}same"]["verdict"] == "pass" and arm["columns"][f"{pre}same"]["agree"] == 1.0
    leak = arm["columns"][f"{pre}leak"]
    assert leak["verdict"] == "fail" and leak["class"] == "predicts the result"
    d = arm["data"]
    assert d["rows_out"] + sum(d["dropped"].values()) == d["rows_in"] and d["duplicates"] == 0
    v = pc.verdict(arm, None)
    assert v["outcome"] == "failed" and v["leave_later_arms"] == [f"{pre}leak"]
    json.dumps(arm, default=str)
    res = pc.write_report(arm, None, tmp_path / "out")
    assert "Failed" in (tmp_path / "out" / "report.md").read_text() and res["verdict"]["card_arm_read"]


def test_rows_saved_by_other_code_are_left_out(card_store):
    store, cats, pre = card_store
    arm = pc.card_arm(pc.ReadOnlyStore(root=store.root), lambda d: cats.get(str(d)),
                      _Code({"life": "older", "engine": "e1"}), tables=("life",), prices=False)
    assert arm["codes"]["life"]["files"]["differs"] == 12 and arm["columns"][f"{pre}same"]["verdict"] == "not read"
    assert pc.verdict(arm, None)["outcome"] == "no reading"


def test_no_saved_file_is_said_so(tmp_path):
    arm = pc.card_arm(pc.ReadOnlyStore(root=tmp_path), lambda d: None, tables=("life",))
    assert "no data found" in arm["note"] and pc.verdict(arm, None)["outcome"] == "no reading"
    pc.write_report(arm, None, tmp_path / "o")


def test_the_store_refuses_every_write(tmp_path):
    with pytest.raises(PermissionError):
        pc.ReadOnlyStore(root=tmp_path).put_parquet("greyhound/pit2/life.parquet", pd.DataFrame({"a": [1]}))
    assert not list(tmp_path.iterdir())


# --------------------------------------------------------------------------------------------------------------------
# The code, the as-of arm, the rule
# --------------------------------------------------------------------------------------------------------------------

def test_the_hash_of_another_checkout_is_the_packages_own():
    root = pit.Path(pit.__file__).resolve().parents[2]
    for t in ("ability", "ability2", "draw2", "seq"):
        assert pc.table_hash(root, t) == pit.code_hash(t)


def test_code_that_moved_while_a_job_could_have_been_running_is_not_the_nightlys(monkeypatch):
    h = pc.CodeHistory(("life",))
    now = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(h, "commit", lambda w: "new" if w == now else "old")
    monkeypatch.setattr(h, "hashes", lambda c: {"life": c, "engine": "e"})
    got = h.at(now)
    assert got == {"life": "changed", "engine": "e"}
    assert pc.code_state(got, "life", {"hash": "new", "engine": "e"}) == "differs"
    monkeypatch.setattr(h, "commit", lambda w: None)
    assert pc.code_state(h.at(now), "life", {"hash": "new", "engine": "e"}) == "unknown"
    assert pc.code_state({"life": "new", "engine": "e"}, "life", {"hash": "new", "engine": "e"}) == "same"


def _asof_store(tmp_path, days=20):
    runs, raw = _raw_runs(days)
    store = Store(root=tmp_path)
    store.put_parquet("gbgb/runs_2025.parquet", raw)
    names = ["life", "breeding", "line"]     # no constants fitted on an early slice (a toy store starts after 2018)
    pit.build_tables(names, pc.read_runs(store, 2025, "2025-12-31"), store, {"fetch_lag": pd.Series(dtype=float)})
    return store, names


def test_the_asof_build_agrees_where_a_table_reads_only_the_past(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "MIN_RUNNERS", 100)
    store, names = _asof_store(tmp_path)
    cut = "2025-01-12"
    seen = {}

    def build(n, runs, st, ctx, **kw):
        seen.update(last=runs.race_date.max(), store=st)
        return pit.build_tables(n, runs, st, ctx, **kw)
    arm = pc.asof_arm(pc.ReadOnlyStore(root=tmp_path), cut, names, first_year=2025, build=build)
    assert seen == {"last": cut, "store": None}
    ok = [v for v in arm["columns"].values() if v["verdict"] != "not read"]
    assert len(ok) > 5 and all(v["agree_1e-6"] == 1.0 for v in ok)
    assert all(c["only_asof"] == c["only_nightly"] == 0 for c in arm["codes"].values())
    # a stored column that knows the dog's whole career, later days included
    tab = store.get_parquet(f"{pit.STORE_PREFIX}/life.parquet")
    col = next(c for c in tab.columns if c.startswith("lf_") and arm["columns"].get(c, {}).get("verdict") == "pass")
    tab[col] = tab.groupby("dog_id").race_id.transform("size").astype(float) + 100
    store.put_parquet(f"{pit.STORE_PREFIX}/life.parquet", tab)
    arm = pc.asof_arm(pc.ReadOnlyStore(root=tmp_path), cut, names, first_year=2025)
    assert arm["columns"][col]["verdict"] == "fail"


def test_the_asof_inputs_stop_at_the_cut(tmp_path):
    store = Store(root=tmp_path)
    for reg in ("IE", "GB"):
        store.put_parquet(f"greyhoundapi/runs_{reg}_2025.parquet", pd.DataFrame(
            {"race_id": [1, 2], "dog_id": [1, 2], "start_local": ["2024-12-31T19:00", "2025-01-01T19:00"]}))
    store.put_parquet("greyhound_prices/prices_2024.parquet", pd.DataFrame(
        {"market": "win", "country": "GB", "race_date": ["2024-12-30", "2024-12-31"], "bsp": [2.0, 3.0]}))
    ctx = pc.asof_context(pc.ReadOnlyStore(root=tmp_path), ["irish", "market"], "2024-12-30", 2014, None)
    assert len(ctx["prices"]) == 1 and len(ctx["api_ie"]) == 0
    ctx = pc.asof_context(pc.ReadOnlyStore(root=tmp_path), ["irish", "market"], "2024-12-31", 2014, None)
    assert len(ctx["prices"]) == 2 and len(ctx["api_ie"]) == len(ctx["api_gb"]) == 1


def _arm(tables, verdicts=None, **kw):
    cols = {f"{pit.module(t).PREFIX}x": {"table": t, "card_safe": True, "verdict": "pass", "agree": 1.0, "runners": 9,
                                         "tests": {}, **(verdicts or {}).get(t, {})} for t in tables}
    return {"tables": list(tables), "columns": cols, "codes": {}, "cut": "2024-12-31", "from": "2024-01-01", "runs_read": 9, **kw}


def test_the_rule():
    from greyhound.stack_model import PIT_TABLES as SERVED
    card, asof = _arm(SERVED, read=True), _arm(pc.ASOF_TABLES)
    assert pc.verdict(card, asof)["outcome"] == "passed"
    assert pc.verdict(card, None)["outcome"] == "no reading" and pc.verdict(None, asof)["outcome"] == "no reading"
    assert pc.verdict({**card, "read": False}, asof)["outcome"] == "no reading"
    assert pc.verdict(_arm(SERVED[1:], read=True), asof)["served_tables_not_read"] == [SERVED[0]]
    bad = _arm(pc.ASOF_TABLES, {"dyad": {"verdict": "fail", "class": "no sign of the result"}})
    v = pc.verdict(card, bad)
    assert v["outcome"] == "failed" and v["leave_later_arms"] == ["dy_x"] and v["look_ahead_signs"] == []


def test_the_asof_jobs_are_read_as_one_arm(tmp_path):
    a, b = _arm(["ability"], arm="asof"), _arm(["life"], arm="asof")
    m = pc.merge_asof([a, b])
    assert m["tables"] == ["ability", "life"] and len(m["columns"]) == 2
    with pytest.raises(SystemExit):
        pc.merge_asof([a, a])
    with pytest.raises(SystemExit):
        pc.merge_asof([a, {**b, "cut": "2023-12-31"}])
    with pytest.raises(SystemExit):
        pc.read(tmp_path, tmp_path / "o")


def test_the_plan_covers_every_table_once_with_what_it_reads(tmp_path, capsys):
    assert pc.main(["--plan", "4", "--root", str(tmp_path)]) == 0
    groups = [g.split(",") for g in json.loads(capsys.readouterr().out.strip().splitlines()[-1])]
    assert len(groups) <= 4 and sorted(t for g in groups for t in g) == sorted(pc.ASOF_TABLES)
    assert all(set(pit.DEPENDS.get(t, ())) <= set(g) for g in groups for t in g)

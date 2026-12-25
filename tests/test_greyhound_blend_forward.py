"""research/greyhound/blend_forward.py: the overnight blend on paper. The numbers here are made up to test the code."""

import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from research.greyhound import blend_forward as bf
from research.greyhound import residual_lab as lab
from research.greyhound import sp_offset_challenger as ch
from sources.common import Store

NAMES = ["a", "b", "tq_x", "tq_y"]
DAY = date(2027, 1, 5)
TABLE_HASH = None
NOW = datetime(2027, 1, 5, 9, 0, tzinfo=timezone.utc)


def _snapshot(days=60, races=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2026-01-01", periods=days):
        for r in range(races):
            x = rng.normal(size=(6, 4)).astype(np.float32)
            q = rng.dirichlet(np.ones(6) * 5)
            p = q * np.exp(0.6 * x[:, 0] - 0.5 * x[:, 2])
            order = np.argsort(-(np.log(p) + rng.gumbel(size=6)))
            pos = np.empty(6, int)
            pos[order] = np.arange(1, 7)
            for t in range(6):
                rows.append([f"{d:%Y-%m-%d}", int(f"{d:%m%d}{r:02d}"), 10 * r + t, t + 1, pos[t], int(pos[t] == 1), q[t], *x[t]])
    m = pd.DataFrame(rows, columns=["day", "race_id", "dog_id", "trap", "position", "won", "bsp_p_norm", *NAMES])
    return m[NAMES].to_numpy(np.float32), list(NAMES), m, {"hash": "h", "table_columns": ["tq_x", "tq_y"]}


def _frozen(store, monkeypatch=None, slopes=(0.5, 0.5)):
    """A stand-in frozen blend: one split a tree, a straight line and a network of nothing."""
    import lightgbm as lgb
    A, names, m, _ = _snapshot(6, 6)
    b = lgb.train({"objective": "regression", "num_leaves": 3, "verbose": -1}, lgb.Dataset(A, A[:, 0]), 2).model_to_string()
    for p in bf.PARTS[:3]:
        store.put(f"{bf.PREFIX}/parts/{p}.models.json", json.dumps([b, b]).encode())
    zero = {"lin.weight": np.zeros((1, 4), np.float32), "body.1.weight": np.zeros((3, 4), np.float32),
            "body.1.bias": np.zeros(3, np.float32), "body.4.weight": np.zeros((1, 3), np.float32)}
    store.put(f"{bf.PREFIX}/parts/linear.npz", bf._npz(beta=np.array([0, 0, 1.0, 0]), sd=np.ones(4, np.float32), **{
        f"net{i}:{k}": v for i in range(6) for k, v in zero.items()}))
    store.put(f"{bf.PREFIX}/meta.json", json.dumps({
        "features": names, "table_columns": ["tq_x", "tq_y"], "filled": names, "slopes": list(slopes),
        "cuts": {bf.RULE: -0.2}, "engine": "h", "fit_to": "2026-12-23", "snapshot": "1"}).encode())
    from greyhound import pit
    store.put("greyhound/research/pit_confirm/1/meta.json", json.dumps({
        "pit_columns": {"trials2": ["tq_x", "tq_y"], "unread": ["z"]},
        "pit_tables": {"trials2": {"hash": TABLE_HASH or pit.code_hash("trials2")}, "unread": {"hash": "x"}}}).encode())


def _card(races=3, dogs=5, off="13:00:00"):
    rng = np.random.default_rng(3)
    r = [dict(race_id=100 + i, dog_id=1000 + 10 * i + t, trap=t + 1, dog_name=f"D{i}{t}", track="T", field=dogs,
              race_date="2027-01-05", race_time=off, market_id=f"1.{i}", selection_id=t + 1, a=rng.normal(), b=rng.normal())
         for i in range(races) for t in range(dogs)]
    return pd.DataFrame(r)


def _tables(card, value=None):
    rng = np.random.default_rng(4)
    return card[["race_id", "dog_id"]].assign(tq_x=rng.normal(size=len(card)) if value is None else value,
                                              tq_y=rng.normal(size=len(card)), _card_row="s")


def test_it_writes_under_its_own_prefix_only(tmp_path):
    st = bf.own(Store(root=tmp_path))
    st.put(f"{bf.PREFIX}/x", b"1")
    for k in ("greyhound/sp_offset/meta.json", f"{ch.CPREFIX}/served/2027-01-05.csv", "greyhound/blend_forward2/x"):
        with pytest.raises(PermissionError):
            st.put(k, b"1")


def test_no_input_reads_the_starting_price():
    """The blend is the lab's without the sequence network: that one reads the race's own BSP."""
    import inspect
    src = inspect.getsource(bf.fit_part)
    assert 'parse_arm("pit+full")' in src and "rn" not in bf.PARTS
    assert not {"bsp", "bsp_p_norm"} & set(NAMES)


def test_a_race_takes_its_tables_from_the_newest_file_with_exactly_its_runners():
    c = _card()
    new = _tables(c, 1.0)
    new = new[~((new.race_id == 101) & (new.dog_id == 1010))]        # a runner of race 101 is not in it
    old = _tables(c, 2.0)
    old = old[old.race_id != 102]
    new = new[new.race_id != 102]                                    # race 102 in neither
    got, how = bf.with_tables(c, [("new", new), ("old", old)], ["tq_x", "tq_y"])
    assert got.groupby("race_id").tq_x.first().to_dict() == {100: 1.0, 101: 2.0}
    assert how == {"files": {"new": 1, "old": 1}, "races_waiting_for_tables": 1}
    got, how = bf.with_tables(c, [], ["tq_x", "tq_y"])
    assert not len(got) and how["races_waiting_for_tables"] == 3
    with pytest.raises(SystemExit, match="no longer hold"):          # never a wait without end
        bf.with_tables(c, [("short", old.drop(columns="tq_y"))], ["tq_x", "tq_y"])


def test_a_file_with_more_runners_than_the_race_is_not_its_race():
    c = _card()
    left = c[c.dog_id != 1000]                                       # withdrawn since the file was saved
    got, how = bf.with_tables(left, [("f", _tables(c))], ["tq_x", "tq_y"])
    assert set(got.race_id) == {101, 102} and how["races_waiting_for_tables"] == 1


def test_serve_writes_a_race_once_and_never_near_its_off(tmp_path):
    st = Store(root=tmp_path)
    _frozen(st)
    c = _card()
    c.loc[c.race_id == 102, "race_time"] = "09:05:00"                # five minutes away
    r = bf.serve(st, DAY, now=NOW, card=c, files=[("f", _tables(c))])
    assert r["races_served"] == 2 and r["races_waiting_for_tables"] == 0
    first = st.get(f"{bf.PREFIX}/served/2027-01-05.csv")
    r = bf.serve(st, DAY, now=NOW, card=c, files=[("f", _tables(c, 9.0))])
    assert r["races_served_before"] == 2 and st.get(f"{bf.PREFIX}/served/2027-01-05.csv") == first
    d = bf._csv(first)
    assert np.allclose(d.groupby("race_id").s.sum(), 0, atol=1e-5) and np.allclose(d.s, 0.5 * d.trees + 0.5 * d.linear)


def test_serve_refuses_a_card_with_an_empty_column_a_lost_feature_or_an_early_day(tmp_path):
    st = Store(root=tmp_path)
    c = _card(12)
    assert "no frozen blend" in bf.serve(st, DAY, now=NOW, card=c, files=[])["note"]
    _frozen(st)
    with pytest.raises(SystemExit, match="empty on the whole card"):
        bf.serve(st, DAY, now=NOW, card=c, files=[("f", _tables(c).assign(tq_x=np.nan))])
    with pytest.raises(SystemExit, match="no longer makes"):
        bf.serve(st, DAY, now=NOW, card=c.drop(columns="a"), files=[("f", _tables(c))])
    assert "before the first" in bf.serve(st, date(2026, 12, 20), now=NOW, card=c, files=[])["note"]
    assert not st.listing(f"{bf.PREFIX}/served/")
    r = bf.serve(st, date(2026, 12, 20), now=NOW, dry=True, card=c, files=[("f", _tables(c))])
    assert r["runners_served"] == 60 and st.listing(f"{bf.PREFIX}/served_dry/") and not st.listing(f"{bf.PREFIX}/served/")


def _served(races=2, dogs=4, s=None):
    c = _card(races, dogs)
    return c.assign(day="2027-01-05", s=np.tile([-0.3, 0.1, 0.1, 0.1], races) if s is None else s)


def _close(served, winner=2, bsp=4.0):
    return served[["market_id", "selection_id"]].assign(bsp=bsp, won=(served.selection_id == winner).astype(int))


def test_settlement_by_hand():
    b, v = _served(), _served(s=np.zeros(8))
    r, n = bf.settle_races(b, v, _close(b), -0.2, -0.2, 0.02)
    assert n["races_paired"] == 2
    z = np.array([-0.3, 0.1, 0.1, 0.1])
    assert np.allclose(r.nll_bsp, np.log(4)) and np.allclose(r.nll_live, np.log(4))
    assert np.allclose(r.nll_blend, -np.log(np.exp(z) / np.exp(z).sum())[1])
    assert (r.live_risk == 0).all() and np.allclose(r.blend_net, 0.98 / 3) and (r.blend_risk == 1).all()   # a lay that won
    r, _ = bf.settle_races(b, v, _close(b, winner=1), -0.2, -0.2, 0.02)
    assert np.allclose(r.blend_net, -1)


def test_only_races_with_the_same_runners_priced_and_won_are_paired():
    b, v = _served(4), _served(4, s=np.zeros(16))
    v = v[~((v.market_id == "1.0") & (v.selection_id == 4))]         # the live recipe served one fewer
    b = b[~((b.market_id == "1.1") & (b.selection_id == 4))]         # the blend served one fewer
    c = _close(_served(4))
    c.loc[(c.market_id == "1.2") & (c.selection_id == 3), "bsp"] = np.nan
    r, n = bf.settle_races(b, v, c, -0.2, -0.2, 0.02)
    assert set(r.race_id) == {103} and n["races_both_same_runners"] == 2
    r, _ = bf.settle_races(b, v, c.assign(won=0), -0.2, -0.2, 0.02)
    assert not len(r)


@pytest.mark.parametrize("reserve_won", [0, 1])
def test_a_reserve_that_ran_takes_the_race_out_whoever_won(reserve_won):
    b, v = _served(), _served(s=np.zeros(8))
    c = _close(b, winner=9 if reserve_won else 2)
    c.loc[c.market_id == "1.1", "won"] = (c.selection_id == 2).astype(int)
    c = pd.concat([c, pd.DataFrame([{"market_id": "1.0", "selection_id": 9, "bsp": 6.0, "won": reserve_won}])])
    r, n = bf.settle_races(b, v, c, -0.2, -0.2, 0.02)
    assert set(r.race_id) == {101} and n["races_with_an_unserved_runner"] == 1


def test_settle_waits_for_the_day_and_marks_an_incomplete_one(tmp_path):
    st, ds = Store(root=tmp_path), "2027-01-05"
    _frozen(st)
    b = _served()
    st.put(f"{bf.PREFIX}/served/{ds}.csv", b.to_csv(index=False).encode())
    st.put(ch.served_key(ds), b.assign(s=0.0).to_csv(index=False).encode())
    st.put(ch.pin_key(ds), json.dumps({"cuts": {bf.RULE: -0.2}}).encode())
    assert "not over" in bf.settle(st, DAY, today=DAY, close=_close(b))["note"]
    assert bf.settle(st, DAY, today=date(2027, 1, 6), close=_close(b))["complete"] is True
    assert len(bf.load_settled(st, "2027-01-06")) == 2 and not len(bf.load_settled(st, "2027-01-04"))
    st.put(ch.health_key(ds), json.dumps({"complete": False, "why": ["GBGB 2027-01-04: runs left out"]}).encode())
    r = bf.settle(st, DAY, today=date(2027, 1, 6), close=_close(b))
    assert r["complete"] is False and r["left_out_of_the_reading"]
    out = bf.read(bf.load_settled(st, "2027-01-06"), pd.DataFrame(columns=["day", "risk", "net"]), 100, 50)
    assert out["days"] == 0 and out["days_left_out"] == [ds]
    assert "No data found" in bf.markdown(out)


def _settled(days, gain=0.05, net=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d = np.repeat([f"{x:%Y-%m-%d}" for x in pd.date_range("2026-12-26", periods=days)], 40)
    n = len(d)
    e = rng.normal(0, 0.01, (2, n))
    return pd.DataFrame({"day": d, "race_id": [str(i) for i in range(n)], "nll_bsp": 1.5, "nll_live": 1.5 - e[0],
                         "nll_blend": 1.5 - gain - e[1], "live_risk": 1.0, "live_net": 0.0, "blend_risk": 1.0,
                         "blend_net": net + rng.normal(0, 0.1, n), "complete": True, "races_live": 41,
                         "changed_code": False})


def test_the_gate_is_read_once_on_the_first_120_days():
    hold = pd.read_csv(bf.HOLDOUT_DAILY, dtype={"day": str})
    r = _settled(130)
    early = bf.read(r[r.day < "2027-02-01"], hold, 100, 200)
    assert early["gate"]["state"].startswith("running") and early["gate"]["checks"] == "read once, at the end"
    done = bf.read(r, hold, 100, 200)
    assert done["gate"]["state"] == "PASS" and done["days"] == 120
    later = r.assign(nll_blend=np.where(r.day > done["to"], 9.0, r.nll_blend))        # days after the reading
    assert bf.read(later, hold, 100, 200) == done
    assert bf.read(_settled(130, gain=-0.01), hold, 100, 200)["gate"]["state"] == "FAIL"
    late = _settled(80)                                              # it led at 45 days: no later dip reopens the look
    late.loc[late.day > "2027-02-15", "nll_blend"] = 9.0
    assert "futility" not in bf.read(late, hold, 100, 200)["gate"]["state"]
    assert "futility" in bf.read(_settled(50, gain=-0.01), hold, 100, 200)["gate"]["state"]
    assert "PASS" in bf.markdown(done)


def test_the_holdouts_days_are_the_nights_reading():
    """run 51720573645 and 51726861669: 13,087 lays of the blend without the network, +1.858%."""
    h = pd.read_csv(bf.HOLDOUT_DAILY)
    assert len(h) == 188 and h.day.is_unique and h.day.min() == "2026-06-01" and h.day.max() == "2026-12-05"
    assert h.risk.sum() == 13087 and round(100 * h.net.sum() / h.risk.sum(), 3) == 1.858


def test_fit_freeze_and_serve_from_a_small_snapshot(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    st = Store(root=tmp_path)
    snap = _snapshot()
    monkeypatch.setattr(bf, "snapshot", lambda store, run: snap)
    fit = lab.fit_trees                                              # the same fits, on trees a small sample can grow
    monkeypatch.setattr(lab, "fit_trees", lambda *a: fit(*a[:11], {**a[11], "params": {
        **a[11]["params"], "min_data_in_leaf": 20, "learning_rate": 0.1, "num_leaves": 4, "num_threads": 2}}, *a[12:]))
    with pytest.raises(SystemExit, match="not fitted"):
        bf.freeze(st, "1")
    for p in bf.PARTS:
        bf.fit_part(st, p, "1")
    assert "not fitted again" in bf.fit_part(st, "linear", "1")["note"]
    m = bf.freeze(st, "1")
    assert min(m["slopes"]) > 0 and m["early_stop_gain_over_bsp_in_sample"] > 0
    assert bf.freeze(st, "1")["note"].startswith("already frozen")
    with pytest.raises(SystemExit, match="frozen"):
        st2 = Store(root=tmp_path)
        (tmp_path / f"{bf.PREFIX}/parts/linear.json").unlink()
        bf.fit_part(st2, "linear", "1")
    model = bf.load(st)
    A, _, rows, _ = snap
    s = bf.score(model, A[:60], pd.factorize(rows.race_id[:60])[0])
    assert np.corrcoef(s.s, A[:60, 0] - A[:60, 2])[0, 1] > 0.7       # it learnt what was put there
    c = _card()
    assert bf.serve(st, DAY, now=NOW, card=c, files=[("f", _tables(c))])["races_served"] == 3


def test_the_workflow_holds_no_betfair_key_and_only_the_sp_lay_reads_the_blend():
    from pathlib import Path

    import yaml
    root = Path(__file__).resolve().parents[1]
    w = yaml.safe_load((root / ".github/workflows/greyhound-blend-forward.yml").read_text())
    names = {k for j in w["jobs"].values() for x in j["steps"] for k in x.get("env") or {}}
    assert names <= {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "CAPTURE_BUCKET", "CAPTURE_REGION", "PART", "SNAPSHOT",
                     "TASK", "SCHEDULE", "EVENT", "DAY", "AT"}
    for d in ("greyhound", "trading"):
        for f in (root / d).rglob("*.py"):
            if f != root / "greyhound/sp_lay.py":                    # its picks (the owner, 25 Dec 2026)
                assert "blend_forward" not in f.read_text(), f
    lay = (root / "greyhound/sp_lay.py").read_text()                # which writes nothing of the blend's
    assert "store.put(f\"{bf." not in lay and "served_dry" not in lay and "bf.serve" not in lay


def test_the_reading_is_stored_once_and_never_made_again(tmp_path):
    st, hold = Store(root=tmp_path), pd.read_csv(bf.HOLDOUT_DAILY, dtype={"day": str})
    r = _settled(120)
    r.loc[r.day == "2027-01-01", "changed_code"] = True
    for d, x in r.groupby("day"):
        st.put(f"{bf.PREFIX}/settled/{d}.csv", x.to_csv(index=False).encode())
    import unittest.mock as mock
    last = date.fromisoformat(r.day.max())
    with mock.patch.object(bf.fw, "uk_today", lambda: last + bf.timedelta(days=3)):
        a = bf.read_once(st, hold, 100, n_boot=50)
        assert a["gate"]["state"].startswith("all 120 days are in") and not st.get(f"{bf.PREFIX}/reading.json")
    with mock.patch.object(bf.fw, "uk_today", lambda: last + bf.timedelta(days=5)):
        a = bf.read_once(st, hold, 100, n_boot=50)
        assert a["gate"]["state"] == "PASS" and a["days_on_changed_code"] == ["2027-01-01"]
        assert a["without_the_days_on_changed_code"]["days"] == 119
        st.put(f"{bf.PREFIX}/settled/{r.day.min()}.csv", r[r.day == r.day.min()].assign(blend_net=-1.0).to_csv(index=False).encode())
        assert bf.read_once(st, hold, 10**9, n_boot=50) == a
    assert "119" not in bf.markdown(a) and "PASS" in bf.markdown(a)


def test_a_day_the_blend_barely_covers_is_not_a_whole_day(tmp_path):
    st, ds = Store(root=tmp_path), "2027-01-05"
    _frozen(st)
    v = _served(5, s=np.zeros(20))
    st.put(f"{bf.PREFIX}/served/{ds}.csv", _served(2).to_csv(index=False).encode())
    st.put(ch.served_key(ds), v.to_csv(index=False).encode())
    st.put(ch.pin_key(ds), json.dumps({"cuts": {bf.RULE: -0.2}}).encode())
    assert date(2027, 1, 5) in bf.due(st, date(2027, 2, 1), 4)
    r = bf.settle(st, DAY, today=date(2027, 1, 6), close=_close(v))
    assert r["complete"] is False and "covers 2 of" in r["left_out_of_the_reading"][0]
    assert date(2027, 1, 5) not in bf.due(st, date(2027, 2, 1), 4)


def test_changed_table_code_is_named(tmp_path, monkeypatch):
    from greyhound import fastloop as fl
    st = Store(root=tmp_path)
    monkeypatch.setattr(fl, "code_hash", lambda *a: "h")
    _frozen(st)
    meta = json.loads(st.get(f"{bf.PREFIX}/meta.json"))
    assert bf.changed_code(st, meta) == []
    monkeypatch.setitem(globals(), "TABLE_HASH", "older")
    _frozen(st)
    assert bf.changed_code(st, meta) == ["trials2"]


def test_a_rehearsal_reads_no_table_saved_after_its_time(tmp_path, monkeypatch):
    from research.greyhound import pit_card_check as pcc
    at = {"x/a.parquet": (datetime(2027, 1, 5, 8, 30, tzinfo=timezone.utc), 1),
          "x/b.parquet": (datetime(2027, 1, 5, 10, 30, tzinfo=timezone.utc), 1)}
    monkeypatch.setattr(pcc, "written_times", lambda store, prefix: at)
    st = Store(root=tmp_path)
    assert [k for k, _ in bf.saved_tables(st, DAY)] == ["x/b.parquet", "x/a.parquet"]
    assert [k for k, _ in bf.saved_tables(st, DAY, NOW)] == ["x/a.parquet"]

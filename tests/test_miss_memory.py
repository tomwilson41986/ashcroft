"""model/miss_memory.py on toy frames (made up, for the code only)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model import miss_memory as mm

COEF = {"own": 0.8, "riv": 0.6, "jky": 0.5}


def toy(days=60, seed=0):
    g, rows = np.random.default_rng(seed), []
    for k in range(days):
        for r in range(3):
            for h in g.choice(60, 8, replace=False):
                p = float(np.exp(g.uniform(1, 4)))
                rows.append((str(pd.Timestamp("2025-01-01") + pd.Timedelta(days=k))[:10], f"{k}_{r}", f"Horse {h} (IRE)", f"T{r}", ["Handicap", "Maiden Hurdle", "Handicap Chase"][r],
                             ["Flat", "National Hunt", "National Hunt"][r], 8.0 + r, p, "Rider " + "abcdefghi"[h % 9], "Yard " + "abcdefg"[h % 7], p * float(np.exp(g.normal(0.3 * (h % 3 - 1), .3)))))
    x = pd.DataFrame(rows, columns=mm.NEED + ["bsp"])
    return x.drop_duplicates(["date", "horse"]).reset_index(drop=True)


def apply(today, past, **kw):
    return mm.apply(today, past, COEF, **kw)


def safe_apply(today, past):
    return mm.safe_apply(today, past, coef=COEF)


@pytest.fixture(scope="module")
def data():
    x = toy(); d = x["date"].max(); return x[x.date < d], x[x.date == d].drop(columns="bsp").reset_index(drop=True), x


def test_pure_and_idempotent(data):
    past, today, _ = data; keep = today.copy(); a = apply(today, past)
    pd.testing.assert_frame_equal(today, keep)
    b = apply(today, pd.concat([past, past.sample(50, random_state=1)]).sample(frac=1, random_state=2))   # repeats, any order
    np.testing.assert_allclose(a["price_mem"], b["price_mem"], rtol=1e-12)
    c = apply(a.drop(columns=[x for x in a if x.startswith("mem_")]), past)                                 # run again on its own output
    np.testing.assert_allclose(a["price_mem"], c["price_mem"], rtol=1e-12); assert a["mem_shift"].abs().max() > 0


def test_today_and_later_days_never_read(data):
    past, today, x = data; a = apply(today, past); np.testing.assert_allclose(a["price_mem"], apply(today, x)["price_mem"])
    late = x[x.date == x.date.max()].assign(date="2025-06-01", bsp=999.0); np.testing.assert_allclose(a["price_mem"], apply(today, pd.concat([past, late]))["price_mem"])


def test_book_kept_and_order_kept(data):
    past, today, _ = data; a = apply(today, past); book = lambda c: (1 / a[c]).groupby(a.race).sum()
    np.testing.assert_allclose(book("price"), book("price_mem"), rtol=1e-9); assert list(a.horse) == list(today.horse)


def test_price_level_does_not_matter(data):
    past, today, _ = data; a = apply(today, past); b = apply(today, past.assign(price=past.price * 1.7)); np.testing.assert_allclose(a["price_mem"], b["price_mem"], rtol=1e-9)


def test_non_runner_in_the_past_leaves_no_miss(data):
    past, today, _ = data; extra = past.iloc[[0]].assign(horse="Never Ran", bsp=np.nan); np.testing.assert_allclose(apply(today, past)["price_mem"], apply(today, pd.concat([past, extra]))["price_mem"])


def test_non_runner_today_is_a_rerun_on_the_rest(data):
    past, today, _ = data; r = today.race.iloc[0]; a = apply(today, past); left = today.drop(index=0); b = apply(left, past)
    np.testing.assert_allclose(a.loc[a.race != r, "price_mem"], b.loc[b.race != r, "price_mem"]); i = b.index[b.race == r]
    np.testing.assert_allclose(b.loc[i, "mem_own"], a.loc[i, "mem_own"]); assert abs(b.loc[i, "mem_shift"].mean()) < 1e-9


def test_new_and_renamed_horse(data):
    past, today, _ = data; h = today.horse.iloc[0]; t = today.replace({h: "New Name"}); a = apply(t, past)
    assert a.mem_runs.iloc[0] == 0 and a.mem_own.iloc[0] == 0
    b = apply(t, past, aliases={"New Name": h}); np.testing.assert_allclose(b["price_mem"], apply(today, past)["price_mem"])


def test_country_suffix_does_not_matter(data):
    past, today, _ = data; np.testing.assert_allclose(apply(today, past)["price_mem"], apply(today.assign(horse=today.horse.str.replace(" (IRE)", "", regex=False)), past)["price_mem"])


def test_empty_history_missing_day_and_missing_price(data):
    past, today, _ = data; np.testing.assert_allclose(apply(today, past.iloc[:0])["price_mem"], today["price"])
    assert np.isfinite(apply(today, past[past.date != past.date.max()])["price_mem"]).all()
    t = today.copy(); t.loc[0, "price"] = np.nan; a = apply(t, past); s = a.race == a.race.iloc[0]; assert a.loc[s, "mem_shift"].eq(0).all(); pd.testing.assert_series_equal(a.loc[s, "price_mem"], t.loc[s, "price"], check_names=False)


def test_failure_leaves_prices(data):
    past, today, _ = data; a = safe_apply(today, past.drop(columns="bsp")); assert (a.price_mem == today.price).all() and a.mem_status.iloc[0].startswith("not applied"); assert safe_apply(today, past).mem_status.eq("ok").all()


def test_a_horse_always_missed_is_moved_the_right_way(data):
    past, today, _ = data; a = apply(today, past); g = a.horse.str.extract(r"(\d+)")[0].astype(int) % 3; assert a.mem_own[g == 2].mean() > 0 > a.mem_own[g == 0].mean()


def test_backtest_equals_one_day_at_a_time(data):
    past, today, x = data
    s = mm.backtest(x, COEF)
    a = apply(today, past)
    np.testing.assert_allclose(a["mem_shift"], s.reindex(x.index[x.date == x.date.max()]), atol=1e-10)


def test_jockey_term_reads_only_that_jockeys_earlier_rides(data):
    past, today, x = data
    c = {"jky": 1.0}
    a = mm.apply(today, past, c)
    day = (pd.to_datetime(today["date"].iloc[0]) - pd.to_datetime(past["date"])).dt.days.to_numpy()
    m = np.log(past["bsp"] / past["price"])
    m = (m - m.groupby([past["date"], past["race"]]).transform("mean")).to_numpy()
    old, mm.PASSES = mm.PASSES, 1                       # one pass: no fixed point, so the mean can be worked by hand
    try:
        a = mm.apply(today, past, c)
    finally:
        mm.PASSES = old
    for k, j in enumerate(today["jockey"]):
        w = np.where(past["jockey"] == j, np.exp(-day / 120.0), 0.0)
        assert a["mem_jky"].iloc[k] == pytest.approx((w * m).sum() / (w.sum() + 30.0), abs=1e-12)


def test_no_jockey_is_no_memory(data):
    past, today, _ = data
    a = mm.apply(today.assign(jockey=np.nan), past, {"jky": 1.0})
    assert a["mem_jky"].eq(0).all()


def test_refit_finds_a_horse_effect(data):
    _, _, x = data
    b = mm.refit(x, "2025-01-20", ("own",))
    assert 0.3 < b["own"] < 3


# ---- serving

def _live(tmp_path, days=40):
    """A made-up results table and prediction files, for the serving code only."""
    import sqlite3
    x = toy(days, seed=3)
    res = pd.DataFrame({"race_date": x.date, "race_time": "2.30.", "track": x.track + x.race.str[-1], "horse_name": x.horse, "jockey_name": x.jockey,
                        "trainer": x.trainer, "race_type": x.race_type, "race_name": "", "surface_type": "", "going_description": "Good",
                        "dist_furlongs": x.dist, "bfsp": x.bsp})
    db = tmp_path / "h.db"
    con = sqlite3.connect(db)
    day = x.date.max()
    res[res.race_date < day].to_sql("race_results", con, index=False)
    con.close()
    files = {d: pd.DataFrame({"runner_name": g.horse.str.replace(" (IRE)", "", regex=False), "predicted_bfsp": g.price * 1.1, "predicted_bfsp_pre_aw": g.price})
             for d, g in x.groupby("date")}
    card = res[res.race_date == day].drop(columns="bfsp").assign(predicted_bfsp=x[x.date == day].price.to_numpy())
    card["predicted_win_prob_norm"] = (1 / card.predicted_bfsp) / (1 / card.predicted_bfsp).groupby(card.track).transform("sum")
    f = tmp_path / "m.json"
    f.write_text('{"tag": "toy", "coef": {"own": 0.8, "riv": 0.6, "jky": 0.5}}')
    return card, str(db), str(f), (lambda d: files.get(d, pd.DataFrame()))


def test_serving_is_off_unless_named(tmp_path, monkeypatch):
    monkeypatch.delenv(mm.FILE_ENV, raising=False)
    card, db, _f, rd = _live(tmp_path)
    pd.testing.assert_frame_equal(mm.maybe_apply(card, db, reader=rd), card)


def test_the_shadow_changes_no_served_price(tmp_path, monkeypatch):
    monkeypatch.delenv(mm.REPLACE_ENV, raising=False)
    monkeypatch.setattr(mm, "LIVE_FROM", "2025-01-01")
    card, db, f, rd = _live(tmp_path)
    monkeypatch.setattr(mm.live_history, "__defaults__", ("horse_racing.db", None, "2025-01-01"))
    out = mm.maybe_apply(card, db, f, reader=rd)
    pd.testing.assert_frame_equal(out[card.columns], card)
    assert (np.log(out.predicted_bfsp_memory / out.predicted_bfsp).abs() > 1e-6).any()
    book = lambda c: (1 / out[c]).groupby(out.track).sum()  # noqa: E731
    np.testing.assert_allclose(book("predicted_bfsp_memory"), book("predicted_bfsp"), rtol=1e-9)


def test_replace_keeps_the_price_before_it(tmp_path, monkeypatch):
    card, db, f, rd = _live(tmp_path)
    monkeypatch.setattr(mm.live_history, "__defaults__", ("horse_racing.db", None, "2025-01-01"))
    out = mm.maybe_apply(card, db, f, replace=True, reader=rd)
    np.testing.assert_allclose(out.predicted_bfsp_pre_memory, card.predicted_bfsp)
    np.testing.assert_allclose(out.predicted_bfsp, out.predicted_bfsp_memory)
    np.testing.assert_allclose(out.groupby("track").predicted_win_prob_norm.sum(), 1.0)


def test_the_misses_are_read_against_the_price_before_every_correction(tmp_path):
    card, db, _f, rd = _live(tmp_path)
    h = mm.live_history(card.race_date.iloc[0], db, rd, first="2025-01-01")
    x = toy(40, seed=3)
    m = h.merge(x[["date", "horse", "price", "bsp"]], on=["date", "horse"], suffixes=("", "_x"))
    assert len(m) == len(h) == (x.date < x.date.max()).sum()
    np.testing.assert_allclose(m.price, m.price_x)                         # not the all-weather corrected price
    np.testing.assert_allclose(m.bsp, m.bsp_x)


def test_any_failure_leaves_the_prices(tmp_path):
    card, db, f, rd = _live(tmp_path)
    pd.testing.assert_frame_equal(mm.maybe_apply(card, db, str(tmp_path / "none.json"), replace=True, reader=rd), card)
    pd.testing.assert_frame_equal(mm.maybe_apply(card, str(tmp_path / "none.db"), f, replace=True, reader=rd), card)
    pd.testing.assert_frame_equal(mm.maybe_apply(card, db, f, replace=True, reader=lambda d: pd.DataFrame()), card)


def test_a_doubled_horse_costs_its_race_only(tmp_path, monkeypatch):
    card, db, f, rd = _live(tmp_path)
    monkeypatch.setattr(mm.live_history, "__defaults__", ("horse_racing.db", None, "2025-01-01"))
    two = pd.concat([card, card.iloc[[0]]], ignore_index=True)
    out = mm.maybe_apply(two, db, f, reader=rd)
    same = two.track == two.track.iloc[0]
    np.testing.assert_allclose(out.predicted_bfsp_memory[same], two.predicted_bfsp[same])
    assert (np.log(out.predicted_bfsp_memory[~same] / two.predicted_bfsp[~same]).abs() > 1e-6).any()


def test_a_runner_alone_in_its_race_costs_nobody_else_the_memory(tmp_path, monkeypatch):
    """Its price is 1.0, a book of one: until 24 Dec 2026 that read as a broken price and switched the memory off for the card."""
    card, db, f, rd = _live(tmp_path)
    monkeypatch.setattr(mm.live_history, "__defaults__", ("horse_racing.db", None, "2025-01-01"))
    first = card.track == card.track.iloc[0]
    one = pd.concat([card[first].iloc[[0]].assign(predicted_bfsp=1.0), card[~first]], ignore_index=True)
    out = mm.maybe_apply(one, db, f, replace=True, reader=rd)
    assert out.predicted_bfsp.iloc[0] == 1.0
    assert (np.log(out.predicted_bfsp[1:] / one.predicted_bfsp[1:]).abs() > 1e-6).any()


def test_too_many_unread_days_is_no_memory(tmp_path, monkeypatch, caplog):
    card, db, f, rd = _live(tmp_path)
    monkeypatch.setattr(mm.live_history, "__defaults__", ("horse_racing.db", None, "2025-01-01"))
    asked = []

    def refused(n):
        def reader(d):
            asked.append(d)
            return pd.DataFrame() if len(asked) <= n else rd(d)
        asked.clear()
        return reader
    assert "predicted_bfsp_pre_memory" in mm.maybe_apply(card, db, f, replace=True, reader=refused(3)).columns       # 3 of 39 days: served
    pd.testing.assert_frame_equal(mm.maybe_apply(card, db, f, replace=True, reader=refused(20)), card)
    assert "miss memory NOT applied" in caplog.text and len(asked) == 4                                              # and it stops asking


def test_all_weather_is_read_from_the_code_or_the_going():
    r = pd.DataFrame({"race_date": "2025-01-01", "track": ["Southwell", "Southwell", "Newcastle", "Newcastle"], "race_time": "2.00.", "horse_name": list("abcd"),
                      "race_type": ["", "Hurdle", "", ""], "surface_type": "Undulating", "race_code": ["All Weather", "National Hunt", None, None],
                      "going_description": ["", "Good", "Standard To Slow", "Good"], "dist_furlongs": 8.0})
    assert list(mm._facts(r, 3.0)["code"]) == ["aw", "hurdle", "aw", "flat"]


def test_the_all_weather_refit_goes_on_only_with_the_memory():
    """The served files: the correction refitted on the memory's price is used where the memory took the price's place."""
    from pathlib import Path

    from model import aw_member
    root = Path(__file__).resolve().parents[1] / "data" / "models"
    given = (*aw_member.load(root / "aw_member" / "aw_member_meta.json"), "inputs", "given")
    served, shadow = pd.DataFrame({"predicted_bfsp_pre_memory": [3.0]}), pd.DataFrame({"predicted_bfsp_memory": [3.0]})
    file = str(root / "miss_memory.json")
    got = mm.aw_for(served, given, file)
    assert got[1]["tag"] == "aw-fit-1224" and got[2] == "inputs" and got[1]["numeric"] == given[1]["numeric"]
    assert got[1]["categorical"] == given[1]["categorical"]
    assert mm.aw_for(shadow, given, file) is given                       # a shadow, or a day it failed: as it always was
    assert mm.aw_for(served, None, file) is None                         # the correction off stays off
    assert mm.aw_for(served, given, str(root / "no_such.json")) is given  # a refit that cannot be read: the usual one


def test_both_prediction_jobs_serve_it_the_same_way():
    """The owner, 24 Dec 2026: "Use it from 26 December". The evening and the morning run price the same card the same way."""
    import yaml
    root = Path(__file__).resolve().parent.parent
    got = []
    for f in ("predict.yml", "predict-evening.yml"):
        jobs = yaml.safe_load((root / ".github" / "workflows" / f).read_text())["jobs"]
        env = [s["env"] for j in jobs.values() for s in j["steps"] if "pipeline.predict" in str(s.get("run", ""))]
        assert len(env) == 1
        got.append({k: env[0].get(k) for k in ("MISS_MEMORY_FILE", "MISS_MEMORY_REPLACE", "AW_MEMBER_FILE", "CARD_AS_TABLE",
                                               "RESIDUAL_MEMBER_FILE", "RESIDUAL_MEMBER_REPLACE")})
    assert got[0] == got[1] and got[0]["MISS_MEMORY_REPLACE"] == "yes"
    assert got[0]["RESIDUAL_MEMBER_REPLACE"] is None and (root / got[0]["RESIDUAL_MEMBER_FILE"]).exists()      # beside the price only
    meta = root / got[0]["MISS_MEMORY_FILE"]
    assert set(json.loads(meta.read_text())["coef"]) == {"own", "riv", "jky"}
    assert (meta.parent / json.loads(meta.read_text())["aw_member_file"]).exists()

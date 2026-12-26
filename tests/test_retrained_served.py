"""The retrained price served from race day 16 January 2027 (pipeline/retrained.py, serve-retrained.yml; ledger serve-retrained-0116): nothing before that day, one
price a day, a race whole or not at all, and the file as it was on any failure. Every price here is made up."""
import hashlib
import io
import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from botocore.exceptions import ClientError

import auto_trade
from laybook.live import day_prices
from model import miss_memory as mm
from pipeline import predict, retrained as rt
from trading.exchange import Market
from ultra_betting.data.schemas import Prediction
from ultra_betting.model.predict import predictions_to_dataframe

ROOT = Path(__file__).resolve().parents[1]
S = rt.setting()
DAY, EVE = "2027-01-16", "2027-01-15"
TRACKS = (("Ascot", "1:05", 9), ("Ascot", "1:40", 6), ("Kempton (AW)", "5.30", 11), ("Kempton (AW)", "6.00", 8), ("Lingfield", "2:15", 7), ("Lingfield", "2:50", 1))


def error(code, status):
    return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "S3")


class S3:
    """An S3 of a dict: ETags, conditional writes, the errors botocore raises. `fail`: calls that break; `before_put`: run before a write is looked at."""

    def __init__(self, files=None):
        self.files, self.puts, self.fail, self.before_put = dict(files or {}), [], (), None

    def _at(self, call, key):
        if call in self.fail:
            raise error("SlowDown", 503)
        if key not in self.files:
            raise error("404" if call == "head" else "NoSuchKey", 404)
        return self.files[key]

    def get_object(self, Bucket, Key):
        raw = self._at("get", Key)
        return {"Body": io.BytesIO(raw), "ETag": hashlib.md5(raw).hexdigest()}

    def head_object(self, Bucket, Key):
        return {"ETag": hashlib.md5(self._at("head", Key)).hexdigest()}

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000):
        if "head" in self.fail:
            raise error("SlowDown", 503)
        return {"KeyCount": len([k for k in self.files if k.startswith(Prefix)][:MaxKeys])}

    def put_object(self, Bucket, Key, Body, IfMatch=None):
        if "put" in self.fail or Key in self.fail:
            raise error("SlowDown", 503)
        if self.before_put:
            self.before_put(self, Key)
        if IfMatch is not None and hashlib.md5(self.files[Key]).hexdigest() != IfMatch:
            raise error("PreconditionFailed", 412)
        self.puts.append(Key)
        self.files[Key] = Body


def the_frame(seed=0):
    """A day as pipeline/predict.py writes it: no market id (Betfair refuses GitHub's machine), the memory's price, then the all-weather level on Kempton."""
    r, out = np.random.default_rng(seed), []
    for track, off, n in TRACKS:
        old = np.exp(-(lambda u: u - np.log(np.exp(u).sum()))(r.normal(0, 1, n)))
        for i, p in enumerate(old):
            f = 1.08 if "AW" in track else 1.0
            out.append(Prediction(date=DAY, venue=track, race_time=off, runner_name=f"{track[:3]}{off[0]}{off[-2:]} Horse {'ABCDEFGHIJKL'[i]} (IRE)", predicted_bfsp=float(p * f),
                                  predicted_win_prob=float(1 / p), predicted_bfsp_pre_aw=float(p), aw_factor=f, predicted_bfsp_pre_memory=float(p) * 1.02 if n > 1 else None,
                                  racecard_odds=float(p)))
    return predictions_to_dataframe(out)


def the_shadow(day, p, seed=1, spread=0.2):
    """The retrained price of the same card and its companion, in the words research/shadow/candidate.py writes."""
    q = pd.DataFrame({"written": "x", "race_date": day, "track": p.venue, "race_time": p.race_time, "horse_name": p.runner_name})
    u = -np.log(p.predicted_bfsp) + np.random.default_rng(seed).normal(0, spread, len(p))
    race = p.venue + p.race_time
    q["price"], q["price_layer"] = 2.0, 1 / (np.exp(u) / np.exp(u).groupby(race).transform("sum"))
    return q, {"day": day, "late": False, "runners": len(q), "model_sha256": S["model_sha256"]}


def raw(d):
    return d.to_csv(index=False).encode()


def a_day(day=DAY, p=None, q=None, said=None):
    p = the_frame() if p is None else p
    a, b = the_shadow(day, p)
    return S3({f"predictions/{day}.csv": raw(p), f"shadow/candidate_v2/{day}.csv": raw(a if q is None else q),
               f"shadow/candidate_v2/{day}.json": json.dumps(b if said is None else {**b, **said}).encode()})


class Clock:
    def __init__(self, hhmm="04:20", day=DAY):
        self.t = datetime.fromisoformat(f"{day}T{hhmm}:00+00:00")

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += timedelta(seconds=s)


def run(s3, day=DAY, hhmm="04:20", clock=None, args=(), env=None):
    c = clock or Clock(hhmm, day)
    return rt.main(["--day", day, *args], rt.Store(s3), c.now, c.sleep)


def served(s3, day=DAY):
    return pd.read_csv(io.BytesIO(s3.files[f"predictions/{day}.csv"]), dtype={"race_time": str, "market_id": str})


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(rt.time, "sleep", lambda s: None)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)


# ------------------------------------------------------------------------------------------------- before the day
def test_the_switch_is_on_from_16_january_and_names_the_registered_model():
    assert S["on"] is True and S["from"] == DAY and S["cut_off_london"] == "05:10"
    line = [json.loads(x) for x in (ROOT / "reports/research_ledger.jsonl").read_text().splitlines() if '"candidate-forward-1225"' in x][0]
    assert S["model_sha256"] in line["design"]


def test_nothing_at_all_changes_before_that_day(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    s3 = a_day(EVE)
    was = dict(s3.files)
    assert run(s3, EVE) == 0
    assert s3.files == was and s3.puts == []                              # both files there, sane and in time: a rehearsal
    assert '"state": "rehearsed"' in caplog.text and "nothing written" in caplog.text
    # the 03:00 job's own path: the very frame it was given, and S3 not even opened
    monkeypatch.setattr(rt, "Store", lambda *a: pytest.fail("S3 was looked at"))
    df = the_frame()
    for day in ("2026-12-27", EVE):
        assert predict.as_served(df, datetime.fromisoformat(day).date(), "predictions") is df
    assert predict.as_served(df, datetime.fromisoformat(DAY).date(), "predictions_evening") is df       # the night-before run: its own file, any day


def test_off_is_off_and_a_switch_that_cannot_be_read_is_off(tmp_path):
    for n, text in enumerate((json.dumps({**S, "on": False}), json.dumps({**S, "on": "yes"}), "{", json.dumps({k: v for k, v in S.items() if k != "from"}))):
        f = tmp_path / f"{n}.json"
        f.write_text(text)
        s3 = a_day()
        assert rt.main(["--day", DAY], rt.Store(s3), Clock().now, Clock().sleep, f) == 0 and s3.puts == []
    assert rt.setting(tmp_path / "none.json") is None


# ------------------------------------------------------------------------------------------------------ the swap
def test_from_that_day_every_reader_gets_the_retrained_price(monkeypatch):
    p, s3 = the_frame(), a_day()
    q, _ = the_shadow(DAY, p)
    first = s3.files[f"predictions/{DAY}.csv"]
    run(s3)
    assert s3.puts == [f"predictions_original/{DAY}.csv", f"predictions/{DAY}.csv"] and s3.files[f"predictions_original/{DAY}.csv"] == first
    x, race = served(s3), p.venue + p.race_time
    lone = race.map(race.value_counts()).eq(1)
    np.testing.assert_allclose(x[rt.KEPT], p.predicted_bfsp)
    book = lambda v: (1 / v).groupby(race).sum()                                                                                 # noqa: E731
    np.testing.assert_allclose(book(x.predicted_bfsp), book(p.predicted_bfsp))                         # the level it was served at, all-weather's too
    inside = lambda v: np.log(v) - np.log(v).groupby(race).transform("mean")                                                     # noqa: E731
    np.testing.assert_allclose(inside(x.predicted_bfsp), inside(q.price_layer), atol=1e-9)             # and the retrained price inside each race
    np.testing.assert_allclose(x.predicted_win_prob[~lone], ((1 / q.price_layer))[~lone], rtol=1e-6)
    np.testing.assert_allclose(x.predicted_win_prob.groupby(race).sum(), 1)
    assert (x.predicted_bfsp[lone] == p.predicted_bfsp[lone]).all()                                    # a runner alone is priced 1.0 and stays so
    # everything else letter for letter
    a, b = (rt._table(v).drop(columns=[c for c in (rt.PRICE, rt.CHANCE, rt.KEPT) if c in rt._table(v)]) for v in (first, s3.files[f"predictions/{DAY}.csv"]))
    pd.testing.assert_frame_equal(a, b)
    # the live trader's reader and the lay book's
    monkeypatch.setattr(auto_trade, "_s3", lambda: s3)
    got = auto_trade.load_predictions(datetime.fromisoformat(DAY).date(), None)
    off = datetime(2027, 1, 16, 13, 5, tzinfo=timezone.utc)
    ascot = p[race == "Ascot1:05"]
    m = Market("1.1", "Ascot", "GB", off, "R1", {i: n.replace(" (IRE)", "") for i, n in enumerate(ascot.runner_name)})
    mine = day_prices(got, [m])
    assert mine == {("1.1", i): pytest.approx(v) for i, v in enumerate(x.predicted_bfsp[ascot.index])}


def test_a_second_pass_changes_nothing(caplog):
    caplog.set_level(logging.INFO)
    s3 = a_day()
    run(s3)
    was, n = dict(s3.files), len(s3.puts)
    for hhmm in ("04:40", "05:40"):                                       # the second machine, in time or not: nothing written, nobody told
        caplog.clear()
        run(s3, hhmm=hhmm)
        assert s3.files == was and len(s3.puts) == n and '"state": "already"' in caplog.text


@pytest.mark.parametrize("why", ["no price", "not a price", "one", "twice", "not on it"])
def test_a_race_is_swapped_whole_or_not_at_all(why):
    p = the_frame()
    q, _ = the_shadow(DAY, p)
    race, k = p.venue + p.race_time, 3                                    # the fourth runner of Ascot's first race
    if why == "not on it":
        gone = q.price_layer[k]
        q = q.drop(k)
        q.loc[race[q.index] == "Ascot1:05", "price_layer"] *= 1 - 1 / gone                              # its book still sums to one: a reserve that came in later
    elif why == "twice":
        q.loc[k, "horse_name"] = q.horse_name[2]
    elif why != "not on it":
        q["price_layer"] = q["price_layer"].astype(object)
        q.loc[k, "price_layer"] = {"no price": "", "not a price": "inf", "one": "0.9"}[why]
    s3 = a_day(q=q, said={"runners": len(q)})
    run(s3)
    x = served(s3).predicted_bfsp
    here = race == "Ascot1:05"
    np.testing.assert_array_equal(x[here], p.predicted_bfsp[here])
    rest = ~here & race.map(race.value_counts()).gt(1)
    assert (np.abs(np.log(x[rest] / p.predicted_bfsp[rest])) > 1e-9).all()


def test_a_non_runner_taken_off_the_card_since_leaves_the_race_its_book():
    p = the_frame()
    q, said = the_shadow(DAY, p)
    p2 = p.drop(2).reset_index(drop=True)                                 # priced this morning, gone from the predictions
    s3 = a_day(p=p2, q=q, said=said)
    run(s3)
    x, race = served(s3), p2.venue + p2.race_time
    a = race == "Ascot1:05"
    assert (1 / x.predicted_bfsp[a]).sum() == pytest.approx((1 / p2.predicted_bfsp[a]).sum()) and x.predicted_win_prob[a].sum() == pytest.approx(1)
    r = x.predicted_bfsp[a].to_numpy() / q.price_layer.drop(2)[:a.sum()].to_numpy()
    np.testing.assert_allclose(r, r[0])


# -------------------------------------------------------------------------------- what leaves the day on today's price
def _bad(name):
    p = the_frame()
    q, said = the_shadow(DAY, p)
    race = p.venue + p.race_time
    if name == "another model":
        said["model_sha256"] = "0"
    elif name == "another day":
        said["day"] = EVE
    elif name == "late":
        said["late"] = True
    elif name == "cut short":
        q = q.iloc[:-1]
    elif name == "a book not one":
        q.loc[race == "Ascot1:40", "price_layer"] *= 1.2
    elif name == "too few races":
        keep = race.isin(["Ascot1:05", "Ascot1:40"])
        q, said["runners"] = q[keep], int(keep.sum())
    elif name == "names shuffled":
        r = np.random.default_rng(3)
        q["price_layer"] = q.price_layer.groupby(race).transform(lambda v: r.permutation(v.to_numpy()))
    elif name == "too far":
        u = -2.2 * np.log(p.predicted_bfsp)
        q["price_layer"] = 1 / (np.exp(u) / np.exp(u).groupby(race).transform("sum"))
    return a_day(p=p, q=q, said=said)


@pytest.mark.parametrize("name, says", [("another model", "another model"), ("another day", "not the day's own"), ("late", "not the day's own"), ("cut short", "not the day's own"),
                                        ("a book not one", "do not sum to one"), ("too few races", "2 of 5 races"), ("names shuffled", "correlates"), ("too far", "on average")])
def test_a_price_that_is_not_sane_leaves_the_file_as_it_was(name, says, tmp_path, monkeypatch):
    s3, out = _bad(name), tmp_path / "out"
    was = dict(s3.files)
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert run(s3, hhmm="05:08") == 0
    assert s3.files == was and s3.puts == []
    assert "state=no" in out.read_text() and says in out.read_text().split("tell=")[1]                  # and the owner is told why


def test_a_late_price_leaves_the_day_and_nothing_is_written_after_the_cut_off(monkeypatch, tmp_path):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    s3 = a_day()
    run(s3, hhmm="05:10")                                                 # both there, a minute too late
    assert s3.puts == [] and "past 05:10 London" in out.read_text()
    late, c = a_day(), Clock("05:00")
    held = {k: late.files.pop(k) for k in list(late.files) if k.startswith("shadow/")}
    run(late, clock=c)
    assert late.puts == [] and c.t.strftime("%H:%M") == "05:10" and "the retrained price is not there" in out.read_text()
    # the clock passes the cut-off between the reading and the writing
    s3, c = a_day(), Clock("05:09")
    s3.before_put = lambda s, key: setattr(c, "t", c.t + timedelta(minutes=2)) if key.startswith("predictions_original") else None
    was = s3.files[f"predictions/{DAY}.csv"]
    run(s3, clock=c)
    assert s3.files[f"predictions/{DAY}.csv"] == was
    # and it is waited for: there at 04:31 when looked for from 04:20
    s3, c = a_day(), Clock("04:20")
    held = {k: s3.files.pop(k) for k in list(s3.files) if k.startswith("shadow/")}

    def sleep(s):
        c.sleep(s)
        if c.t.strftime("%H:%M") == "04:31":
            s3.files.update(held)
    rt.main(["--day", DAY], rt.Store(s3), c.now, sleep)
    assert rt.KEPT in served(s3) and c.t.strftime("%H:%M") == "04:31"


def test_the_cut_off_is_london_s_because_the_lay_book_s_window_is():
    assert rt.cut_off(DAY, S) == datetime(2027, 1, 16, 5, 10, tzinfo=timezone.utc) and rt.cut_off("2027-04-10", S) == datetime(2027, 4, 10, 4, 10, tzinfo=timezone.utc)
    config = json.loads((ROOT / "laybook/config.json").read_text())
    assert S["cut_off_london"] < config["from"] and S["cut_off_london"] < json.loads((ROOT / "trading/config_live.json").read_text())["trade_from"]


@pytest.mark.parametrize("key", [f"trading/private/live/{DAY}/funds_trade_045012.json", f"betfair_live/{DAY}/books_trader.csv.gz", f"trading/live/{DAY}/ledger.csv"])
def test_a_trader_that_has_started_keeps_the_price_it_started_on(key):
    """A session started by hand at 04:50 has read the predictions and asked for no book: only its funds file says so (auto_trade.keep_funds)."""
    s3 = a_day()
    s3.files[key] = b"x"
    was = dict(s3.files)
    run(s3, hhmm="05:07")
    assert s3.files == was


@pytest.mark.parametrize("fail", [("get",), ("head",), ("put",), (f"predictions/{DAY}.csv",)])
def test_any_failure_of_s3_leaves_the_file_as_it_was(fail):
    s3 = a_day()
    was = s3.files[f"predictions/{DAY}.csv"]
    s3.fail = fail
    assert run(s3, hhmm="05:08") == 0
    assert s3.files[f"predictions/{DAY}.csv"] == was


def test_predictions_written_again_while_the_swap_was_made_are_never_overwritten():
    s3, new, seen = a_day(), raw(the_frame().assign(racecard_odds=7.0)), []

    def again(s, key):
        if key == f"predictions/{DAY}.csv" and not seen:
            seen.append(1)
            s.files[key] = new                                            # the 03:00 job run a second time, between our read and our write
    s3.before_put = again
    run(s3)
    assert (served(s3).racecard_odds == 7.0).all() and rt.KEPT in served(s3) and s3.files[f"predictions_original/{DAY}.csv"] == new


# ---------------------------------------------------------------------------------------------- the file written again
def test_a_second_run_of_the_predictions_keeps_the_day_s_price(monkeypatch):
    s3 = a_day()
    day = datetime.fromisoformat(DAY).date()
    rt_store = rt.Store(s3)
    monkeypatch.setattr(rt, "Store", lambda: rt_store)
    df = the_frame()
    assert predict.as_served(df, day, "predictions") is df                # not swapped yet: the first run, or a day left on today's price
    rt.once(DAY, rt_store, S, Clock().now)
    was = served(s3)
    new = the_frame().drop(index=[4, 20]).reset_index(drop=True)          # two non-runners since, at noon
    new.loc[len(new)] = {**new.iloc[-2].to_dict(), "runner_name": "A Reserve", "predicted_bfsp": 9.0}   # and a horse nobody priced this morning, in the 2:15
    out = predict.as_served(new, day, "predictions")
    race = out.venue + out.race_time
    k = out.runner_name.map(was.set_index("runner_name").predicted_bfsp)
    for r in ("Ascot1:05", "Ascot1:40", "Kempton (AW)5.30", "Kempton (AW)6.00"):
        q = (out.predicted_bfsp / k)[race == r]
        np.testing.assert_allclose(q, q.iloc[0])                          # the morning's prices, the race's book the new one's
        assert (1 / out.predicted_bfsp[race == r]).sum() == pytest.approx((1 / new.predicted_bfsp[race == r]).sum()) and out.predicted_win_prob[race == r].sum() == pytest.approx(1)
    np.testing.assert_array_equal(out.predicted_bfsp[race == "Lingfield2:15"], new.predicted_bfsp[race == "Lingfield2:15"])
    np.testing.assert_array_equal(out[rt.KEPT], new.predicted_bfsp)
    # written, it is a day already done: neither job touches it again
    s3.files[f"predictions/{DAY}.csv"] = raw(out)
    assert rt.once(DAY, rt_store, S, Clock().now) == {"state": "already"}
    np.testing.assert_allclose(predict.as_served(new, day, "predictions").predicted_bfsp, out.predicted_bfsp)


def test_the_predictions_are_written_whatever_becomes_of_this(monkeypatch, capsys):
    df, day = the_frame(), datetime.fromisoformat(DAY).date()
    s3 = a_day()
    s3.fail = ("get",)
    monkeypatch.setattr(rt, "Store", lambda: type("X", (), {"read": lambda self, k: s3.get_object("b", k)})())
    assert predict.as_served(df, day, "predictions") is df and "\n::warning::" in "\n" + capsys.readouterr().out
    monkeypatch.setattr(rt, "at_write", lambda *a: 1 / 0)
    assert predict.as_served(df, day, "predictions") is df
    src = (ROOT / "pipeline/predict.py").read_text()
    assert src.count("write_csv(out_prefix") == src.count("write_csv(out_prefix, target_date, as_served(") == 2


def test_the_miss_memory_goes_on_learning_from_the_price_it_is_defined_on(tmp_path):
    p = the_frame()
    p.loc[p.venue.str.startswith("Kempton"), ["predicted_bfsp_pre_memory"]] = np.nan                  # a day the memory failed on those races
    p.loc[p.venue.eq("Lingfield"), ["predicted_bfsp_pre_memory", "predicted_bfsp_pre_aw"]] = np.nan     # and one both layers did
    s3 = a_day(p=p)
    run(s3)
    db = tmp_path / "h.db"
    with sqlite3.connect(db) as c:
        pd.DataFrame({"race_date": DAY, "race_time": p.race_time, "track": p.venue, "horse_name": p.runner_name, "jockey_name": "J", "trainer": "T", "race_type": "", "bfsp": 5.0,
                      "dist_furlongs": 8.0}).to_sql("race_results", c, index=False)
    got = mm.live_history("2027-01-17", str(db), lambda d: served(s3)).set_index("horse")["price"]
    want = p.set_index("runner_name").pipe(lambda x: x.predicted_bfsp_pre_memory.fillna(x.predicted_bfsp_pre_aw).fillna(x.predicted_bfsp))
    np.testing.assert_allclose(got.reindex(want.index), want)
    assert (np.abs(np.log(served(s3).predicted_bfsp / p.predicted_bfsp)) > 1e-9).mean() > 0.9


# ---------------------------------------------------------------------------------------------------- the workflow
def test_the_job_holds_no_betfair_key_and_ends_before_the_trader_reads():
    text = (ROOT / ".github/workflows/serve-retrained.yml").read_text()
    w = yaml.safe_load(text)
    assert [c["cron"] for c in w[True]["schedule"]] == ["50 3 * * *", "35 4 * * *"] and w["permissions"] == {"contents": "read"}
    assert not any(x in text for x in ("BETFAIR", "HRB_", "SMTP", "TRADING_LIVE", "LAY_BOOK"))
    job, alert = w["jobs"]["serve"], w["jobs"]["alert"]
    assert job["runs-on"] == alert["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] >= 90
    assert w[True]["workflow_dispatch"]["inputs"]["rehearse"]["default"] is True                        # by hand it looks, unless told otherwise
    assert "github.event.schedule == '35 4 * * *'" in alert["if"] and "secrets." not in yaml.safe_dump(alert)
    code = (ROOT / "pipeline/retrained.py").read_text()
    assert code.count("put_object(") == 1 and code.count("store.put(") == 2

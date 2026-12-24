"""p_hc's inputs on a runner (us/hc_inputs.py) and load_hc's handling of us.hrn_cramer_model.predict
(us/compare_hrn_cramer_tom.py). Every table here is a hand-built FIXTURE, never market data."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest
import yaml

from us import compare_hrn_cramer_tom as C
from us import hc_inputs as I
from us import hrn_cramer_model as H
from us import panel as P

ROOT = Path(__file__).resolve().parents[1]
DAYS = ["2026-12-05", "2026-12-06"]


def _frame(day: str) -> pd.DataFrame:
    """FIXTURE: one two-runner race priced by the HRN + Cramer model's interface."""
    return pd.DataFrame({"date": [day, day], "track": ["AQU", "AQU"], "race": [1, 1], "program": ["1", "2"],
                         "horse": ["Alpha", "Bravo"], "p_hc": [0.6, 0.4], "has_psr": [0, 0]})


# ---------------------------------------------------------------------------------------------------------- load_hc

def test_load_hc_survives_a_predict_that_exits(monkeypatch):
    def exits(day, *a, **k):
        raise SystemExit("give --db, --pp and --cramer (or US_HRN_DB, US_PP_CSV, US_CRAMER_CSV)")
    monkeypatch.setattr(H, "predict", exits)
    rep = {}
    assert C.load_hc("module", DAYS, rep) is None
    assert rep["days_priced"] == 0 and set(rep["days_failed"]) == set(DAYS)
    assert all(v.startswith("SystemExit") for v in rep["days_failed"].values())
    assert rep["note"].startswith("no data found")


def test_load_hc_takes_the_frame_from_predicts_tuple_and_counts_failed_days(monkeypatch):
    def predict(day, *a, **k):
        if day == "2026-12-07":
            raise ValueError("a bad day")
        return _frame(day), {"day": day}
    monkeypatch.setattr(H, "predict", predict)
    rep = {}
    d = C.load_hc("module", [*DAYS, "2026-12-07"], rep)
    assert list(d.columns) == list(C.HC_COLUMNS) and len(d) == 4
    assert sorted(d["date"].unique()) == DAYS
    assert rep["days_priced"] == 2 and list(rep["days_failed"]) == ["2026-12-07"] and rep["rows"] == 4


def test_load_hc_still_takes_a_bare_frame(monkeypatch):
    monkeypatch.setattr(H, "predict", lambda day, *a, **k: _frame(day))
    assert len(C.load_hc("module", DAYS)) == 4


def test_load_hc_without_inputs_falls_back_instead_of_exiting(monkeypatch):
    for v in ("US_HRN_DB", "US_PP_CSV", "US_CRAMER_CSV"):
        monkeypatch.delenv(v, raising=False)
    rep = {}
    assert C.load_hc("module", DAYS, rep) is None              # the real predict: read_inputs raises SystemExit
    assert len(rep["days_failed"]) == 2


# ------------------------------------------------------------------------------------------------------- converters

def _pp_rows(extra: dict | None = None) -> pd.DataFrame:
    """FIXTURE: Power Picks rows with the parsed columns (us/power_picks_parse.py, winchell's power_picks.csv)."""
    rows = []
    for day, track in (("2026-12-05", "AQU"), ("2026-12-05", "GP"), ("2026-12-06", "AQU")):
        for k in range(1, 5):
            rows.append({"source": "HRN Power Picks", "file": f"{track}_{day}.pdf", "file_sha256_16": "0" * 16,
                         "track_code": track, "track_name": track, "date": day, "title_date": day, "race": "1",
                         "post_time_et": "12:00", "conditions": "", "program": str(k), "horse": f"H{k}",
                         "name_truncated": "False", "ml": "3/1", "pick_rank": str(k), "score": str(40 + k),
                         **(extra or {})})
    return pd.DataFrame(rows).astype(str)


def _cramer_rows(extra: dict | None = None) -> pd.DataFrame:
    """FIXTURE: Cramer rows with the parsed columns (us/cramer_parse.py, winchell's hrn_cramer.csv)."""
    return pd.DataFrame([{"track": "AQU", "date": "2026-12-05", "race": "1", "program": str(k), "pp": str(k),
                          "horse": f"H{k}", "scratched": "0", "dslr": "20", "ml": "3/1", "factors": "1",
                          "psr": str(60 + k), "file": "AQU_2026-12-05_full_pp.pdf", **(extra or {})}
                         for k in range(1, 4)]).astype(str)


def test_the_s3_and_the_winchell_shapes_both_pass_and_s3_comes_first():
    s3 = _pp_rows({"fetched_at_utc": "2026-12-05T02:40:00Z"})           # the S3 parsed table's extra column
    s3 = s3[s3["track_code"] == "AQU"]
    winchell = _pp_rows()
    winchell["score"] = "99"
    out, rep = I.to_pp([("s3", s3), ("winchell", winchell)], DAYS)
    assert list(out.columns) == [*I.PP_NEEDS, "source"]
    assert rep["cards_by_source"] == {"s3": 2, "winchell": 1}             # GP 5 Dec only from the extract
    assert (out.loc[out["source"] == "s3", "score"] != "99").all()
    assert rep["duplicates_date_track_race_rank"] == 0 and rep["rows_out"] == 12


def test_cramer_converter_keeps_both_shapes_and_cuts_to_the_days():
    s3 = _cramer_rows({"tz": "ET", "file_sha256_16": "0" * 16, "fetched_at_utc": "2026-12-05T12:00:00Z"})
    winchell = _cramer_rows({"status": ""})
    late = _cramer_rows()
    late["date"], late["track"] = "2026-12-09", "GP"
    out, rep = I.to_cramer([("s3", s3), ("winchell", pd.concat([winchell, late]))], DAYS)
    assert rep["by_source"] == {"s3": 3, "winchell": 0} and rep["rows_out"] == 3
    assert list(out.columns) == [*I.CRAMER_NEEDS, "source"]


def test_a_table_without_a_read_column_is_refused():
    with pytest.raises(I.SchemaError):
        I.to_cramer([("s3", _cramer_rows().drop(columns="psr"))], DAYS)
    with pytest.raises(I.SchemaError):
        I.to_pp([("s3", _pp_rows().drop(columns="name_truncated"))], DAYS)


def test_the_converted_tables_feed_the_models_feature_functions():
    pp, _ = I.to_pp([("x", _pp_rows())], DAYS)
    picks, bad = P.hrn_features(pp)
    assert len(picks) == 12 and bad.empty
    cr, _ = I.to_cramer([("x", _cramer_rows())], DAYS)
    assert P.psr_features(cr)["psr_rank"].tolist() == [3.0, 2.0, 1.0]


# ------------------------------------------------------------------------------------------------------------- feed

def _feed(path: Path) -> Path:
    """FIXTURE: a feed database with us/hrn_feed.py's schema and two days of rows."""
    from us.hrn_feed import connect
    con = connect(path)
    for day in ("2026-12-04", "2026-12-05"):
        for k in (1, 2):
            con.execute("insert into entries (slug, track_code, race_date, kind, race, program, pp, horse, ml_text, "
                        "scratched, also_eligible, last_speed, fetched_at_utc) values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        ("aqueduct", "AQU", day, "morning", 1, str(k), str(k), f"H{k}", "3/1", 0, 0, "80",
                         f"{day}T16:00:00Z"))
            con.execute("insert into results (slug, track_code, race_date, race, finish, program, horse, speed) "
                        "values (?,?,?,?,?,?,?,?)", ("aqueduct", "AQU", day, 1, str(k), str(k), f"H{k}", "80"))
    con.commit()
    con.close()
    return path


def test_slim_feed_cuts_to_the_days_and_read_feed_reads_it(tmp_path):
    src = _feed(tmp_path / "full.sqlite")
    rep = I.slim_feed(src, tmp_path / "days.sqlite", ["2026-12-05"])
    assert rep["entries"] == {"rows_in_for_days": 2, "rows_out": 2, "by_date": {"2026-12-05": 2}}
    ent, res = H.read_feed(tmp_path / "days.sqlite")
    assert len(ent) == 2 and len(res) == 2 and set(ent["race_date"]) == {"2026-12-05"}
    assert I.slim_feed(src, tmp_path / "days.sqlite", ["2026-12-05"]) == rep            # a rerun writes the same


def test_check_feed_refuses_a_database_without_a_read_column(tmp_path):
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.execute("create table entries (slug, race_date, kind, race, program, horse)")
    con.execute("create table results (slug, race_date, race, finish, program, horse, speed)")
    con.close()
    with pytest.raises(I.SchemaError):
        I.check_feed(db)


def test_gather_from_a_store_gives_the_three_paths_read_inputs_takes(tmp_path):
    from sources.common import Store
    from us.hrn_feed import S3_KEY
    root = tmp_path / "store"
    (root / Path(S3_KEY).parent).mkdir(parents=True)
    _feed(root / S3_KEY)
    for prefix, t in ((P.PP_PARSED_PREFIX, _pp_rows()), (P.CRAMER_PARSED_PREFIX, _cramer_rows())):
        (root / prefix).mkdir(parents=True)
        t[t["date"] == "2026-12-05"].to_csv(root / prefix / "2026-12-05.csv", index=False)
    paths, rep = I.gather(Store(root=root), ["2026-12-05"], tmp_path / "out")
    assert set(paths) == {"db", "pp", "cramer"}
    assert rep["pp"]["s3_days_held"] == ["2026-12-05"] and rep["pp"]["cards_by_source"][
        "s3 sources/us/power_picks/parsed/<date>.csv"] == 2
    got = H.read_inputs(paths["db"], paths["pp"], paths["cramer"])
    s3 = lambda t: t[t["source"].str.startswith("s3")]
    assert len(got["entries"]) == 2 and len(s3(got["pp"])) == 8 and len(s3(got["cramer"])) == 3
    assert not (set(zip(s3(got["pp"])["date"], s3(got["pp"])["track_code"]))
                & set(zip(got["pp"].loc[~got["pp"]["source"].str.startswith("s3"), "date"],
                          got["pp"].loc[~got["pp"]["source"].str.startswith("s3"), "track_code"])))


def test_the_extracts_hold_the_combo_days_and_the_read_columns():
    for f, needs in ((I.EXTRACT_PP, I.PP_NEEDS), (I.EXTRACT_CRAMER, I.CRAMER_NEEDS)):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        assert set(needs) <= set(d.columns), f
        assert d["date"].min() >= I.EXTRACT_FROM and d["date"].max() <= I.EXTRACT_TO
    assert I.EXTRACT_FROM == P.FORWARD_FROM and I.EXTRACT_TO == H.TRAIN_CUT


def test_the_workflow_builds_the_inputs_before_the_read():
    wf = yaml.safe_load((ROOT / ".github/workflows/us-tom-model.yml").read_text())
    steps = wf["jobs"]["tom"]["steps"]
    names = [s.get("name", "") for s in steps]
    i = next(k for k, n in enumerate(names) if n.startswith("HRN + Cramer inputs"))
    j = next(k for k, n in enumerate(names) if n.startswith("The Tom model"))
    assert i < j and steps[i].get("continue-on-error") is True
    assert "python -m us.hc_inputs" in steps[i]["run"] and '--env-file "$GITHUB_ENV"' in steps[i]["run"]


def test_days_with_no_cramer_file_give_an_empty_file_read_inputs_takes(tmp_path):
    """24 Dec 2026: the tom-plus fit stopped because no Cramer row was held for its days; none held reads as none."""
    t, rep = I.to_cramer([("nothing", pd.DataFrame())], ["2031-01-01"])
    assert rep["rows_out"] == 0
    t.to_csv(tmp_path / "c.csv", index=False)
    back = pd.read_csv(tmp_path / "c.csv", dtype=str, keep_default_na=False)
    assert back.empty and set(I.CRAMER_NEEDS) <= set(back.columns)

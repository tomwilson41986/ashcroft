"""us/score.py and us/census.py on hand-built tables (test fixtures: no figure here is market data)."""
import bz2
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from us import census, score

ROOT = Path(__file__).resolve().parents[1]


def _targets():
    """Two days. Day one: horses A, B, C. Day two: A and B again with D (a first starter)."""
    rows = [(1, 1, "2025-03-01", "a", 2.0, 1, 100.0), (1, 2, "2025-03-01", "b", 4.0, 0, 50.0),
            (1, 3, "2025-03-01", "c", 4.0, 0, 0.0),
            (2, 1, "2026-03-01", "a", 4.0, 0, 10.0), (2, 2, "2026-03-01", "b", 2.0, 1, 30.0),
            (2, 4, "2026-03-01", "d", 4.0, 0, 0.0)]
    t = pd.DataFrame(rows, columns=["market_id", "selection_id", "meeting_date", "horse_norm", "bsp", "won", "pp_vol"])
    t["horse"], t["off_uk"], t["track"] = t["horse_norm"], t["meeting_date"] + " 20:00", "Fixture Park"
    t["distance_m"], t["race_family"] = 1200.0, "claiming"
    return t


def _oos(p_m0=(0.25, 0.5, 0.25)):
    t = _targets()
    o = t[t["market_id"] == 2][["market_id", "selection_id", "meeting_date", "off_uk", "track", "horse", "bsp", "won"]].copy()
    o["p_norm"] = [0.25, 0.5, 0.25]                # 1/4, 1/2, 1/4: a book of exactly 1
    o["p_m0"] = list(p_m0)
    return o


def test_the_gate_passes_only_on_the_ledgers_figure():
    o = _oos((0.5, 0.25, 0.25))                    # errors log 2, log 2, 0: mean 0.4621
    mae = 2 * np.log(2) / 3
    assert score.gate(o, round(mae, 4))["ok"]
    g = score.gate(o, 0.7235)
    assert not g["ok"] and g["difference"] == pytest.approx(mae - 0.7235, abs=1e-6)
    assert g["rows_scored"] == 3 and g["by_year"][2026]["runners"] == 3 and g["duplicate_market_selection"] == 0
    assert score.EXPECTED_MAE == 0.7235


def test_a_file_off_the_ledgers_figure_stops_the_run_before_any_table(tmp_path):
    o, t = tmp_path / "o.parquet", tmp_path / "t.parquet"
    _oos((0.5, 0.25, 0.25)).to_parquet(o)
    _targets().to_parquet(t)
    rc = score.main(["--oos", str(o), "--targets", str(t), "--out", str(tmp_path / "out")])
    rep = json.loads((tmp_path / "out" / "us_scorecard.json").read_text())
    assert rc == 1 and "scorecard" not in rep and "0.4621, not 0.7235" in rep["stopped"]
    assert not (tmp_path / "out" / "us_scorecard.md").exists()


def test_the_measures_by_hand():
    d, rep = score.prepare(_oos((0.5, 0.25, 0.25)), _targets())
    assert rep == {"scored_rows": 3, "joined_to_targets": 3, "not_in_targets": 0, "field_agrees_with_targets": 3,
                   "runners_with_last": 2, "runners_with_mean3": 2}
    c = score.cell(d)
    L = np.log(2)
    assert c["runners"] == 3 and c["races"] == 1
    assert c["mae_m0"] == pytest.approx(2 * L / 3, abs=1e-4)
    assert c["mae_w_m0"] == pytest.approx(0.25 * L + 0.5 * L, abs=1e-4)            # weights 1/4, 1/2, 1/4
    assert c["kl_m0"] == pytest.approx(0.25 * np.log(0.25 / 0.5) + 0.5 * np.log(0.5 / 0.25), abs=1e-4)
    assert c["bias_m0"] == pytest.approx(0.0, abs=1e-4)                            # +log 2 and -log 2
    assert c["mae_vol_m0"] == pytest.approx((10 * L + 30 * L) / 40, abs=1e-4)      # pp_vol 10, 30, 0
    assert c["mae_uniform"] == pytest.approx((np.log(0.75) * -2 + np.log(1.5)) / 3, abs=1e-4)
    # the last run: A was 1/2 and B 1/4 on day one, D has none and is given 1/3; renormalised over the race
    last = np.array([0.5, 0.25, 1 / 3]) / (0.5 + 0.25 + 1 / 3)
    assert d["p_last"].to_numpy() == pytest.approx(last)
    assert d["p_mean3"].to_numpy() == pytest.approx(last)                          # one earlier run: the same
    assert c["mae_last"] == pytest.approx(np.abs(np.log(last) - np.log([0.25, 0.5, 0.25])).mean(), abs=1e-4)
    assert list(d["band"]) == ["[3.0, 5.0)", "[2.0, 3.0)", "[3.0, 5.0)"] and set(d["field_cell"]) == {"<=6"}
    assert "kl_m0" not in score.cell(d[d["bsp"] > 3], whole_races=False)           # a band cuts races apart


def test_a_bsp_outside_the_bands_is_counted_under_the_band_table():
    """Fixture: the hand-built race with one BSP of 1500, above the last band's edge of 1001."""
    oos = _oos((0.5, 0.25, 0.25))
    oos.loc[oos.index[0], "bsp"] = 1500.0
    d, _ = score.prepare(oos, _targets())
    s = score.scorecard(d)
    assert s["outside_bands"] == {"runners": 1, "bsp_missing": 0, "bsp_min": 1500.0, "bsp_max": 1500.0}
    assert "nan" not in s["by_band"]
    assert sum(c["runners"] for c in s["by_band"].values()) + s["outside_bands"]["runners"] == s["pooled"]["runners"] == 3
    assert score._outside_line(s, 3) == ("Runners in no band row: 1 of 3 scored (BSP outside 1 to 1001: 1500 to 1500; "
                                         "BSP missing on 0).")
    # a stored run from before the count: the line is the difference of the sums, the BSP not held
    old = {"by_band": s["by_band"]}
    assert score._outside_line(old, 3).startswith("Runners in no band row: 1 of 3 scored (their BSP is not held")
    d2, _ = score.prepare(_oos((0.5, 0.25, 0.25)), _targets())
    assert score.scorecard(d2)["outside_bands"]["runners"] == 0


def test_the_bands_are_the_lay_studys_nine():
    from us.lay_study import BANDS
    assert score.BANDS is BANDS and len(BANDS) - 1 == 9


def test_a_row_the_targets_do_not_hold_is_counted_not_dropped():
    t = _targets()
    d, rep = score.prepare(_oos(), t[~((t["market_id"] == 2) & (t["selection_id"] == 4))])
    assert rep["scored_rows"] == 3 and rep["not_in_targets"] == 1 and len(d) == 3


def _frame(n_races=40, field=5):
    """A fixture of whole races: every runner 1/field at the BSP, the model a little off, runner 0 wins."""
    m = np.repeat(np.arange(n_races), field)
    s = np.tile(np.arange(field), n_races)
    d = pd.DataFrame({"market_id": m, "selection_id": s, "won": (s == 0).astype(int), "p_norm": 1.0 / field,
                      "bsp": float(field), "track": "Fixture Park", "meeting_date": "2026-01-01", "pp_vol": 1.0,
                      "year": np.where(m < n_races // 2, 2025, 2026)})
    raw = 1.0 + 0.1 * s
    d["p_m0"] = raw / raw.reshape(n_races, field).sum(1).repeat(field)
    d["p_last"] = d["p_mean3"] = d["p_uniform"] = d["p_norm"]
    return d


def test_reliability_bins_hold_every_runner_once_and_logloss_reads_the_winner():
    d = _frame()
    rel = score.reliability(d)
    assert len(rel) == 10 and sum(b["runners"] for b in rel) == len(d) and sum(b["winners"] for b in rel) == 40
    assert rel[0]["mean_p_m0"] < rel[-1]["mean_p_m0"] and rel[0]["won"] == 1.0     # runner 0 has the lowest chance
    ll = score.winners_logloss(d)
    assert ll["pooled"]["races"] == 40 and ll["pooled"]["bsp"] == pytest.approx(np.log(5), abs=1e-4)
    assert ll["pooled"]["m0"] == pytest.approx(-np.log(1.0 / 6.0), abs=1e-4)       # 1 / (1 + 1.1 + 1.2 + 1.3 + 1.4)
    assert ll["by_year"][2025]["races"] == 20 and ll["races_one_winner_after_first_year"] == 20
    d.loc[1, "won"] = 1                                                            # a dead heat leaves the count
    assert score.winners_logloss(d)["pooled"]["races"] == 39


def test_a_local_run_writes_the_tables_and_nothing_else(tmp_path):
    o, t = tmp_path / "o.parquet", tmp_path / "t.parquet"
    big = pd.concat([_targets().assign(market_id=lambda x, i=i: x["market_id"] + 10 * i,
                                       horse_norm=lambda x, i=i: x["horse_norm"] + str(i)) for i in range(5)])
    oos = big[big["meeting_date"] == "2026-03-01"][["market_id", "selection_id", "meeting_date", "off_uk", "track",
                                                    "horse", "bsp", "won"]].copy()
    oos["p_norm"], oos["p_m0"] = [0.25, 0.5, 0.25] * 5, [0.3, 0.4, 0.3] * 5
    oos.to_parquet(o)
    big.to_parquet(t)
    rc = score.main(["--oos", str(o), "--targets", str(t), "--expect", "0", "--out", str(tmp_path / "out")])
    rep = json.loads((tmp_path / "out" / "us_scorecard.json").read_text())
    md = (tmp_path / "out" / "us_scorecard.md").read_text()
    assert rc == 0 and rep["scorecard"]["pooled"]["runners"] == 15 and rep["join"]["not_in_targets"] == 0
    assert list(rep["scorecard"]["by_band"]) == ["[2.0, 3.0)", "[3.0, 5.0)"]
    assert rep["scorecard"]["by_track"] == {} and rep["scorecard"]["tracks_scored"]["runners_at_smaller_tracks"] == 15
    assert "### By BSP band" in md and "| [2.0, 3.0) | 5 | 5 |" in md and "—" not in md
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["us_scorecard.json", "us_scorecard.md"]


def test_the_scorecard_and_the_census_only_read_the_store():
    for name in ("score.py", "census.py"):
        src = (ROOT / "us" / name).read_text()
        for word in (".put(", "put_parquet", "put_object", "upload_file", "delete_object", "download_file",
                     "betfairlightweight", "place_orders"):
            assert word not in src, (name, word)
    wf = (ROOT / ".github" / "workflows" / "us-score.yml").read_text()
    assert "BETFAIR" not in wf and "us.model" not in wf and "us.bettor" not in wf
    assert "branches: ['claude/us-betfair-model-*']" in wf


# ------------------------------------------------------------------------------------------------------------ census

def _historic():
    rows = []
    for mid, venue, when, country in (("1.100", "Aqueduct", "2025-01-03T18:00:00.000Z", "US"),
                                      ("1.101", "Aqueduct", "2025-01-03T18:30:00.000Z", "US"),
                                      ("1.102", "Gulfstream Park", "2025-02-01T18:00:00.000Z", "US"),
                                      ("1.200", "Ascot", "2025-01-03T14:00:00.000Z", "GB")):
        for sel in (1, 2):
            rows.append({"market_id": mid, "country": country, "venue": venue, "market_time": when,
                         "market_name": "R1 6f Claim", "selection_id": sel, "won": int(sel == 1),
                         "bsp": 3.0 if mid != "1.101" else np.nan, "ltp_first": 3.2, "ltp_t_1440": np.nan,
                         "ltp_t_60": np.nan, "ltp_t_15": 3.1 if sel == 1 else np.nan, "ltp_t_1": 3.0, "ltp_close": 3.0})
    return pd.DataFrame(rows)


def test_us_win_markets_are_counted_by_month():
    h = _historic()
    months = census.by_month(h[h["country"] == "US"], {100, 102})
    assert list(months) == ["2025-01", "2025-02"]
    jan = months["2025-01"]
    assert jan["markets"] == 2 and jan["venues"] == 1 and jan["runners"] == 4 and jan["runners_with_bsp"] == 2
    assert jan["runners_with_ltp_t_15"] == 2 and jan["runners_with_ltp_t_1440"] == 0
    assert jan["markets_in_bsp_targets"] == 1 and jan["markets_named_harness"] == 0
    tot = census.total(months)
    assert tot["markets"] == 3 and tot["runners"] == 6 and "venues" not in tot
    md = census.markdown({"bundle": {"bytes": 10}, "us_win_markets": {"by_month": months, "total": tot}})
    assert "| 2025-01 | 2 | 1 | 4 | 2 | 4 |" in md and "| all | 3 | - | 6 |" in md


def _tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_the_stream_fields_are_read_from_whole_members_only():
    line = {"op": "mcm", "pt": 1, "mc": [{"id": "1.1", "marketDefinition": {"countryCode": "US", "marketType": "WIN",
                                                                            "venue": "Fixture"},
                                          "rc": [{"ltp": 3.0, "id": 7}]}]}
    one = bz2.compress(json.dumps(line).encode())
    raw = _tar({"BASIC/2024/Jan/1/1/1.1.bz2": one, "BASIC/2024/Jan/1/1/1.2.bz2": one})
    rep = census.stream_fields(raw)
    assert rep["files"] == 2 and rep["runner_change_keys"] == {"ltp": 2, "id": 2} and rep["volume_or_book_fields"] == []
    assert rep["definitions_by_country"] == {"US": 2} and rep["market_definition_keys"] == ["countryCode", "marketType", "venue"]
    cut = census.stream_fields(raw[:len(raw) // 2 + 200][:700])        # the bytes end inside the second member
    assert cut["files"] == 1 and cut["last_file"] == "BASIC/2024/Jan/1/1/1.1.bz2"


class _NoS3:
    """A store that holds nothing (and would fail the test on any write: it has no put)."""
    bucket = "fixture"

    class _Client:
        def head_object(self, **kw):
            raise RuntimeError("404 Not Found")

        def get_paginator(self, name):
            class P:
                def paginate(self, **kw):
                    return [{}]
            return P()
    s3 = _Client()

    def where(self, key=""):
        return f"s3://fixture/sources/{key}"

    def get(self, key):
        return None

    def get_parquet(self, key):
        return None


def test_an_empty_store_is_no_data_found_never_a_guess():
    rep = census.census(_NoS3())
    assert rep["bundle"]["bytes"] == "no data found" and rep["us_win_markets"] == "no data found"
    assert rep["hrn_database"]["bytes"] == "no data found" and "stopped" in rep
    assert "no data found" in census.markdown(rep)


# ------------------------------------------------------------------------------ --compare (us-bsp-model-tb-1205)

def _file(p_model: dict, drop=(), track=None):
    """A stored-prices fixture: three races of three runners with BSP chances 1/2, 1/4, 1/4 (a book of exactly 1);
    the first runner wins races 1 and 3, the second wins race 2. ``p_model``: race -> the three model chances."""
    rows = []
    for mk, year in ((1, 2024), (2, 2025), (3, 2025)):
        for sel, (pn, bsp) in enumerate(((0.5, 2.0), (0.25, 4.0), (0.25, 4.0)), start=1):
            if (mk, sel) in drop:
                continue
            rows.append({"market_id": mk, "selection_id": sel, "meeting_date": f"{year}-03-01", "off_uk": "20:00",
                         "track": (track or {}).get(mk, "Fixture Park"), "horse": f"h{sel}", "bsp": bsp,
                         "won": int(sel == (2 if mk == 2 else 1)), "p_norm": pn, "p_m0": p_model[mk][sel - 1]})
    return pd.DataFrame(rows)


FLAT = {m: (1 / 3, 1 / 3, 1 / 3) for m in (1, 2, 3)}
RIGHT = {m: (0.5, 0.25, 0.25) for m in (1, 2, 3)}


def test_compare_keeps_only_whole_races_held_the_same_in_every_file():
    a = _file(FLAT)
    b = _file(RIGHT, drop={(3, 3)})                 # race 3 is short of a runner in the new file
    d, rep = score.common_rows({"stored": a, "new": b})
    assert rep["rows_in_every_file"] == 8 and set(d["market_id"]) == {1, 2} and rep["rows_compared"] == 6
    assert rep["dropped"]["rows in races not held with the same runners in every file"] == 2
    c = _file(RIGHT)
    c.loc[c["market_id"] == 2, "p_norm"] = [0.4, 0.3, 0.3]            # another BSP chance for the same race
    d, rep = score.common_rows({"stored": a, "new": c})
    assert set(d["market_id"]) == {1, 3} and rep["dropped"]["rows in races whose BSP chances differ between files"] == 3


def test_compare_gives_the_paired_figures_and_an_interval_on_the_difference():
    a, b = _file(FLAT), _file(RIGHT)
    rep = score.compare({"stored": a, "new": b})
    p = rep["paired"]["new_minus_stored"]
    e_fav, e_out = np.log(0.5) - np.log(1 / 3), np.log(1 / 3) - np.log(0.25)
    mae_w = 0.5 * e_fav + 2 * 0.25 * e_out
    assert p["mae_w"]["stored"] == pytest.approx(mae_w, abs=1e-6) and p["mae_w"]["new"] == 0.0
    assert p["mae_w"]["difference"] == pytest.approx(-mae_w, abs=1e-6)
    assert p["mae"]["stored"] == pytest.approx((e_fav + 2 * e_out) / 3, abs=1e-6)
    # every race has the same errors, so every bootstrap draw gives the same difference: the interval is the point
    assert p["mae_w"]["ci90"] == [pytest.approx(-mae_w, abs=1e-6)] * 2
    assert p["mae_w"]["interval_excludes_zero"] and p["mae_w"]["in_favour_of"] == "new"
    # winners: races 1 and 3 the favourite (1/2), race 2 the second runner (1/4)
    ll_new = -(2 * np.log(0.5) + np.log(0.25)) / 3
    assert p["winners_logloss"]["new"] == pytest.approx(ll_new, abs=1e-6)
    assert p["winners_logloss"]["stored"] == pytest.approx(np.log(3), abs=1e-6)
    assert p["races"] == 3 and p["runners"] == 9 and p["races_one_winner"] == 3
    assert p["races_in_the_blend"] == 2                               # 2025's two races; 2024 is the first year
    assert rep["by_band"]["[2.0, 3.0)"]["mae_w_new"] == 0.0 and rep["by_band"]["[2.0, 3.0)"]["runners"] == 3
    assert rep["by_year"][2025]["races"] == 2
    assert "new against stored" in score.compare_markdown(rep, ["stored", "new"])


def test_compare_with_a_control_reports_three_pairs_and_names_what_the_baseline_loses():
    a = _file(FLAT, track={1: "Fixture Park", 2: "Meadow (Harness)", 3: "Fixp"})
    ctl = _file(FLAT, track={1: "Fixture Park", 2: "Meadow (Harness)", 3: "Fixp"})
    b = _file(RIGHT, track={1: "Fixture Park", 3: "Fixture Park"})
    b = b[b["market_id"] != 2]                                        # the new run dropped the harness race
    rep = score.compare({"stored": a, "control": ctl, "new": b})
    assert set(rep["paired"]) == {"control_minus_stored", "new_minus_stored", "new_minus_control"}
    assert rep["paired"]["control_minus_stored"]["mae_w"]["difference"] == 0.0
    assert not rep["paired"]["control_minus_stored"]["mae_w"]["interval_excludes_zero"]
    left = rep["baseline_rows_left_out"]
    assert left["rows"] == 3 and list(left["by_reason"]) == ["harness: the track name carries (Harness)"]
    assert rep["rows_compared"] == 6 and rep["tracks_compared"] == {"names": 1, "baseline_spellings": 2}


def test_the_blend_fit_is_au_models_own():
    """us.score._fit_blend_fast against au.model._fit_blend on the same made-up races: the same weights."""
    import au.model as aum
    rng = np.random.default_rng(3)
    rows = []
    for mk in range(400):
        p = rng.dirichlet(np.ones(6) * 2)
        q = np.clip(p * np.exp(rng.normal(0, 0.4, 6)), 1e-4, None)
        w = rng.choice(6, p=p)
        rows += [(mk, i, p[i], q[i] / q.sum(), int(i == w)) for i in range(6)]
    df = pd.DataFrame(rows, columns=["market_id", "selection_id", "p_norm", "p_model", "won"])
    a0, b0 = aum._fit_blend(df)
    a1, b1 = score._fit_blend_fast(np.log(df["p_norm"].to_numpy()), np.log(df["p_model"].to_numpy()),
                                   df["market_id"].to_numpy(), (df["won"] == 1).to_numpy())
    assert a1 == pytest.approx(a0, abs=1e-3) and b1 == pytest.approx(b0, abs=1e-3)


def test_compare_stops_when_the_baseline_is_not_the_ledgers_file(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    _file(FLAT).to_parquet(a)
    _file(RIGHT).to_parquet(b)
    assert score.main(["--compare", "--oos", str(a), "--new", str(b), "--out", str(tmp_path / "o")]) == 1
    rep = json.loads((tmp_path / "o" / "us_compare.json").read_text())
    assert "stopped" in rep and "compare" not in rep
    assert score.main(["--compare", "--oos", str(a), "--new", str(b), "--expect", "0", "--out", str(tmp_path / "o")]) == 0
    rep = json.loads((tmp_path / "o" / "us_compare.json").read_text())
    assert rep["compare"]["paired"]["new_minus_stored"]["mae_w"]["in_favour_of"] == "new"
    assert (tmp_path / "o" / "us_compare.md").exists()


def test_the_score_workflow_compares_only_when_a_dispatch_asks():
    import yaml
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "us-score.yml").read_text())
    steps = {s.get("name", ""): s for s in wf["jobs"]["score"]["steps"]}
    ins = wf[True]["workflow_dispatch"]["inputs"]
    assert ins["compare_new"]["default"] == "" and ins["compare_control"]["default"] == ""
    cmp_step = next(s for n, s in steps.items() if n.startswith("Compare"))
    assert cmp_step["if"] == "github.event_name == 'workflow_dispatch' && inputs.compare_new != ''"
    card = next(s for n, s in steps.items() if n.startswith("Scorecard"))
    assert card["if"] == "github.event_name != 'workflow_dispatch' || inputs.compare_new == ''"
    assert "python -m us.score --out out/" in card["run"]             # a push still runs the scorecard as it did

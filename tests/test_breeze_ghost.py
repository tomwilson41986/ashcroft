"""breeze_ghost: the official-times core and the reconciliation the overlay is held to.

Official figures below are the Tattersalls Craven 2026 MAIN / RAW(1) values for lots 147 and 177
(breeze_ghost/data/craven2026_lots_147_177.csv, from Google Sheet 1cxyYn67qlABoUBH6Nvm8FmTynpjGYb6e96SfpkqGbwo).
"""
import copy
import json
from pathlib import Path

import pytest

from breeze_ghost import config as C
from breeze_ghost import pairs, reconcile, sheet, timeline
from breeze_ghost.official import ClipSync, Splits, gap_seconds, official_gaps

ROOT = Path(__file__).resolve().parent.parent / "breeze_ghost"
CFG = ROOT / "configs" / "craven2026_147_v_177.yaml"


@pytest.fixture(scope="module")
def cmp():
    return C.load(CFG)


def test_splits_add_up_to_the_published_times():
    recs = sheet.load(ROOT / "data" / "craven2026_lots_147_177.csv")
    assert set(recs) == {"147", "177"}
    for r in recs.values():
        assert sheet.cross_check(r) == []


def test_cross_check_catches_a_wrong_section():
    r = dict(sheet.load(ROOT / "data" / "craven2026_lots_147_177.csv")["147"])
    r["sec2"] = "9.93"
    assert any("1F" in e for e in sheet.cross_check(r))


def test_official_gaps_match_the_main_tab(cmp):
    gaps = {p: round(g, 3) for p, _, g in official_gaps(cmp.base.splits, cmp.ghost.splits)}
    # MAIN: 1F 10.44 v 10.13, cum. 2F 21.01 v 20.87, OT 25.16 v 25.18
    assert gaps["1F"] == -0.31 and gaps["line"] == -0.14 and gaps["GO"] == 0.02 and gaps["start"] == 0.0


def test_distance_and_time_are_inverse(cmp):
    sp = cmp.base.splits
    for d in (0, 5, 202.9, 300, 408.3, 481.8):
        assert sp.dist(sp.time_at(d)) == pytest.approx(d, abs=1e-9)


def test_clip_sync_round_trip_and_start_frame(cmp):
    s = cmp.base.sync
    assert s.frame_of(s.tau(321.5)) == pytest.approx(321.5)
    # line crossing at 544.26 with a 21.01 s cumulative split puts the timed start at frame 19.01
    assert s.frame_of(0.0) == pytest.approx(544.26 - 21.01 * 25)


def test_reconcile_passes_on_the_config(cmp):
    lines, fails = reconcile.reconcile(cmp)
    assert fails == [], fails
    assert sum(" 1F " in l or l.startswith("1F ") for l in lines) == 1


def test_reconcile_fails_when_the_drawn_gap_drifts(cmp):
    rows = timeline.build(cmp)
    bad = copy.deepcopy(rows)
    line_frame = round(cmp.base.sync.frame)
    for r in bad:
        if abs(r["frame"] - line_frame) <= 3:
            r["gap_s"] += 0.05
    _, fails = reconcile.reconcile(cmp, rows, overlay=bad)
    assert any(f.startswith("line: overlay") for f in fails)


def test_reconcile_fails_when_no_timing_point_is_rendered(cmp):
    rows = [r for r in timeline.build(cmp) if 400 <= r["frame"] <= 410]
    _, fails = reconcile.reconcile(cmp, rows)
    assert "no timing point falls inside the rendered frames" in fails


def test_timeline_marks_untimed_frames(cmp):
    rows = timeline.build(cmp)
    first_timed = next(r for r in rows if r["timed"])
    assert first_timed["tau"] >= 0 and rows[0]["timed"] == 0
    assert all(r["timed"] == 0 for r in rows if r["tau"] > 25.16)


def test_pairs_are_at_the_same_official_distance(cmp):
    b, g = cmp.base, cmp.ghost
    for p in pairs.build(cmp, 400, 560, 20):
        db = b.splits.dist(b.sync.tau(p["a"]))
        dg = g.splits.dist(g.sync.tau(p["b_exact"]))
        assert db == pytest.approx(dg, abs=0.01)


def test_the_colab_notebook_pairs_match_the_pipeline(cmp):
    # the notebook (16-17 Dec) predates the ghost's line-of-sight parallax correction, so it matches the measured
    # sync frame: rebuild the comparison with that correction taken back out
    import dataclasses
    import yaml
    raw = yaml.safe_load((ROOT / "configs" / "craven2026_147_v_177.yaml").read_text())
    par = float(raw["ghost"]["sync"].get("parallax_frames", 0.0))
    g = cmp.ghost
    measured = dataclasses.replace(g, sync=ClipSync(g.splits, g.sync.point, g.sync.frame - par, g.sync.fps))
    cmp0 = dataclasses.replace(cmp, ghost=measured)
    nb = json.loads((ROOT / "colab" / "dense_matching_A400_A560.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    start = src.index("PAIRS = ") + len("PAIRS = ")
    embedded = json.loads(json.loads(src[start:src.index("\n", start)]))
    assert embedded == pairs.build(cmp0, 400, 560, 2)


def test_ghost_sync_parallax_is_applied(cmp):
    assert cmp.ghost.sync.frame == pytest.approx(538.66 + 3.925)
    assert cmp.base.sync.frame == pytest.approx(544.26)


def test_splits_reject_bad_input():
    with pytest.raises(ValueError):
        Splits("1", "x", (10.0, 20.0), (1.0,), ("a", "b", "c"))
    with pytest.raises(ValueError):
        Splits("1", "x", (10.0,), (0.0,), ("a", "b"))


def test_sheet_extract_reads_the_workbook_layout(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    raw = wb.create_sheet("RAW(1)")
    raw.append([None])
    raw.append(["OT RANK", "LOT", None, "SP START", "SEC1", "SEC2", "RANK", "SEC3", "SEC4", "RANK", "SEC5", "RANK", "OT"])
    raw.append([1, 147, "x", 0, 0.61, 9.83, 0, 0.5, 10.07, 0, 4.15, 0, 25.16])
    calc = wb.create_sheet("RAW(2 CALC)")
    calc.append(["OT", None, None, None, 10.0, 192.9, None, 10.0, 195.4, None, 73.5, None, 481.8])
    calc.append(["OT RANK", "LOT", None, "SP START", "SEC1", "SEC2", "RANK", "SEC3", "SEC4", "RANK", "SEC5", "RANK", "OT"])
    main = wb.create_sheet("MAIN")
    main.append(["SEQ", "LOT", "OT", "RANK", "DIFF M", "1F", "RANK", "DIFF M", "2F", "RANK", "DIFF M", "GO"])
    main.append([1, 147, 25.16, 2, 0, 10.44, 0, 0, 10.57, 0, 0, 4.15])
    p = tmp_path / "wb.xlsx"
    wb.save(p)
    (rec,) = sheet.extract(p, ["147"], "test")
    assert (rec["sec1"], rec["sec5"], rec["main_2f"], rec["d4"]) == (0.61, 4.15, 10.57, 195.4)
    assert sheet.cross_check(rec) == []
    with pytest.raises(KeyError, match="no data found"):
        sheet.extract(p, ["999"], "test")


def test_ghost_gap_sign_convention():
    fast = Splits("f", "fast", (100.0,), (5.0,), ("s", "e"))
    slow = Splits("s", "slow", (100.0,), (6.0,), ("s", "e"))
    assert gap_seconds(fast, slow, 5.0) == pytest.approx(1.0)      # slow ghost is behind: positive
    assert ClipSync(fast, "e", 100.0, 25).tau(100.0) == 5.0


def test_hud_top_band_never_overlaps():
    """QA vast1: the gap figure ran under the broadcaster crest and 'ghost' ran into the clock. The band is laid out
    from measured text; with wide fallback fonts the legends stack. Checked for both font sets."""
    import pytest
    from types import SimpleNamespace as N
    pytest.importorskip("PIL"); pytest.importorskip("cv2")   # render deps: not in the CI image, run on the GPU hosts
    from PIL import Image, ImageDraw
    from breeze_ghost import gpu_render as R
    W = 1920
    sp = N(total_time=25.16, points=["start", "1F", "line", "GO"], t_knots=[0, 10.44, 21.01, 25.16])
    cmp = N(title="Tattersalls Craven Breeze Up 2026",
            base=N(name="Senorita Bonita", label="Lot 147 - Starspangledbanner", splits=sp),
            ghost=N(name="Libertango", label="Lot 177 - No Nay Never", splits=sp))
    d = ImageDraw.Draw(Image.new("RGBA", (W, 1080)))
    right = int(0.88 * W) - 16
    for pref in (True, False):
        fn = (lambda names, size: R._font(names if pref else names[1:], size))
        fonts = (fn(["CrimsonText-Bold.ttf", "DejaVuSerif-Bold.ttf"], 46), fn(["CrimsonText-Bold.ttf", "DejaVuSerif-Bold.ttf"], 28),
                 fn(["Inter-SemiBold.otf", "DejaVuSans-Bold.ttf"], 15), fn(["Inter-Medium.otf", "DejaVuSans.ttf"], 20),
                 fn(["Inter-Bold.otf", "DejaVuSans-Bold.ttf"], 40))
        for stats in (None, ["31.2 strides  -  2.78/s  -  7.04 m*"] * 2):
            L = R.panel_layout(d, W, cmp, fonts, right, stats)
            assert L["ok"], L
        assert L["gap"] + d.textlength("0.00s behind", font=fonts[4]) <= right + 0.5


def test_strides_reproduce_the_section_table():
    """Lot 147 hand marks give the section table of thread 'Build Craven breeze track homography'
    (per_section_strides_both_corrected.csv): 27.19 / 28.03 / 10.57 strides, 6.81 / 7.04 / 6.67 m at x0.960."""
    from breeze_ghost import config, strides as S
    here = Path(__file__).resolve().parents[1] / "breeze_ghost"
    c = config.load(here / "configs" / "craven2026_147_v_177.yaml")
    st = S.Strides(S.read_marks(here / "data" / "strides" / "lot147_manual_marks.csv"), 25)
    got = [(round(n, 2), round(m, 2)) for _, _, n, m in S.sections(c.base.splits, c.base.sync, st, 0.96)]
    assert got == [(27.19, 6.81), (28.03, 7.04), (10.57, 6.67)]
    assert abs(st.rate(st.marks[3], 3) - 3 * 25 / (st.marks[3] - st.marks[0])) < 1e-9
    assert st.rate(st.marks[2], 3) != st.rate(st.marks[2], 3)   # NaN: fewer than 4 marks so far


def test_fixed_tags_same_place_and_clear_of_header():
    pytest.importorskip("PIL")
    pytest.importorskip("cv2")
    from PIL import Image, ImageDraw
    from breeze_ghost import gpu_render as R
    d = ImageDraw.Draw(Image.new("RGBA", (1920, 1080)))
    f = R._font(["DejaVuSans-Bold.ttf"], 30)
    a = R.fixed_tags(d, ("A", "a"), ("B", "b"), 400, f, f)
    b = R.fixed_tags(d, ("A", "a"), ("B", "out of shot"), 400, f, f, edge="left")
    assert a == b
    (x0, y0, x1, y1), (u0, v0, u1, v1) = a
    assert y0 > 132 and v0 > y1   # under the header band, stacked, not overlapping

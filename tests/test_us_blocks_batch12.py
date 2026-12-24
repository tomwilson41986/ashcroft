"""Batch 1 and 2 of the US model (reports/us_model_batch12_1208.md): every registered block's scramble leak check in
one test, the registry, the export a registered read names, and us-starters.yml building every block.

Every frame here is a hand-built FIXTURE from the block tests (labelled there), never market data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from us import feature_cache as FC
from us import starters as S

ROOT = Path(__file__).resolve().parents[1]
BATCH = ["usdata", "form", "connections", "intent", "class", "speed", "pedigree", "fresh_post"]
DAYS = ["2016-03-02", "2016-03-03"]


def _usdata():
    from tests.test_us_starters import SLUG, TRACK, drf, hrn, targets, usdata
    s, _ = S.build(targets(), hrn(), usdata(), drf(), track_map={TRACK.lower(): SLUG}, code_map={TRACK: "FXD"},
                   canon={}, bands=[])
    return s, {"usdata": usdata()}


def _form():
    from tests.test_us_block_form import bf_targets, bf_usdata
    s, _ = S.build(bf_targets(), None, bf_usdata(), None, canon={}, bands=[])
    return s, {"usdata": bf_usdata()}


def _connections():
    from tests.test_us_block_connections import starters, usdata
    return starters(), {"usdata": usdata()}


def _intent():
    from tests.test_us_intent_block import hrn_history_fixture, starters_fixture, usdata_fixture
    return starters_fixture(), {"usdata": usdata_fixture(), "hrn_history": hrn_history_fixture()}


def _class():
    from tests.test_us_block_class import sources, usdata_fx
    from tests.test_us_starters import SLUG, TRACK, drf, hrn, targets
    s, _ = S.build(targets(), hrn(), usdata_fx(), drf(), track_map={TRACK.lower(): SLUG}, code_map={TRACK: "FXD"},
                   canon={}, bands=[])
    return s, sources()


def _speed():
    from tests.test_us_block_speed import sources_fixture, starters_fixture
    return starters_fixture(), sources_fixture()


def _pedigree():
    from tests.test_us_block_pedigree import ped_usdata
    from tests.test_us_starters import SLUG, TRACK, drf, hrn, targets
    s, _ = S.build(targets(), hrn(), ped_usdata(), drf(), track_map={TRACK.lower(): SLUG}, code_map={TRACK: "FXD"},
                   canon={}, bands=[])
    return s, {"usdata": ped_usdata()}


def _fresh_post():
    from tests.test_us_block_fresh_post import drf_fixture, pb_fixture, starters_fixture, usdata_fixture
    return starters_fixture(), {"usdata": usdata_fixture(), "drf": drf_fixture(), "hrn_post_bias": pb_fixture()}


FIXTURES = {"usdata": _usdata, "form": _form, "connections": _connections, "intent": _intent, "class": _class,
            "speed": _speed, "pedigree": _pedigree, "fresh_post": _fresh_post}


def test_the_registry_holds_usdata_and_every_merged_block():
    # the 24 Dec 2026 blocks came after batches 1 and 2: registered, not in their export (test_us_block_v2.py)
    assert list(FC.BLOCKS) == BATCH + ["rating", "card", "people"]
    prefixes = set()
    for name in BATCH:
        mod = FC.load_block(name)
        FC.validate_block(mod)
        assert mod.PREFIX not in prefixes
        prefixes.add(mod.PREFIX)
        assert set(mod.SOURCES) <= set(FC.SOURCES)


def test_every_block_passes_its_leak_check():
    """One test, every block: the day's features do not move when the day's results, later starters and every
    source row dated on or after the day are scrambled; and the check is not vacuous (later rows move)."""
    reps = {}
    for name in BATCH:
        st, src = FIXTURES[name]()
        mod = FC.load_block(name)
        assert set(src) == set(mod.SOURCES), name
        reps[name] = FC.leak_check(name, st, DAYS, FC.make_ctx(st, src))
    failed = {n: r for n, r in reps.items() if not r["pass"]}
    assert not failed, failed
    for name, r in reps.items():
        assert all(r[d]["moved_on_day"] == 0 and r[d]["starter_rows_on_day"] > 0 for d in DAYS), name
        assert any(r[d]["moved_after"] > 0 for d in DAYS), name


def test_export_writes_each_block_at_a_fixed_path(tmp_path):
    from sources.common import Store
    st, src = _pedigree()
    st = st.assign(bsp=st["bsp"].fillna(5.0)) if "bsp" in st else st
    store = Store(root=str(tmp_path))
    m, rep = FC.build_matrix(st, ["usdata", "pedigree"], src, store)
    out = FC.export_blocks(store, "us/blocks/fixture_batch", m, rep, True)
    assert set(out["blocks"]) == {"usdata", "pedigree"}
    for name, b in out["blocks"].items():
        assert b["path"] == f"s3:us/blocks/fixture_batch/{name}.parquet"
        got = pd.read_parquet(tmp_path / "us/blocks/fixture_batch" / f"{name}.parquet")
        assert list(got.columns) == FC.KEYS + list(FC.load_block(name).COLUMNS)
        assert len(got) == len(m) and not got.duplicated(FC.KEYS).any()
    man = json.loads((tmp_path / "us/blocks/fixture_batch/manifest.json").read_text())
    assert man["blocks"]["pedigree"]["cache_key"] == rep["parts"]["pedigree"]["key"]


def test_export_is_refused_after_a_failed_check(tmp_path):
    from sources.common import Store
    with pytest.raises(SystemExit):
        FC.export_blocks(Store(root=str(tmp_path)), "us/blocks/x", pd.DataFrame(), {"block_columns": {}}, False)


def test_the_starters_workflow_builds_every_block_with_its_sources():
    wf = yaml.safe_load((ROOT / ".github/workflows/us-starters.yml").read_text())
    on = wf.get("on", wf.get(True))
    default = on["workflow_dispatch"]["inputs"]["blocks"]["default"]
    assert default.split(",") == BATCH
    run = "\n".join(s.get("run", "") for s in wf["jobs"]["spine"]["steps"])
    need = {x for n in BATCH for x in FC.load_block(n).SOURCES}
    for x in need:
        assert f"--source {x}=" in run, x
    for n in BATCH:                     # a block with a source beyond usdata switches that source on by its name
        if set(FC.load_block(n).SOURCES) - {"usdata"}:
            assert f",{n}," in run, n
    assert '--export "$EXPORT"' in run

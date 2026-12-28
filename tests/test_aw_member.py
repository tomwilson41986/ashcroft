"""The all-weather correction (model/aw_member.py; ledger serve-aw-member-1207): off unless named, all-weather rows
only, every price unchanged on any failure, and a non-runner update applies the factor again. The frames here are
made up to exercise the code paths; nothing is fitted or scored on them."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model import aw_member

META = "data/models/aw_member/aw_member_meta.json"


def _frame():
    rows = []
    horses = [f"Horse {i}" for i in range(8)]
    days = pd.date_range("2025-10-01", periods=6, freq="14D")
    for d_i, day in enumerate(days):
        for track, surface, rtype in (("Kempton (AW)", "Polytrack", "Flat"), ("Doncaster", "Turf", "Flat")):
            for j, h in enumerate(horses[:6] if track.startswith("K") else horses[2:]):
                rows.append({"race_date": day, "race_time": "2:10" if track.startswith("K") else "3:15",
                             "track": track, "horse_name": h, "trainer": f"T{j % 3}", "jockey_name": f"J{j % 4}",
                             "race_type": rtype, "race_name": "Handicap", "race_class": "Class 5",
                             "surface_type": surface, "number_of_runners": 6, "placing_numerical": (j + d_i) % 6 + 1,
                             "total_dst_bt": str(j), "dist_furlongs": 8.0, "comment": "led, kept on" if j == 0
                             else "held up in rear", "stall": j + 1, "official_rating": 60 + j, "bfsp": 3.0 + j,
                             "headgear": "", "horse_sex": "g", "jockeys_claim": 0, "career_runs": d_i})
    hist = pd.DataFrame(rows)
    card_day = pd.Timestamp("2026-01-20")
    card = hist[hist["race_date"] == days[-1]].copy()
    card["race_date"] = card_day
    for c in ("placing_numerical", "total_dst_bt", "comment", "bfsp"):
        card[c] = np.nan
    frame = pd.concat([hist, card], ignore_index=True)
    mask = (frame["race_date"] == card_day).to_numpy()
    return frame, mask


def _priced(frame, mask):
    t = frame[mask].copy()
    t["predicted_bfsp"] = 4.0 + np.arange(len(t))
    t["predicted_win_prob_norm"] = 1.0 / t["predicted_bfsp"]
    return t


def test_off_unless_named(monkeypatch):
    monkeypatch.delenv(aw_member.AW_MEMBER_ENV, raising=False)
    frame, mask = _frame()
    assert aw_member.prepare(frame, mask) is None
    t = _priced(frame, mask)
    pd.testing.assert_frame_equal(aw_member.maybe_apply(t, None), t)


def test_all_weather_rows_only():
    frame, mask = _frame()
    prep = aw_member.prepare(frame, mask, meta_path=META, db=None)
    assert prep is not None
    t = _priced(frame, mask)
    out = aw_member.maybe_apply(t, prep)
    aw = out["track"].str.startswith("Kempton").to_numpy()
    assert np.isfinite(out["aw_factor"]).all()
    assert (out.loc[~aw, "aw_factor"] == 1.0).all()
    assert (out.loc[aw, "aw_factor"] != 1.0).all()
    np.testing.assert_allclose(out["predicted_bfsp"], out["predicted_bfsp_pre_aw"] * out["aw_factor"])
    np.testing.assert_allclose(out.loc[~aw, "predicted_bfsp"], t.loc[~aw, "predicted_bfsp"])
    # the factor carries the level (+0.0759 in log) and the member's correction, within sane bounds
    assert (out.loc[aw, "aw_factor"].between(0.5, 2.0)).all()


def test_failure_leaves_prices(tmp_path):
    frame, mask = _frame()
    bad = tmp_path / "meta.json"
    bad.write_text("{not json")
    assert aw_member.prepare(frame, mask, meta_path=str(bad), db=None) is None
    t = _priced(frame, mask)
    booster, meta = aw_member.load(META)
    broken = (booster, {**meta, "numeric": meta["numeric"] + ["no_such_input"]}, pd.DataFrame({"x": [1]}), META)
    pd.testing.assert_frame_equal(aw_member.maybe_apply(t, broken), t)


def test_non_runner_update_applies_the_factor_again():
    from predict_bfsp_today import without_non_runners
    frame, mask = _frame()
    out = aw_member.maybe_apply(_priced(frame, mask), aw_member.prepare(frame, mask, meta_path=META, db=None))
    out["race_date"] = "2026-01-20"
    card = out[["race_date", "race_time", "track", "horse_name", "jockey_name"]].copy()
    gone = out["track"].str.startswith("Kempton") & (out["horse_name"] == "Horse 0")
    new, nr, _ = without_non_runners(out, card[~gone.to_numpy()])
    assert len(nr) == 1
    k = new[new["track"].str.startswith("Kempton")]
    np.testing.assert_allclose(k["predicted_bfsp"], k["predicted_bfsp_pre_aw"] * k["aw_factor"])
    np.testing.assert_allclose((1.0 / k["predicted_bfsp_pre_aw"]).sum(), 1.0)

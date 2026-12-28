"""research/greyhound/sp_lay_calibration.py: the live lays and the residual against the result."""

from datetime import date

import numpy as np
import pandas as pd

from research.greyhound import sp_lay_calibration as cal

CUTS = {"lay_bottom10": -0.04, "lay_bottom5": -0.05, "lay_bottom2": -0.07}


def _close(market="1.1", bsp=(2.0, 4.0, 8.0, 8.0), winner=0):
    return pd.DataFrame({"market_id": market, "selection_id": [11, 12, 13, 14], "bsp": list(bsp),
                         "won": [int(i == winner) for i in range(4)]})


def _served(market="1.1", race="r1", s=(0.1, 0.0, -0.05, -0.05)):
    return pd.DataFrame({"race_id": race, "market_id": market, "selection_id": [11, 12, 13, 14], "trap": [1, 2, 3, 4],
                         "s": list(s)})


def test_a_over_e_counts_winners_against_the_chances_given():
    r = cal.ae(["d1", "d1", "d2", "d2"], [1, 0, 0, 0], [0.5, 0.25, 0.25, 0.5])
    assert r["n"] == 4 and r["A"] == 1 and r["E"] == 1.5 and np.isclose(r["ae"], 1 / 1.5, atol=1e-4)
    assert r["z"] < 0 and r["days"] == 2


def test_a_lay_risking_one_loses_one_or_wins_the_stake():
    assert np.allclose(cal.lay_gross([3.0, 5.0], [1, 0]), [-1.0, 0.25])


def test_only_matched_lays_join_and_a_lay_with_no_book_is_counted():
    led = pd.DataFrame({"action": ["lay", "lay", "lay", "skip", "lay"], "status": ["PENDING", "PENDING", "FAILURE", "", "PENDING"],
                        "kind": ["win", "place", "win", "win", ""], "market_id": ["1.1", "1.2", "1.1", "1.1", "1.1"],
                        "selection_id": [13.0, 13.0, 14.0, 12.0, 99.0], "s": [-0.05, -0.05, -0.06, -0.08, -0.09]})
    close = pd.concat([_close(), _close("1.2", bsp=(1.2, 1.5, 2.5, 3.0), winner=2)])
    f, c = cal.live_frame(led, close, "2026-12-01")
    assert c == {"lays": 3, "no_book": 1}                           # the FAILURE and the skip never count
    assert sorted(f.kind) == ["place", "win"]
    assert f.set_index("kind").loc["place", "won"] == 1 and f.set_index("kind").loc["win", "won"] == 0


def test_the_paper_place_rows_are_read_apart_from_the_live_lays():
    led = pd.DataFrame({"action": ["lay", "paper_place", "paper_place"], "status": ["PENDING", "PAPER", "PAPER"],
                        "kind": ["win", "place", "place"], "market_id": ["1.1", "1.2", "1.2"],
                        "selection_id": [13.0, 13.0, 99.0], "s": [-0.05, -0.05, -0.06]})
    close = pd.concat([_close(), _close("1.2", bsp=(1.2, 1.5, 2.5, 3.0), winner=2)])
    live, c = cal.live_frame(led, close, "2026-12-21")
    assert c == {"lays": 1, "no_book": 0} and live.kind.tolist() == ["win"]
    paper, pc = cal.live_frame(led, close, "2026-12-21", action="paper_place", status="PAPER")
    assert pc == {"lays": 2, "no_book": 1} and paper.kind.tolist() == ["place"] and paper.won.tolist() == [1]
    assert cal.live_read(paper, None)["place"]["all"]["n"] == 1


def test_the_model_is_the_sp_when_the_residual_is_flat_and_moves_with_it_otherwise():
    flat, _ = cal.model_frame(_served(s=(0, 0, 0, 0)), _close(), "d")
    assert np.allclose(flat.p, flat.q) and np.isclose(flat.p.sum(), 1.0)
    assert np.isclose(cal.race_gain(flat).gain.iloc[0], 0.0)
    tilt, _ = cal.model_frame(_served(s=(0.3, 0, 0, 0)), _close(winner=0), "d")
    assert tilt.q.iloc[0] > tilt.p.iloc[0] and cal.race_gain(tilt).gain.iloc[0] > 0
    wrong, _ = cal.model_frame(_served(s=(0.3, 0, 0, 0)), _close(winner=1), "d")
    assert cal.race_gain(wrong).gain.iloc[0] < 0


def test_a_race_not_wholly_priced_or_without_one_winner_is_left_out():
    close = _close(bsp=(2.0, 4.0, 8.0, np.nan))
    f, c = cal.model_frame(_served(), close, "d")
    assert len(f) == 0 and c == {"races_served": 1, "races_scored": 0}
    two = _close().assign(won=[1, 1, 0, 0])
    f, c = cal.model_frame(_served(), two, "d")
    assert len(f) == 0


def test_the_tiers_follow_the_frozen_cuts():
    t = cal.tier(pd.Series([-0.08, -0.06, -0.045, 0.0]), CUTS)
    assert list(t[:3]) == ["bottom2", "2-5", "5-10"] and pd.isna(t.iloc[3])


def test_a_run_reads_the_stores_files_and_pairs_the_two_models():
    rng = np.random.default_rng(0)
    files = {}
    closes = {}
    for k, d in enumerate(("2026-12-01", "2026-12-02")):
        rows, served, ch = [], [], []
        for r in range(40):
            m = f"1.{k}{r:03d}"
            bsp = rng.uniform(1.5, 12, 4)
            w = int(rng.integers(0, 4))
            closes.setdefault(d, []).append(pd.DataFrame({"market_id": m, "selection_id": [1, 2, 3, 4], "bsp": bsp,
                                                           "won": [int(i == w) for i in range(4)]}))
            s = rng.normal(0, 0.05, 4)
            served.append(pd.DataFrame({"race_id": f"{d}-{r}", "market_id": m, "selection_id": [1, 2, 3, 4],
                                        "trap": [1, 2, 3, 4], "s": s - s.mean()}))
            ch.append(served[-1].assign(s=served[-1].s * 0.5))
            rows.append({"action": "lay", "status": "PENDING", "kind": "win", "market_id": m,
                         "selection_id": int(np.argmin(s)) + 1, "s": float(s.min() - s.mean())})
        files[f"{cal.SERVED}/{d}.csv"] = pd.concat(served).to_csv(index=False).encode()
        files[f"{cal.CH_SERVED}/{d}.csv"] = pd.concat(ch).to_csv(index=False).encode()
        files[f"{cal.LAY_PREFIX}/{d}/ledger.csv"] = pd.DataFrame(rows).to_csv(index=False).encode()
    files[cal.META_KEY] = ('{"cuts": {"lay_bottom10": -0.04, "lay_bottom5": -0.05, "lay_bottom2": -0.07}}').encode()

    class Store:
        def get(self, key):
            return files.get(key)

    res = cal.run(Store(), date(2026, 12, 1), date(2026, 12, 3),
                  closing=lambda d, s3=None: pd.concat(closes[f"{d}"]) if f"{d}" in closes else pd.DataFrame())
    assert res["live"]["win"]["all"]["n"] == 80 and len(res["live"]["win"]["by_day"]) == 2
    assert res["frozen"]["gain"]["races"] == 80 and len(res["frozen"]["deciles"]) == 10
    assert res["paired"]["difference"]["races"] == 80
    assert res["days"][-1]["note"].startswith("no data found")
    md = cal.markdown(res)
    assert "Live win lays" in md and "Live place lays**: no data found" in md and "Frozen against challenger" in md


def test_a_monthly_day_is_tiered_by_its_own_pins_cuts():
    close = _close(bsp=(2.0, 4.0, 8.0, 8.0), winner=0)
    led = pd.DataFrame({"action": "lay", "status": "PENDING", "kind": "win", "market_id": "1.1",
                        "selection_id": [13.0, 14.0], "s": [-0.045, -0.065], "model": "monthly 2026-12"})
    files = {f"{cal.LAY_PREFIX}/2026-12-08/ledger.csv": led.to_csv(index=False).encode(),
             f"{cal.CH_SERVED}/2026-12-08.json": b'{"cuts": {"lay_bottom10": -0.06, "lay_bottom5": -0.07, "lay_bottom2": -0.09}}',
             cal.META_KEY: b'{"cuts": {"lay_bottom10": -0.04, "lay_bottom5": -0.05, "lay_bottom2": -0.07}}'}

    class Store:
        def get(self, key):
            return files.get(key)

    res = cal.run(Store(), date(2026, 12, 8), date(2026, 12, 8), closing=lambda d, s3=None: close)
    tiers = {r["tier"]: r["n"] for r in res["live"]["win"]["by_tier"]}
    assert tiers == {"5-10": 1}                     # -0.065 under the pin's -0.06 only; -0.045 above it (frozen: 2-5 and 5-10)

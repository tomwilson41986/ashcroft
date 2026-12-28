"""research/lab/blend_sum.py on made rows: its curvature against finite differences, and a planted sum found."""
import numpy as np
import pytest

from research.lab import blend_sum as bs, pool


def rows(races=400, cols=6, seed=0):
    r = np.random.default_rng(seed)
    race = np.repeat(np.arange(races), r.integers(4, 12, races))
    Z = r.normal(size=(len(race), cols)).astype(np.float32)
    s = pool.starts(race)
    Z -= (np.add.reduceat(Z, s, axis=0) / np.diff(np.r_[s, len(race)])[:, None])[race]
    off = r.normal(size=len(race))
    return Z, race, s, off, r


def test_curvature_is_the_loss_s_own():
    Z, race, s, off, r = rows(60, 3)
    q = np.exp(pool.soft(off + r.normal(size=len(off)), s))
    ix = np.arange(len(race))
    bs.CHUNK, keep = 7, bs.CHUNK                                       # races cut into many chunks
    try:
        H, G = bs.curvature(Z, ix, off, q, race)
    finally:
        bs.CHUNK = keep
    f = lambda w: -float((q * pool.soft(off + Z.astype(float) @ w, s)).sum())  # noqa: E731
    e = np.eye(3) * 1e-3
    assert G == pytest.approx([(f(x) - f(-x)) / 2e-3 for x in e], abs=1e-3)
    assert np.diag(H) == pytest.approx([(f(x) - 2 * f(0 * x) + f(-x)) / 1e-6 for x in e], rel=1e-2)


def test_a_planted_sum_is_found():
    Z, race, s, off, _ = rows()
    w = np.array([.3, -.2, .1, 0, 0, 0])
    q = np.exp(pool.soft(off + Z @ w, s))
    got = bs.fit(Z, np.arange(len(race)), off, q, race, 1e-6, steps=6)
    assert got == pytest.approx(w, abs=1e-3)
    assert bs.ce(off + Z @ got, q, race) < bs.ce(off, q, race)


def test_the_penalty_remembers_and_the_frozen_form_is_the_walk_s(monkeypatch):
    import pandas as pd
    monkeypatch.setattr(bs, "LAMS", (1e-4, 1e-1, 10.0))
    Z, race, s, off, r = rows(900)
    w = pd.DataFrame({"race": race, "month": np.array([f"2025-{m:02d}" for m in range(1, 13)])[race * 12 // 900], "morningwap": np.exp(-pool.soft(off, s))})
    u = pool.soft(off + Z @ np.array([.3, -.2, .1, 0, 0, 0]) + r.normal(0, .1, len(off)), s)
    w["bsp"], w["p"] = np.exp(-u), np.exp(-pool.soft(off + r.normal(0, .3, len(off)), s))
    got, f, book, (c, v, lam) = bs.walk(w, "p", Z, np.ones(len(w), bool), "t", first="2025-07")
    scored = (w["month"] >= "2025-07").to_numpy()
    assert np.isfinite(got[scored]).all() and np.isnan(got[~scored]).all() and lam == 1e-4 and v == pytest.approx([.3, -.2, .1, 0, 0, 0], abs=.02)
    q = np.exp(pool.soft(u, s))
    assert bs.ce((got + f)[scored], q[scored] / 1, race[scored]) < bs.ce(got[scored], q[scored], race[scored])
    later = w.assign(bsp=np.where(w["month"] >= "2025-10", w["bsp"].to_numpy()[::-1], w["bsp"]))          # what comes later moves nothing before it
    again = bs.walk(later, "p", Z, np.ones(len(w), bool), "t", first="2025-07")
    early = (w["month"].between("2025-07", "2025-09")).to_numpy()
    assert np.array_equal(again[0][early], got[early]) and np.array_equal(again[1][early], f[early])

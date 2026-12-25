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

"""Gallop-out scale check: the ghost's registered size against Senorita Bonita's, and the registration's scale
against chain-only and cold-match alternatives.

Usage: python -m breeze_ghost.gpu_diag3 CONFIG --clips DIR --work DIR [--from 540 --to 650 --step 6] [--cold]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import config as C
from . import timeline as TL
from .camera import apply, local_scale
from .gpu_lines import Cross, FastChain, valid_track
from .video import info, read_track


def sim_scale(M):
    return float(np.sqrt(abs(np.linalg.det(M[:2, :2] / M[2, 2]))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--from", dest="f0", type=int, default=300)
    ap.add_argument("--to", dest="f1", type=int, default=650)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--cold", action="store_true", help="also RoMa-match ghost frame s to base frame t directly")
    ap.add_argument("--scratch", type=Path, default=Path("/content/r2/scratch"))
    a = ap.parse_args(argv)
    cmp = C.load(a.config)
    work = a.work / cmp.id
    nA, W, H, _ = info(cmp.clip_path(cmp.base, a.clips))
    CA, CB = FastChain(work / "base" / "camera.npz"), FastChain(work / "ghost" / "camera.npz")
    trA, trB = read_track(work / "base" / "track.csv"), read_track(work / "ghost" / "track.csv")
    X = Cross(work / "cross.npz", CA, CB, valid_track(trA, W, H), W, H)
    rows = {int(r["frame"]): r for r in TL.build(cmp, (a.f0, a.f1))}
    print("pairs a:", list(X.a[X.acc_idx][-12:]), "b:", list(X.b[X.acc_idx][-12:]))
    match = None
    if a.cold:
        from .gpu_lines import Matcher, bad_mask, homography
        match = Matcher()
    print("t s  hA     hB     Xscale  ghost_px  ratio  CAscale(t->t0) CBscale(s->s0)  cold")
    t0 = a.f0
    s0 = int(round(rows[t0]["ghost_frame"]))
    for t in range(a.f0, a.f1 + 1, a.step):
        s = int(round(rows[t]["ghost_frame"]))
        M = X(s, t)
        M = M / M[2, 2]
        hA = trA[t]["height"] if t in trA else np.nan
        hB = trB[s]["height"] if s in trB else np.nan
        sc = local_scale(M, (trB[s]["hoof_x"], trB[s]["hoof_y"])) if s in trB else sim_scale(M)
        cold = ""
        if match is not None:
            fa, fb = a.scratch / "frames" / "A" / f"f{t:05d}.jpg", a.scratch / "frames" / "B" / f"f{s:05d}.jpg"
            try:
                Hc, inl, _ = homography(match, fb, fa, bad_mask(a.scratch / "ghost" / "masks", s, W, H),
                                        bad_mask(a.scratch / "base" / "masks", t, W, H), W, H, thr=3.0)
                cold = "none" if Hc is None else f"{sim_scale(Hc):.3f} ({inl})"
            except Exception as e:  # noqa: BLE001
                cold = f"err {type(e).__name__}"
        print(t, s, f"{hA:6.1f} {hB:6.1f} {sc:7.3f} {hB * sc:8.1f} {hB * sc / hA:6.3f}",
              f"{sim_scale(CA(t, t0)):8.3f} {sim_scale(CB(s, s0)):8.3f}", cold)


if __name__ == "__main__":
    main()

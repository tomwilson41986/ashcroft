"""Direct ("cold") cross-clip registrations for the wide gallop-out shots.

The tracked registration (gpu_lines `track`) is carried pair to pair from wide-shot anchors through the side-on pan;
by the gallop out (base frames ~545-650) its scale is 5-17% below a direct RoMa match of the same two frames
(gpu_diag3, 18 Dec 2026: e.g. a=605 tracked 1.41 vs direct 1.56, 4334 inliers), which drew Libertango at 0.55-0.65 of
Senorita Bonita's height. In these wide shots the direct match has thousands of background inliers (rail, turf,
crowd edges) and no repeated-post ambiguity, so it is the better measurement.

Pairs: every STEP base frames a in [A0, A1], ghost frame b = the ghost's frame at the same official time (as the
render uses). Writes WORK/cold/cross.npz (a, b, X, inliers, rms); Cross() then votes them for consistency.

Usage: python -m breeze_ghost.gpu_cold CONFIG --clips DIR --work DIR [--from 545 --to 650 --step 3]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import config as C
from . import timeline as TL
from .gpu_lines import Matcher, bad_mask, fpath, homography
from .video import info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--from", dest="a0", type=int, default=545)
    ap.add_argument("--to", dest="a1", type=int, default=650)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--scratch", type=Path, default=Path("/content/r2/scratch"))
    a = ap.parse_args(argv)
    cmp = C.load(a.config)
    work = a.work / cmp.id
    nA, W, H, _ = info(cmp.clip_path(cmp.base, a.clips))
    nB = info(cmp.clip_path(cmp.ghost, a.clips))[0]
    rows = {int(r["frame"]): r for r in TL.build(cmp, (a.a0, a.a1))}
    fa, fb = a.scratch / "frames" / "A", a.scratch / "frames" / "B"
    ma, mb = a.scratch / "base" / "masks", a.scratch / "ghost" / "masks"
    match = Matcher()
    A, B, X, inl, rms = [], [], [], [], []
    for t in range(a.a0, min(a.a1, nA - 1) + 1, a.step):
        s = int(round(rows[t]["ghost_frame"]))
        if not 0 <= s < nB:
            continue
        Hm, c, r = homography(match, fpath(fb, s), fpath(fa, t), bad_mask(mb, s, W, H), bad_mask(ma, t, W, H), W, H,
                              thr=3.0)
        A.append(t)
        B.append(s)
        X.append(Hm if Hm is not None else np.full((3, 3), np.nan))
        inl.append(c)
        rms.append(r)
        sc = np.sqrt(abs(np.linalg.det(Hm[:2, :2] / Hm[2, 2]))) if Hm is not None else np.nan
        print(f"cold a={t} b={s} inliers={c} rms={r:.2f} scale={sc:.3f}", flush=True)
    out = work / "cold"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "cross.npz", a=np.array(A), b=np.array(B), X=np.array(X), inliers=np.array(inl),
                        rms=np.array(rms))
    print("saved", out / "cross.npz", "pairs", len(A), "median inliers", float(np.median(inl)))


if __name__ == "__main__":
    main()

"""Camera motion within one clip: homography from each frame to the next, matched on the background only.

SIFT on half-resolution CLAHE frames, the horse (from segment's track.csv, padded) and the broadcast furniture
masked, MAGSAC homography. Saved as OUT.npz: H[t] maps frame t -> t+1 in full-res pixels, inliers[t], n frames.
A failed step is stored as NaN and bridged by chain() through the gap-2 match when one was found, otherwise treated
as no motion and counted in the summary so a bad clip is visible rather than silently wrong.
Usage: python -m breeze_ghost.camera CLIP.mp4 TRACK.csv OUT.npz [--frames 0 650]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .video import frames, furniture_mask, read_track

S = np.diag([0.5, 0.5, 1.0])
Si = np.linalg.inv(S)


def _feats(sift, clahe, fr, base_mask, box, pad=0.25):
    g = cv2.cvtColor(cv2.resize(fr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = clahe.apply(g)
    m = base_mask.copy()
    if box is not None:
        x0, y0, x1, y1 = (np.array([box["x0"], box["y0"], box["x1"], box["y1"]]) * 0.5)
        w, h = x1 - x0, y1 - y0
        m[max(0, int(y0 - pad * h)):int(y1 + pad * h), max(0, int(x0 - pad * w)):int(x1 + pad * w)] = 0
    k, d = sift.detectAndCompute(g, m)
    return np.array([p.pt for p in k], np.float32), d


def _match(a, b, matcher, ratio=0.75):
    (k1, d1), (k2, d2) = a, b
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, 0
    good = [m for m, n in (x for x in matcher.knnMatch(d1, d2, k=2) if len(x) == 2) if m.distance < ratio * n.distance]
    if len(good) < 8:
        return None, 0
    H, inl = cv2.findHomography(k1[[g.queryIdx for g in good]], k2[[g.trainIdx for g in good]], cv2.USAC_MAGSAC,
                                2.0, maxIters=5000, confidence=0.999)
    if H is None:
        return None, 0
    return Si @ H @ S, int(inl.sum())


def run(clip: Path, track: Path, out: Path, start=0, stop=None, min_inliers=25) -> dict:
    boxes = read_track(track) if track and Path(track).exists() else {}
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.02)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    feats, idx = [], []
    for i, fr in frames(clip, start, stop):
        if not feats:
            base = furniture_mask(fr.shape[1] // 2, fr.shape[0] // 2)
        feats.append(_feats(sift, clahe, fr, base, boxes.get(i)))
        idx.append(i)
    n = len(feats)
    H1 = np.full((n, 3, 3), np.nan)
    H2 = np.full((n, 3, 3), np.nan)
    inl = np.zeros(n, int)
    for j in range(n - 1):
        H, c = _match(feats[j], feats[j + 1], matcher)
        inl[j] = c
        if H is not None and c >= min_inliers:
            H1[j] = H / H[2, 2]
        if j + 2 < n:
            H, c = _match(feats[j], feats[j + 2], matcher)
            if H is not None and c >= min_inliers:
                H2[j] = H / H[2, 2]
    np.savez_compressed(out, start=start, H1=H1, H2=H2, inliers=inl)
    bad = int(np.isnan(H1[:-1, 0, 0]).sum())
    return dict(frames=n, failed_steps=bad, median_inliers=float(np.median(inl[:-1])) if n > 1 else 0.0)


class Chain:
    """Homographies between any two frames of one clip, composed from consecutive steps."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.start = int(z["start"])
        self.H1, self.H2 = z["H1"], z["H2"]
        self.n = len(self.H1)
        self.unbridged = 0
        self._step = {}

    def step(self, t: int) -> np.ndarray:
        """frame t -> t+1."""
        if t not in self._step:
            j = t - self.start
            H = self.H1[j] if 0 <= j < self.n - 1 else np.full((3, 3), np.nan)
            if np.isnan(H[0, 0]):
                H2 = self.H2[j] if 0 <= j < self.n - 2 else None
                Hn = self.H1[j + 1] if 0 <= j + 1 < self.n - 1 else None
                if H2 is not None and Hn is not None and not np.isnan(H2[0, 0]) and not np.isnan(Hn[0, 0]):
                    H = np.linalg.inv(Hn) @ H2
                else:
                    H = np.eye(3)
                    self.unbridged += 1
            self._step[t] = H / H[2, 2]
        return self._step[t]

    def __call__(self, a: int, b: int) -> np.ndarray:
        """Homography mapping frame a pixels -> frame b pixels."""
        H = np.eye(3)
        if b >= a:
            for t in range(a, b):
                H = self.step(t) @ H
        else:
            for t in range(b, a):
                H = H @ self.step(t)
            H = np.linalg.inv(H)
        return H / H[2, 2]


def apply(H, p):
    q = H @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def local_scale(H, p, d=50.0):
    a = apply(H, p)
    J = np.c_[(apply(H, np.add(p, [d, 0])) - a) / d, (apply(H, np.add(p, [0, d])) - a) / d]
    return float(np.sqrt(abs(np.linalg.det(J))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", nargs=2, type=int, default=(0, None))
    a = ap.parse_args(argv)
    print(run(a.clip, a.track, a.out, a.frames[0], a.frames[1]))


if __name__ == "__main__":
    main()

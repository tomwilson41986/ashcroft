"""Side-on pan: put the ghost at its official along-track position, calibrated from the rail (no camera chain).

The camera is fixed in place (pan/tilt/zoom), so every static thing in the picture - the rail and its posts at any
depth - moves across the image at the camera's pan rate. Per base frame t:

  bg_dx(t)   the rail's image shift t -> t+1 (px/frame): correlation of a strip along the far rail, horse masked,
             picked near the previous frame's value (the posts repeat, so a lone correlation peak can alias)
  sb_dx(t)   Senorita Bonita's image shift (hoof x from her track, smoothed)
  rel(t)     |sb_dx - bg_dx| = how fast SB moves over the ground, in image px per frame at her depth

A gap of g px along the track between the horses is g / rel frames of SB's running, so the footage gap in seconds is
g / rel / fps, needing neither a distance scale nor SB's speed. The official gap (HUD, splits) gives the target; the
ghost is moved along the rail direction by (official_ahead_s - footage_ahead_s) * fps * rel px.

Check (reported, not used): the post period P (px per 3 m, Gilling Rail 3 m centres) gives px/m at the far rail;
rel / (v_SB / fps) gives px/m at SB's depth; their ratio is D_rail / D_SB and should be a steady number above 1.

Inputs: base frames + masks + track, the render's frames.csv (ghost_pred_x, base_x, gap_s from a footage-placed
render), rail_scale candidates. Output CSV per frame: frame, bg_dx, sb_dx, rel, period_px, footage_ahead_s,
official_ahead_s, shift_px, ux, uy, used.

Usage: python -m breeze_ghost.sideon_gap --frames DIR --masks DIR --track CSV --render-frames CSV --range 300 495
       --out CSV
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from . import rail_scale as RS
from .video import mask_path, read_track


def rail_strip(gray, a, b, W, horse=None):
    ys = np.arange(-60, 140)
    mapx = np.tile(np.arange(W, dtype=np.float32), (len(ys), 1))
    mapy = (a + b * mapx + ys[:, None]).astype(np.float32)
    s = cv2.remap(gray, mapx, mapy, cv2.INTER_LINEAR)
    valid = np.ones_like(s, bool)
    valid[:, int(0.86 * W):] = False
    if horse is not None:
        hm = cv2.remap(horse.astype(np.float32), mapx, mapy, cv2.INTER_NEAREST) > 0.5
        valid &= ~hm
    g = s - cv2.GaussianBlur(s, (0, 0), 15)
    g[~valid] = 0.0
    return g, valid


def shift(g0, v0, g1, v1, lo, hi, step=1):
    best = (-np.inf, None)
    W = g0.shape[1]
    out = []
    for d in range(lo, hi + 1, step):
        if d >= 0:
            a, va, bb, vb = g0[:, :W - d], v0[:, :W - d], g1[:, d:], v1[:, d:]
        else:
            a, va, bb, vb = g0[:, -d:], v0[:, -d:], g1[:, :W + d], v1[:, :W + d]
        m = va & vb
        n = m.sum()
        if n < 2000:
            continue
        c = (a * bb)[m].sum() / np.sqrt((a[m] ** 2).sum() * (bb[m] ** 2).sum() + 1e-9)
        out.append((c, d))
    out.sort(reverse=True)
    return out


def measure(frames_dir, masks_dir, track, f0, f1, lo_abs=40):
    rows = {}
    prev = None
    cache = {}

    def load(t):
        if t not in cache:
            img = cv2.imread(str(frames_dir / f"f{t:05d}.jpg"))
            H, W = img.shape[:2]
            wm = RS.white_mask(img)
            excl = np.zeros((H, W), bool)
            excl[: int(0.17 * H), int(0.86 * W):] = True
            excl[int(0.80 * H):, int(0.45 * W):] = True
            m = cv2.imread(str(mask_path(masks_dir, t)), 0) if masks_dir else None
            horse = (cv2.dilate((m > 127).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) if m is not None else None
            below = track[t]["hoof_y"] - 0.3 * track[t]["height"] if t in track else 0.6 * H
            rl = RS.rail_line(wm, below, W, H, excl | (horse if horse is not None else False))
            if rl is None:
                cache[t] = None
            else:
                a, b, _ = rl
                g, v = rail_strip(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), a, b, W, horse)
                block = (excl | (horse if horse is not None else False)).astype(np.float32)
                cands = [(L * np.sqrt(1 + b * b), q) for L, q in RS.candidates(RS.post_profile(wm, a, b, W, H, block))]
                cache[t] = dict(a=a, b=b, g=g, v=v, cands=cands, W=W)
        return cache[t]

    for t in range(f0, f1):
        A, B = load(t), load(t + 1)
        cache.pop(t - 1, None)
        if A is None or B is None:
            continue
        if prev is None:
            cs = shift(A["g"], A["v"], B["g"], B["v"], -400, 400, 2)
            cs = [c for c in cs if abs(c[1]) >= lo_abs]
        else:
            lo, hi = int(prev * 0.7) - 6, int(prev * 1.3) + 6
            cs = shift(A["g"], A["v"], B["g"], B["v"], min(lo, hi), max(lo, hi), 1)
        if not cs:
            continue
        d = float(cs[0][1])
        prev = d
        rows[t] = dict(frame=t, bg_dx=d, corr=round(float(cs[0][0]), 3), rail_a=A["a"], rail_b=A["b"], cands=A["cands"])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--masks", type=Path)
    ap.add_argument("--track", type=Path)
    ap.add_argument("--render-frames", type=Path, required=True)
    ap.add_argument("--range", nargs=2, type=int, required=True)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    track = read_track(a.track) if a.track else {}
    rows = measure(a.frames, a.masks, track, *a.range)
    # posts: period followed through time from the first frame with a clear one
    cands = {t: r["cands"] for t, r in rows.items() if r["cands"]}
    per = {}
    if cands:
        t0 = min(cands)
        per = RS.track_period(cands, (t0, cands[t0][0][0]))
    fr = {}
    with open(a.render_frames, newline="") as f:
        for r in csv.DictReader(f):
            fr[int(r["frame"])] = r
    ts = sorted(t for t in rows if t in fr and fr[t]["base_x"] not in ("", "nan") and fr[t]["ghost_pred_x"] not in ("", "nan")
                and fr[t]["gap_s"] != "")
    T = np.array(ts)
    bg = np.array([rows[t]["bg_dx"] for t in ts])
    bx = np.array([float(fr[t]["base_x"]) for t in ts])
    gx = np.array([float(fr[t]["ghost_pred_x"]) for t in ts])
    gap = np.array([float(fr[t]["gap_s"]) for t in ts])
    from scipy.signal import savgol_filter
    w = 15 if len(T) >= 15 else (len(T) // 2) * 2 - 1
    bxs = savgol_filter(bx, w, 2)
    sb_dx = savgol_filter(bx, w, 2, deriv=1)          # px per frame (frames are consecutive inside runs)
    from scipy.signal import medfilt
    bgs = savgol_filter(medfilt(bg, 7), w, 2)
    run = sb_dx - bgs                                   # SB over the ground, image px/frame (signed)
    direction = np.sign(np.median(run))                 # -1: running right-to-left
    rel = np.abs(run)
    ahead_px = (gx - bxs) * direction                   # ghost ahead of SB along the running direction
    ahead_px = savgol_filter(ahead_px, w, 2)
    foot_s = ahead_px / rel / a.fps
    off_s = -gap                                        # gap_s < 0 means the ghost is ahead
    shift_px = (off_s - foot_s) * a.fps * rel
    out = []
    for i, t in enumerate(ts):
        b = rows[t]["rail_b"]
        ux, uy = direction / np.sqrt(1 + b * b), direction * b / np.sqrt(1 + b * b)
        out.append(dict(frame=t, bg_dx=round(bg[i], 2), bg_dx_s=round(bgs[i], 2), sb_dx=round(sb_dx[i], 2),
                        rel=round(rel[i], 2), corr=rows[t]["corr"], period_px=round(per.get(t, np.nan), 1),
                        footage_ahead_s=round(foot_s[i], 4), official_ahead_s=round(off_s[i], 4),
                        shift_px=round(shift_px[i], 1), ux=round(ux, 5), uy=round(uy, 5)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    d = np.array([o["footage_ahead_s"] - o["official_ahead_s"] for o in out])
    print(f"frames {len(out)} ({ts[0]}-{ts[-1]}); footage minus official ahead_s p10/p50/p90",
          np.percentile(d, [10, 50, 90]).round(3), "shift px p50/max", np.percentile(np.abs(shift_px), [50, 100]).round(1))


if __name__ == "__main__":
    main()

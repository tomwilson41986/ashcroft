"""Along-track scale from the rail posts, frame by frame (no camera chain).

Newmarket's Rowley Mile is railed with Duralock Gilling Rail, listed at 3 m post centres (Duralock Racing Catalogue
2025/26, set GILLING-RAIL-RA.002.SET "3M POST CENTRE"; Duralock case study, May 2023). In a side-on frame the far rail
is a long white bar with white posts hanging below it. For each frame:

  1. white mask (low saturation, high value), opened with a long horizontal kernel -> rail bars
  2. Hough lines -> the rail above the base horse with the most support; refined by least squares
  3. a band under that rail, sampled along it -> post profile (horse, logo and caption masked out)
  4. autocorrelation of the profile -> post period in px along the rail, i.e. px per 3 m

Writes CSV: frame, rail_y_mid, rail_slope, period_px, px_per_m, acf_peak, n_peaks, ok.
The period is the scale at the far rail's depth; the horses are nearer the camera, so their own px/m is a little
larger. That error scales the *difference* between the footage and official gaps (a few metres), so it stays small.

Usage: python -m breeze_ghost.rail_scale --frames DIR --masks DIR --track CSV --range 360 610 --out CSV [--debug DIR]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from .video import mask_path, read_track

POST_M = 3.0


def white_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 1] < 50) & (hsv[..., 2] > 170)).astype(np.uint8)


def rail_line(wm, below_y, W, H, excl):
    bars = cv2.morphologyEx(wm * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (61, 3)))
    bars[excl] = 0
    lines = cv2.HoughLinesP(bars, 1, np.pi / 720, threshold=150, minLineLength=int(0.15 * W), maxLineGap=120)
    if lines is None:
        return None
    best = {}
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        if x2 == x1:
            continue
        b = (y2 - y1) / (x2 - x1)
        if abs(b) > 0.35:
            continue
        ym = y1 + b * (W / 2 - x1)
        if ym > below_y:
            continue
        key = int(ym // 40)
        best.setdefault(key, []).append((x1, y1, x2, y2, np.hypot(x2 - x1, y2 - y1)))
    if not best:
        return None
    k = max(best, key=lambda q: sum(s[4] for s in best[q]))
    segs = best[k]
    xs = np.concatenate([np.linspace(s[0], s[2], 20) for s in segs])
    ys = np.concatenate([np.linspace(s[1], s[3], 20) for s in segs])
    b, a = np.polyfit(xs, ys, 1)
    # refine on the bar pixels near that line: take the TOP edge of the bar band
    yy, xx = np.nonzero(bars)
    near = np.abs(yy - (a + b * xx)) < 30
    if near.sum() > 500:
        b, a = np.polyfit(xx[near], yy[near], 1)
    return float(a), float(b), float(xs.max() - xs.min())


def post_profile(wm, a, b, W, H, block, top=25, depth=110):
    xs = np.arange(W)
    prof = np.full(W, np.nan)
    for x in xs:
        y0 = int(a + b * x) + top
        y1 = min(H, y0 + depth)
        if y0 < 0 or y0 >= H - 5:
            continue
        if block[y0:y1, x].mean() > 0.2:
            continue
        prof[x] = wm[y0:y1, x].mean()
    return prof


def period(prof, lo=120, hi=1400):
    ok = ~np.isnan(prof)
    if ok.sum() < 3 * lo:
        return None, 0.0
    p = np.where(ok, prof - np.nanmean(prof), 0.0)
    w = ok.astype(float)
    n = len(p)
    hi = min(hi, int(0.8 * ok.sum()))
    acf = np.zeros(hi + 1)
    for L in range(lo, hi + 1):
        num = (p[:-L] * p[L:]).sum()
        den = np.sqrt((p[:-L] ** 2 * w[L:]).sum() * (p[L:] ** 2 * w[:-L]).sum()) + 1e-9
        acf[L] = num / den
    if acf.max() <= 0.15:
        return None, float(acf.max())
    # first strong peak (avoid harmonics)
    thr = 0.6 * acf.max()
    for L in range(lo + 1, hi):
        if acf[L] >= thr and acf[L] >= acf[L - 1] and acf[L] >= acf[L + 1]:
            y0, y1, y2 = acf[L - 1], acf[L], acf[L + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
            return float(L + d), float(y1)
    return None, float(acf.max())


def candidates(prof, lo=120, hi=1500, min_q=0.25):
    """all local maxima of the profile's autocorrelation: [(lag_px, acf)], best first."""
    ok = ~np.isnan(prof)
    if ok.sum() < 3 * lo:
        return []
    p = np.where(ok, prof - np.nanmean(prof), 0.0)
    w = ok.astype(float)
    hi = min(hi, int(0.8 * ok.sum()))
    acf = np.zeros(hi + 2)
    for L in range(lo, hi + 1):
        num = (p[:-L] * p[L:]).sum()
        den = np.sqrt((p[:-L] ** 2 * w[L:]).sum() * (p[L:] ** 2 * w[:-L]).sum()) + 1e-9
        acf[L] = num / den
    out = []
    for L in range(lo + 1, hi):
        if acf[L] >= min_q and acf[L] >= acf[L - 1] and acf[L] >= acf[L + 1]:
            y0, y1, y2 = acf[L - 1], acf[L], acf[L + 1]
            den = y0 - 2 * y1 + y2
            out.append((L + (0.5 * (y0 - y2) / den if den else 0.0), float(y1)))
    return sorted(out, key=lambda c: -c[1])


def track_period(cands: dict, seed: tuple, tol=0.12):
    """Follow the post period through time from a seed (frame, period): at each frame take the candidate lag (or half
    of it: a post hidden by the horse doubles the lag) nearest the prediction from the last 5 accepted frames,
    accepted within `tol`. Returns {frame: period_px}."""
    out = {}
    f0, p0 = seed
    for direction in (1, -1):
        hist = [(f0, p0)]
        f = f0
        while True:
            f += direction
            if f not in cands:
                break
            h = hist[-5:]
            if len(h) >= 3:
                fs, ps = np.array([x[0] for x in h]), np.log([x[1] for x in h])
                pred = float(np.exp(np.polyval(np.polyfit(fs, ps, 1), f)))
            else:
                pred = h[-1][1]
            best = None
            for L, q in cands[f]:
                for k in (1, 2, 3):
                    e = abs(np.log(L / k / pred))
                    if e < tol and (best is None or e < best[0]):
                        best = (e, L / k)
            if best is not None:
                hist.append((f, best[1]))
                out[f] = best[1]
            elif f - hist[-1][0] > 12:
                break
    out[f0] = p0
    return out


def measure(frames_dir: Path, masks_dir: Path, track: dict, f0: int, f1: int, debug: Path | None = None):
    rows = []
    for t in range(f0, f1 + 1):
        img = cv2.imread(str(frames_dir / f"f{t:05d}.jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        wm = white_mask(img)
        excl = np.zeros((H, W), bool)
        excl[: int(0.17 * H), int(0.86 * W):] = True          # broadcaster crest
        excl[int(0.80 * H):, int(0.45 * W):] = True           # lot caption
        m = cv2.imread(str(mask_path(masks_dir, t)), 0) if masks_dir is not None else None
        horse = cv2.dilate((m > 127).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0 if m is not None else np.zeros((H, W), bool)
        block = (excl | horse).astype(np.float32)
        below = track[t]["hoof_y"] - 0.3 * track[t]["height"] if t in track else 0.6 * H
        rl = rail_line(wm, below, W, H, excl | horse)
        r = dict(frame=t, rail_y_mid="", rail_slope="", period_px="", px_per_m="", acf_peak="", n_peaks="", ok=0)
        if rl is not None:
            a, b, span = rl
            prof = post_profile(wm, a, b, W, H, block)
            per, q = period(prof)
            r.update(rail_y_mid=round(a + b * W / 2, 1), rail_slope=round(b, 4), acf_peak=round(q, 3))
            if per is not None:
                along = per * np.sqrt(1 + b * b)
                pk = np.nan_to_num(prof)
                from scipy.signal import find_peaks
                pks, _ = find_peaks(pk, distance=max(5, int(0.6 * per)), height=0.25)
                r.update(period_px=round(along, 2), px_per_m=round(along / POST_M, 3), n_peaks=len(pks), ok=int(q > 0.3))
            if debug is not None and (t - f0) % 10 == 0:
                dbg = img.copy()
                cv2.line(dbg, (0, int(a)), (W, int(a + b * W)), (0, 0, 255), 2)
                cv2.line(dbg, (0, int(a) + 25), (W, int(a + b * W) + 25), (0, 255, 255), 1)
                cv2.line(dbg, (0, int(a) + 135), (W, int(a + b * W) + 135), (0, 255, 255), 1)
                if per is not None:
                    for x in pks:
                        cv2.line(dbg, (int(x), int(a + b * x) + 25), (int(x), int(a + b * x) + 135), (255, 0, 0), 3)
                cv2.putText(dbg, f"{t} per={r['period_px']} q={r['acf_peak']}", (30, 60), 0, 1.4, (0, 0, 255), 3)
                debug.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(debug / f"rail_{t:03d}.jpg"), cv2.resize(dbg, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(r)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--masks", type=Path)
    ap.add_argument("--track", type=Path)
    ap.add_argument("--range", nargs=2, type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--debug", type=Path)
    a = ap.parse_args(argv)
    rows = measure(a.frames, a.masks, read_track(a.track) if a.track else {}, *a.range, debug=a.debug)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["ok"]]
    per = np.array([r["period_px"] for r in ok], float)
    print(f"frames {len(rows)} ok {len(ok)}", "period p10/p50/p90", np.percentile(per, [10, 50, 90]).round(1) if len(per) else None)


if __name__ == "__main__":
    main()

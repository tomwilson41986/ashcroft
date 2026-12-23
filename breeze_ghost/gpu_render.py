"""Render the running-lines ghost overlay from the gpu_lines outputs, plus the QA pack.

Placement, per base frame t (official clock tau):
  * the ghost's picture is its own clip frame s at the same official time, registered into base frame t
    (cross-clip homography, consensus-checked, then the base camera chain), so the ghost stands on the part of the
    track it actually ran on, at its own size from its own footage;
  * along the track it is then slid along ITS OWN traced line to the official distance: the point of its line level
    with where the base horse stood at base frame anchor(t) (timeline.anchor_frame). The along-track gap therefore
    equals the official splits by construction; the footage sets the line and the picture only;
  * both running lines are drawn on the turf: solid white for the base horse, blue for the ghost, traced from the
    footage (ground points of every frame carried into frame t by the camera motion).
Writes OUT.mp4, OUT.frames.csv (per frame geometry and gap), OUT.qa.json, OUT_sheet.jpg, OUT_plots.png, OUT_still_*.jpg.
Usage: python -m breeze_ghost.gpu_render CONFIG --clips DIR --work DIR --scratch DIR --out OUT.mp4
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import median_filter
from scipy.signal import medfilt

from . import config as C
from . import strides as SD
from . import timeline as TL
from .camera import apply, local_scale
from .gpu_lines import Cross, FastChain, _savgol, base_path_in, valid_track
from .render import BLUE, GHOST_ALPHA, INK, MUTED, WHITE, _font, tag
from .video import frames, info, mask_path, read_track

TRAIL_FRAMES = 200


def _read_lines(p: Path):
    with open(p, newline="") as f:
        r = [{k: float(v) for k, v in x.items() if v != ""} for x in csv.DictReader(f)]
    r.sort(key=lambda x: x["b"])
    b = np.array([x["b"] for x in r])
    js = np.array([x["j_star"] for x in r])
    # smooth the along parameter (gait wobble) and force it to move forwards
    jsm = np.maximum.accumulate(_savgol(medfilt(js, 5), 13)) if len(js) > 13 else js
    # raw j*, median-filtered within runs of consecutive rows only (a hole in the rows is never smoothed across)
    jraw = js.copy()
    cut = np.flatnonzero(np.diff(b) > 4) + 1
    for seg in np.split(np.arange(len(b)), cut):
        # gait wobble: median 9 then Savitzky-Golay 15, inside the run; edge-safe (scipy medfilt pads with zeros,
        # which dragged the end of a run down: QA v18)
        if len(seg) >= 15:
            jraw[seg] = _savgol(median_filter(js[seg], 9, mode="nearest"), 15)
        elif len(seg) >= 5:
            jraw[seg] = median_filter(js[seg], 5, mode="nearest")
    return dict(b=b, jraw=jraw, a=np.array([x["a"] for x in r]).astype(int), g=np.array([[x["gx"], x["gy"]] for x in r]),
                j=jsm, lat=np.array([x.get("lateral_hh", np.nan) for x in r]),
                lat_m=np.array([x.get("lateral_m", np.nan) for x in r]),
                fo_perp=np.array([x.get("footage_minus_official_perp_s", np.nan) for x in r]),
                vs=np.array([x.get("view_s", np.nan) for x in r]),
                fo=np.array([x["footage_minus_official_s"] for x in r]),
                aoff=np.array([x["a_official"] for x in r]))


class BasePath:
    """Senorita Bonita's smoothed ground path in any base frame f (base_path_in, cached). P(f, j) is where the
    base horse's hooves were at base frame j, seen in frame f; the official along-track position of the ghost is
    the base path point at the base frame where SB had covered the same official distance."""

    def __init__(self, CA, trA):
        self.CA, self.trA, self.cache = CA, trA, {}

    def P(self, f, j):
        if f not in self.cache:
            self.cache[f] = base_path_in(f, self.CA, self.trA)
        js, path, _ = self.cache[f]
        if js is None:
            return None
        return np.array([np.interp(j, js, path[:, 0]), np.interp(j, js, path[:, 1])])

    def shift(self, f, j_from, j_to):
        """image vector in frame f that moves a point from SB's path parameter j_from to j_to (along the track)."""
        a, b = self.P(f, j_from), self.P(f, j_to)
        return None if a is None or b is None else b - a


def official_dj(L, s):
    """base-path frames to move the ghost's footage position to its official along-track position (ghost frame s)."""
    dj = L["aoff"] - L["j"]
    return float(np.interp(s, L["b"], dj)), float(np.interp(s, L["b"], L["j"]))


def _runs(idx):
    """split a sorted int array into runs of consecutive-ish values (gap <= 3)."""
    if len(idx) == 0:
        return []
    cut = np.nonzero(np.diff(idx) > 3)[0] + 1
    return np.split(np.arange(len(idx)), cut)


def _smooth_pts(pts, w=13):
    if len(pts) < 7:
        return pts
    p = np.c_[medfilt(pts[:, 0], 5), medfilt(pts[:, 1], 5)]
    return _savgol(p, w)


def ghost_trail(L, CA, t, s, W, H, BP=None, corr=None):
    """ghost ground points (frames up to s) carried into base frame t; returns (pts, j) smoothed, by runs.
    With BP each point is first moved along the track to its official position (lateral offset kept)."""
    sel = np.nonzero((L["b"] >= s - TRAIL_FRAMES) & (L["b"] <= s))[0]
    out = []
    for run in _runs(L["b"][sel].astype(int)):
        k = sel[run]
        pts = []
        for i in k:
            q = np.asarray(L["g"][i], float)
            if corr is not None and int(L["b"][i]) in corr:
                q = q + corr[int(L["b"][i])]
            if BP is not None:
                d = BP.shift(int(L["a"][i]), L["j"][i], L["aoff"][i])
                if d is not None:
                    q = q + d
            pts.append(apply(CA(int(L["a"][i]), t), q))
        pts = np.array(pts)
        out.append((_smooth_pts(pts), L["j"][k]))
    return out


def base_trail(trA, CA, t, W, H):
    js = np.array([j for j in range(t - TRAIL_FRAMES, t + 1) if j in trA])
    out = []
    for run in _runs(js):
        jj = js[run]
        pts = np.array([apply(CA(int(j), t), (trA[j]["hoof_x"], trA[j]["hoof_y"])) for j in jj])
        out.append((_smooth_pts(pts), jj.astype(float)))
    return out


def _at(trails, j):
    """point of a (pts, j) trail list at along parameter j, or None."""
    for pts, jj in trails:
        if len(jj) >= 2 and jj[0] <= j <= jj[-1]:
            return np.array([np.interp(j, jj, pts[:, 0]), np.interp(j, jj, pts[:, 1])])
    return None


def plan(cmp, CA, CB, X, trA, trB, L, rows, nA, nB, W, H, f0, f1, BP=None):
    """Pass 1: geometry for every output frame (no pixels).

    Footage placement on the official clock: at base frame t (official time tau) the ghost is its own clip frame s
    at the same official time, registered into frame t. Each clip is locked to the official clock at its own
    winning-post crossing, so this is where the ghost horse physically was at tau; its along-track position agrees
    with the official splits to within the footage-minus-official check (QA plot), and the HUD gap is the official one."""
    geo = {}
    for t in range(f0, f1 + 1):
        r = rows[t]
        s = int(np.clip(round(r["ghost_frame"]), 0, nB - 1))
        g = dict(t=t, s=s, tau=r["tau"], anchor=r["anchor_frame"], gap=r["gap_s"] if r["timed"] else None)
        M = X(s, t)
        M = M / M[2, 2]
        g["along_px"] = 0.0
        if BP is not None:
            # along the track: official splits (move the registered ghost along SB's path by the footage-minus-
            # official difference); across the track: the footage (the lateral offset is untouched)
            dj, j = official_dj(L, s)
            d = BP.shift(t, j, j + dj)
            if d is not None:
                M = np.array([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1]], float) @ M
                g["along_px"] = float(np.hypot(*d))
        g.update(M=M)
        if s in trB:
            g.update(hoof=apply(g["M"], (trB[s]["hoof_x"], trB[s]["hoof_y"])),
                     scale=local_scale(g["M"], (trB[s]["hoof_x"], trB[s]["hoof_y"])), gh=trB[s]["height"])
        geo[t] = g
    return geo


def _local_fit(pts, offs, k):
    """Quadratic fit through points (already carried into one frame) at frame offsets `offs`; value at offset 0."""
    if len(pts) < 5:
        return None
    P, o = np.asarray(pts, float), np.asarray(offs, float)
    A = np.vstack([np.ones_like(o), o, o * o]).T
    return np.linalg.lstsq(A, P, rcond=None)[0][0]


def steady(geo, CA, CB, trB_all, k=4, cap=0.35):
    """Remove frame-to-frame registration noise from the ghost placement.

    The ghost's hoof point is first smoothed within its own clip (neighbours carried into the same ghost frame, so
    camera motion cancels and only gait/segmentation noise is averaged), then sent through each frame's registration
    M_t. That point should move smoothly in the base camera too; its residual from a local quadratic (neighbours
    carried into frame t through the base chain) is registration noise, removed by a translation on M_t (capped at
    `cap` ghost heights so it can never relocate the horse). Returns the per-frame correction in px for QA."""
    keys = sorted(t for t in geo if geo[t]["s"] in trB_all)
    qs = {}
    for s in sorted({geo[t]["s"] for t in keys}):
        pts, offs = [], []
        for d in range(-k, k + 1):
            if s + d in trB_all:
                pts.append(apply(CB(s + d, s), np.array([trB_all[s + d]["hoof_x"], trB_all[s + d]["hoof_y"]])))
                offs.append(d)
        qs[s] = _local_fit(pts, offs, k)
    r = {t: apply(geo[t]["M"], qs[geo[t]["s"]]) for t in keys if qs[geo[t]["s"]] is not None}
    corr = {}
    for t in r:
        pts, offs = [], []
        for d in range(-k, k + 1):
            if t + d in r:
                pts.append(apply(CA(t + d, t), r[t + d]))
                offs.append(d)
        sm = _local_fit(pts, offs, k)
        if sm is None:
            continue
        dlt = sm - r[t]
        hg = trB_all[geo[t]["s"]]["height"] * local_scale(geo[t]["M"], qs[geo[t]["s"]])
        n = np.linalg.norm(dlt)
        if n > cap * hg:
            dlt = dlt * cap * hg / n
        T = np.array([[1, 0, dlt[0]], [0, 1, dlt[1]], [0, 0, 1]], float)
        geo[t]["M"] = T @ geo[t]["M"]
        corr[t] = float(np.linalg.norm(dlt))
    return corr


def _poly(d, pts, col, width, W, H, alpha):
    keep = (pts[:, 0] > -200) & (pts[:, 0] < W + 200) & (pts[:, 1] > -200) & (pts[:, 1] < H + 200)
    seg = []
    for p, k in zip(pts, keep):
        if k:
            seg.append(tuple(map(float, p)))
        elif len(seg) > 1:
            d.line(seg, fill=col + (alpha,), width=width, joint="curve")
            seg = []
        else:
            seg = []
    if len(seg) > 1:
        d.line(seg, fill=col + (alpha,), width=width, joint="curve")


def panel_layout(d, W, cmp, fonts, right, stats=None):
    """x positions for the top band, measured from the text itself so nothing overlaps: legends after the title, the
    clock after the legends, the gap block right-aligned to `right` (the broadcaster crest starts there).
    Returns dict(legend=[(x, y), (x, y)], clock=x, gap=x, stack=bool, ok=bool)."""
    f_word, f_sup, f_cap, f_small, f_big = fonts
    b, g = cmp.base, cmp.ghost
    title_end = 36 + max(d.textlength("GHOST OVERLAY  -  OFFICIAL CLOCK, ACTUAL LINES", font=f_cap),
                         d.textlength(cmp.title.upper(), font=f_cap))
    x0 = max(560, title_end + 40)
    widest_stats = "00.0 strides  -  0.00/s  -  0.00 m*" if stats is not None else ""
    widths = [44 + max(d.textlength(rr.name, font=f_small),
                       d.textlength(rr.label + ("  -  ghost" if ghost else "  -  solid"), font=f_cap),
                       d.textlength(widest_stats, font=f_cap))
              for rr, ghost in ((b, False), (g, True))]
    if stats is not None:   # stacked mode puts the stats on the name line
        sw = [44 + d.textlength(rr.name + "   " + widest_stats, font=f_small) for rr in (b, g)]
    # the clock's sub line (y 94) sits below the gap figures (y 42-90), so only the big figures must clear the gap block
    clock_w = max(d.textlength("-0.00s", font=f_big), d.textlength("25.00s", font=f_big))
    gap_w = max(d.textlength("0.00s behind", font=f_big), d.textlength(f"{g.name.upper()} GAP", font=f_cap))
    gap_x = right - gap_w
    # side by side if it fits, else the two legends stacked in one column (rows at y 14 and 70)
    for stack in (False, True):
        if stack:
            legend, x = [(x0, 14), (x0, 70)], x0 + max(widths + (sw if stats is not None else [])) + 40
        else:
            legend, x = [(x0, 30), (x0 + widths[0] + 40, 30)], x0 + sum(widths) + 80
        if x + clock_w + 24 <= gap_x:
            break
    return dict(legend=legend, clock=x, gap=gap_x, stack=stack, ok=x + clock_w + 24 <= gap_x)


def panel(d, W, H, cmp, tau, gap, fonts, right=None, stats=None, stride_scale=1.0, official_gap=None, footage=None):
    f_word, f_sup, f_cap, f_small, f_big = fonts
    b, g = cmp.base, cmp.ghost
    right = W - 24 if right is None else right
    L = panel_layout(d, W, cmp, fonts, right, stats)
    d.rectangle([0, 0, right + 12, 132], fill=INK + (205,))
    d.text((34, 12), "racing", font=f_word, fill=WHITE + (255,))
    d.text((38 + d.textlength("racing", font=f_word), 8), "2", font=f_sup, fill=WHITE + (255,))
    d.text((36, 76), "GHOST OVERLAY  -  OFFICIAL CLOCK, ACTUAL LINES", font=f_cap, fill=MUTED + (255,))
    d.text((36, 100), cmp.title.upper(), font=f_cap, fill=MUTED + (255,))
    for i, ((lx, ly), rr, ghost) in enumerate(((L["legend"][0], b, False), (L["legend"][1], g, True))):
        if stats is not None and not L["stack"]:
            ly -= 12
        d.line([(lx, ly + 17), (lx + 30, ly + 17)], fill=(BLUE if ghost else WHITE) + (255,), width=6)
        d.text((lx + 44, ly), rr.name, font=f_small, fill=WHITE + (255,))
        if stats is not None and L["stack"]:
            d.text((lx + 44 + d.textlength(rr.name + "   ", font=f_small), ly + 4), stats[i], font=f_cap,
                   fill=(BLUE if ghost else WHITE) + (255,))
        d.text((lx + 44, ly + (24 if L["stack"] else 28)), rr.label + ("  -  ghost" if ghost else "  -  solid"),
               font=f_cap, fill=MUTED + (255,))
        if stats is not None and not L["stack"]:
            d.text((lx + 44, ly + 52), stats[i], font=f_cap, fill=(BLUE if ghost else WHITE) + (255,))
    total = min(b.splits.total_time, g.splits.total_time)
    if tau < 0:
        clk, sub = f"{tau:+.2f}s", "pre-start (extrapolated)"
    elif tau > total:
        clk, sub = f"{tau:.2f}s", "after the timed run"
    else:
        clk, sub = f"{tau:.2f}s", "official clock"
    cx, gx = L["clock"], L["gap"]
    d.text((cx, 20), "CLOCK", font=f_cap, fill=MUTED + (255,))
    d.text((cx, 42), clk, font=f_big, fill=WHITE + (255,))
    d.text((cx, 94), sub, font=f_cap, fill=MUTED + (255,))
    d.text((gx, 20), f"{g.name.upper()} GAP" + ("  (FOOTAGE)" if footage == "footage" else ("  (OFFICIAL)" if footage and tau <= total else "")), font=f_cap,
           fill=MUTED + (255,))
    if gap is None:
        d.text((gx, 52), "-", font=f_small, fill=MUTED + (255,))
    else:
        d.text((gx, 42), gap_words(gap), font=f_big, fill=BLUE + (255,))
    if footage and footage != "footage":
        if tau <= total:
            d.text((gx, 94), "no footage measurement", font=f_cap, fill=MUTED + (255,))
    elif footage and official_gap is not None:
        d.text((gx, 94), "official splits: " + ("-" if official_gap is None else gap_words(official_gap)),
               font=f_cap, fill=MUTED + (255,))
    y = H - 160
    d.rectangle([0, y - 10, 560, H - 48], fill=INK + (190,))
    d.text((20, y), "POINT", font=f_cap, fill=MUTED + (255,))
    d.text((190, y), b.name.split()[0].upper(), font=f_cap, fill=WHITE + (255,))
    d.text((370, y), g.name.split()[0].upper(), font=f_cap, fill=BLUE + (255,))
    shown = [k for k, p in enumerate(b.splits.points) if k > 0 and p in ("1F", "line", "GO")]
    for r, k in enumerate(shown):
        yy = y + 24 * (r + 1)
        d.text((20, yy), b.splits.points[k], font=f_cap, fill=MUTED + (255,))
        for x, sp, col in ((190, b.splits, WHITE), (370, g.splits, BLUE)):
            tk = float(sp.t_knots[k])
            d.text((x, yy), f"{tk:.2f}" if tau >= tk else "", font=f_cap, fill=col + (255,))
    d.rectangle([0, H - 48, W, H], fill=INK + (205,))
    d.text((34, H - 45), "Gap: official sale splits to the line (constant speed between timing points); after the line, measured on "
           "the footage. Horses, positions and running lines: the footage, on the official clock (clips synced at the post).", font=f_cap,
           fill=(230, 230, 225, 220))
    if stats is not None:
        d.text((34, H - 25), f"Strides: hand-counted on each clip, rate over the last 3 strides, figures held at GO. "
               f"* Stride length: section average, official distance x {stride_scale:.3f} (provisional, course not "
               "measured) / strides.", font=f_cap, fill=(230, 230, 225, 220))


def gap_words(gap):
    return f"{abs(gap):.2f}s " + ("ahead" if gap < -0.005 else ("behind" if gap > 0.005 else "level"))


def footage_gap(cmp, L, tau, max_step=4):
    """Gap in seconds measured on the footage (ground model, gpu_lines lines.csv): the base frame j* at which the base
    horse reached the ghost's ground point, against the base frame now. Negative = ghost ahead (the official sign).
    Uses j* smoothed inside runs of consecutive rows (never across a hole) and interpolates only between rows at most
    `max_step` ghost frames apart; elsewhere None (no footage measurement)."""
    b = cmp.ghost.sync.frame_of(tau)
    bb, jj = L["b"], L["jraw"]
    i = int(np.searchsorted(bb, b))
    if i == 0 or i >= len(bb):
        return None
    if bb[i] - bb[i - 1] > max_step:
        return None
    j = float(np.interp(b, bb[i - 1:i + 1], jj[i - 1:i + 1]))
    return (cmp.base.sync.frame_of(tau) - j) / cmp.fps


def _r(v, nd):
    return "" if v is None or np.isnan(v) else round(float(v), nd)


def load_strides(cmp):
    """Stride sources from the config's optional `strides:` block, or None."""
    import yaml
    cfg = yaml.safe_load(Path(cmp.path).read_text()).get("strides")
    if not cfg:
        return None
    base = Path(cmp.path).parent
    out = dict(scale=float(cfg["dist_scale"]), n=int(cfg.get("rate_strides", 3)), runners=[])
    for rr, key in ((cmp.base, "base_marks"), (cmp.ghost, "ghost_marks")):
        st = SD.Strides(SD.read_marks((base / cfg[key]).resolve()), cmp.fps)
        out["runners"].append(dict(r=rr, st=st, start=rr.sync.frame_of(0.0),
                                   sec=SD.sections(rr.splits, rr.sync, st, out["scale"])))
    return out


def stride_rows(S, tau):
    """Per horse at official time tau: (strides since the official start, rate /s, section avg stride m); NaN = none."""
    rows = []
    for R in S["runners"]:
        rr, st = R["r"], R["st"]
        tau_h = min(tau, float(rr.splits.t_knots[-1]))   # frozen at the end of the timed run (GO)
        f = rr.sync.frame_of(tau_h)
        n = st.between(R["start"], f) if tau >= 0 else float("nan")
        rate = st.rate(f, S["n"]) if tau >= 0 else float("nan")
        L = float("nan")
        for k0, k1, _, avg in R["sec"]:
            if rr.splits.t_knots[k0] <= tau_h < rr.splits.t_knots[k1] or (k1 == len(rr.splits.t_knots) - 1 and tau_h >= rr.splits.t_knots[k1]):
                L = avg
        rows.append((n, rate, L))
    return rows


def stride_text(row, tau=0.0):
    n, rate, L = row
    if tau < 0:
        return "pre-start"
    f = (lambda v, fmt: "-" if v is None or np.isnan(v) else fmt.format(v))
    return f"{f(n, '{:.1f}')} strides  -  {f(rate, '{:.2f}')}/s  -  {f(L, '{:.2f}')} m*"


def helmet_point(mask):
    """The rider's helmet: the top of the largest blob of a horse mask, as (x, y, blob height), or None."""
    m = mask.astype(np.uint8)
    if m.sum() < 200:
        return None
    nlab, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if nlab < 2:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    y0, h = st[big, cv2.CC_STAT_TOP], st[big, cv2.CC_STAT_HEIGHT]
    band = lab[y0:y0 + max(4, int(0.05 * h))] == big
    ys, xs = np.nonzero(band)
    return float(xs.mean()), float(y0), float(h)


def smooth_points(pts, frames_):
    """{frame: (x, y)} smoothed within runs of frames (median 9, then Savitzky-Golay 15), never across a gap of more
    than 4 frames: the helmet track the name tags hang from."""
    fs = [f for f in frames_ if f in pts]
    out = {}
    runs, cur = [], []
    for f in fs:
        if cur and f - cur[-1] > 4:
            runs.append(cur)
            cur = []
        cur.append(f)
    if cur:
        runs.append(cur)
    for run in runs:
        for k in (0, 1):
            v = np.array([pts[f][k] for f in run], float)
            v = median_filter(v, min(9, len(v)), mode="nearest")
            if len(v) >= 15:
                v = _savgol(v, 15)
            for f, val in zip(run, v):
                out.setdefault(f, [0.0, 0.0])[k] = float(val)
    return {f: tuple(v) for f, v in out.items()}


def body_points(ys, xs, top, h, n=12):
    """Points on a horse's own mask in its upper half (for a leader that cannot reach the helmet), nearest the
    helmet first is left to the caller."""
    sel = (ys >= top) & (ys <= top + 0.5 * h)
    if not sel.any():
        return []
    idx = np.nonzero(sel)[0]
    idx = idx[np.linspace(0, len(idx) - 1, min(n * 20, len(idx))).astype(int)]
    pts = [(float(xs[i]), float(ys[i])) for i in idx]
    return pts[:: max(1, len(pts) // n)]


def _seg_hits_box(p, q, box, steps=24):
    x0, y0, x1, y1 = box
    for k in range(steps + 1):
        u = k / steps
        x, y = p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def tag_row(d, items, W, H, f_tag, f_sub, prev=None, fixed=(), max_step=50, gap=16, hold=8):
    """Name tags in one row (y 196-274) above the horses, laid out left to right in the horses' own order (they swap
    when the horses do), never over each other, a `fixed` box or a horse's head and rider. A tag goes beside its horse
    while the horse's top reaches the row (in below 284, out above 310, held `hold` frames: no swinging), and slides at
    most `max_step` px a frame. The leader runs from the tag to a point of its own horse that the other horse's head
    does not cover; with no such point it is left out. items: dicts key, name, sub, ghost, x, top, h, x0, x1.
    prev: the state this returns ({key: dict(bx, beside, n)}, plus "_order")."""
    prev = dict(prev or {})
    th, by = 78, 196
    heads = {it["key"]: (it["x0"], it["top"] - 8, it["x1"], it["top"] + 0.35 * it["h"]) for it in items}
    tags = []
    for it in items:
        tw = max(d.textlength(it["name"], font=f_tag), d.textlength(it["sub"], font=f_sub)) + 40
        st = prev.get(it["key"], {})
        beside, n = st.get("beside", False), st.get("n", hold)
        want = it["top"] < by + th + 10 if not beside else it["top"] <= by + th + 36
        if want != beside and n >= hold:
            beside, n = want, 0
        else:
            n += 1
        # the leader's end: the horse's top, or the nearest point of its upper body clear of the other head
        others = [heads[k] for k in heads if k != it["key"]]
        end = (it["x"], it["top"] - 6)
        cx = it["x"] - tw / 2
        if beside:
            left, right = it["x0"] - tw - 16, it["x1"] + 16
            cx = left if left >= 12 and (right + tw > W - 12 or it["x"] > W / 2) else right
        tags.append(dict(it, tw=tw, bx=float(np.clip(cx, 12, W - tw - 12)), beside=beside, n=n, end=end,
                         others=others))
    # the horses' left-right order, with 80 px of hysteresis
    order = prev.get("_order")
    keys = [t["key"] for t in sorted(tags, key=lambda t: t["x"])]
    if len(tags) == 2:
        xs = {t["key"]: t["x"] for t in tags}
        if order is None or set(order) != set(keys) or (keys != order and abs(xs[keys[0]] - xs[keys[1]]) > 80):
            order = keys
    else:
        order = keys
    tags.sort(key=lambda t: order.index(t["key"]) if t["key"] in order else 0)
    obst = [(f[0], f[2]) for f in fixed]
    for o in tags:   # a head or rider in the row is an obstacle to every tag
        hx0, hy0, hx1, hy1 = heads[o["key"]]
        if hy0 < by + th and hy1 > by:
            obst.append((hx0, hx1))

    def separate():
        for a_, b_ in zip(tags, tags[1:]):
            over = a_["bx"] + a_["tw"] + gap - b_["bx"]
            if over > 0:
                a_["bx"] -= over / 2
                b_["bx"] += over / 2
        for tg in tags:
            tg["bx"] = float(np.clip(tg["bx"], 12, W - tg["tw"] - 12))

    for _ in range(8):
        separate()
        for tg in tags:
            ref = prev[tg["key"]]["bx"] if tg["key"] in prev else tg["bx"]
            for ox0, ox1 in obst:
                if tg["bx"] < ox1 + gap and tg["bx"] + tg["tw"] + gap > ox0:
                    l, r = ox0 - gap - tg["tw"], ox1 + gap
                    go_left = (ref + tg["tw"] / 2 < (ox0 + ox1) / 2) if l >= 12 else False
                    tg["bx"] = l if go_left else r
    po = prev.get("_order")
    swapped = po is not None and set(po) == set(order) and po != order   # the same two tags changed places
    for tg in tags:   # at most max_step a frame (a swap of order is the one jump)
        if tg["key"] in prev and not swapped:
            p0 = prev[tg["key"]]["bx"]
            tg["bx"] = p0 + float(np.clip(tg["bx"] - p0, -max_step, max_step))
    for _ in range(4):
        separate()   # never over each other, whatever else gives
        for tg in tags:   # and never under a fixed box (the edge marker): a hard limit
            for f in fixed:
                if tg["bx"] < f[2] + gap and tg["bx"] + tg["tw"] + gap > f[0]:
                    l, r = f[0] - gap - tg["tw"], f[2] + gap
                    tg["bx"] = r if (l < 12 or f[0] < W / 2) else l
    out = {"_order": order}
    for tg in tags:
        bx, tw = int(tg["bx"]), tg["tw"]
        col = BLUE if tg["ghost"] else WHITE
        # leader: from the tag's nearest point to a clear point of the horse
        cands = [tg["end"]] + list(tg.get("pts", []))   # the helmet, then points on the horse's own outline
        lead = None
        for ex, ey in cands:
            if tg["beside"]:
                right_of = bx + tw / 2 > tg["x"]
                ex, ey = tg["x"] + (12 if right_of else -12), tg["top"] + 6   # beside the helmet: to the helmet
                start = (bx if right_of else bx + tw, by + th / 2)
            else:
                start = (float(np.clip(ex, bx + 12, bx + tw - 12)), by + th)
            if ey - start[1] < 4 and not tg["beside"]:
                continue
            if not any(_seg_hits_box(start, (ex, ey), o) for o in tg["others"]):
                lead = (start, (ex, ey))
                break
        if lead is not None and np.hypot(lead[1][0] - lead[0][0], lead[1][1] - lead[0][1]) > 8:
            d.line(list(lead), fill=col + (230,), width=3)
        d.rectangle([bx, by, bx + tw, by + th], fill=INK + (225,))
        d.rectangle([bx, by, bx + 6, by + th], fill=col + (255,))
        d.text((bx + 20, by + 8), tg["name"], font=f_tag, fill=WHITE + (255,))
        d.text((bx + 20, by + 46), tg["sub"], font=f_sub, fill=(BLUE if tg["ghost"] else MUTED) + (255,))
        out[tg["key"]] = dict(bx=tg["bx"], beside=tg["beside"], n=tg["n"])
    return out


FIXED_TAG_XY = ((12, 140), (12, 224))   # base, ghost: left x, top y. Clear of both horses in every frame of the
#                                         Craven 147 v 177 render (checked per frame: tag_overlap_px in the log)


def fixed_tags(d, base, ghost, tw, f_tag, f_sub, edge=None):
    """Both name tags at one place on screen in every frame, in the horses' colours (white strip: the solid horse;
    blue strip: the ghost, whose outline is blue), no leader lines. base/ghost: (name, sub). edge: None, or
    "left"/"right" when the ghost is beyond that edge of the picture (an arrow in its tag). Returns the boxes."""
    th, boxes = 78, []
    for (bx, by), (name, sub), col in zip(FIXED_TAG_XY, (base, ghost), (WHITE, BLUE)):
        d.rectangle([bx, by, bx + tw, by + th], fill=INK + (225,))
        d.rectangle([bx, by, bx + 6, by + th], fill=col + (255,))
        d.text((bx + 20, by + 8), name, font=f_tag, fill=WHITE + (255,))
        d.text((bx + 20, by + 46), sub, font=f_sub, fill=(BLUE if col == BLUE else MUTED) + (255,))
        boxes.append((bx, by, bx + tw, by + th))
    if edge is not None:
        bx, by = FIXED_TAG_XY[1]
        ax, cy, sgn = bx + tw - 30, by + th / 2, (1 if edge == "right" else -1)
        d.polygon([(ax + sgn * 16, cy), (ax - sgn * 6, cy - 16), (ax - sgn * 6, cy + 16)], fill=BLUE + (255,))
    return boxes


def edge_marker(d, right, H, W, name, gap, f_tag, f_sub, state="out of shot", draw=True):
    """Ghost outside the picture: a tag pinned to that edge with an arrow, so the viewer knows where it is."""
    sub = state + ("" if gap is None else "  -  " + gap_words(gap))
    tw = max(d.textlength(name, font=f_tag), d.textlength(sub, font=f_sub)) + 100
    th, by = 78, 196
    bx = W - tw - 12 if right else 12
    if not draw:
        return (bx, by, bx + tw, by + th)
    d.rectangle([bx, by, bx + tw, by + th], fill=INK + (225,))
    d.rectangle([bx, by, bx + 6, by + th], fill=BLUE + (255,))
    tx = bx + 20 if right else bx + 60   # clear of the arrow on the left
    d.text((tx, by + 8), name, font=f_tag, fill=WHITE + (255,))
    d.text((tx, by + 46), sub, font=f_sub, fill=BLUE + (255,))
    ax = bx + tw - 30 if right else bx + 30
    sgn = 1 if right else -1
    cy = by + th / 2
    d.polygon([(ax + sgn * 16, cy), (ax - sgn * 6, cy - 16), (ax - sgn * 6, cy + 16)], fill=BLUE + (255,))


def tag2(d, x, y, name, sub, ghost, W, H, f_tag, f_sub, avoid=(), prev=None, max_step=40, soft=(), absolute=False):
    """Name tag above a horse, kept clear of the HUD, the logo and any box in `avoid`; returns its box.
    Placement: preferred spot, else the first clear spot above a box, beside a box, below a box. With `prev` (last
    frame's box) the tag moves at most `max_step` px a frame while the path there is clear (no single-frame swaps)."""
    tw = max(d.textlength(name, font=f_tag), d.textlength(sub, font=f_sub)) + 40
    th = 78
    bx = int(np.clip(x - tw / 2, 12, W - tw - 12))
    lo, hi = 196, H - th - 180
    by = int(np.clip(y - 60 - th, lo, hi))

    def clear(cx, cy, boxes=None):
        return all(not (cx < ax1 + 8 and cx + tw > ax0 - 8 and cy < ay1 + 8 and cy + th > ay0 - 8)
                   for (ax0, ay0, ax1, ay1) in (list(avoid) + list(soft) if boxes is None else boxes))

    hard = list(avoid)
    avoid = hard + list(soft)
    boxes_y = sorted(avoid, key=lambda a: a[1])
    cands = [(bx, a[1] - th - 12) for a in boxes_y]
    for (ax0, ay0, ax1, ay1) in avoid:
        cands += [(int(np.clip(ax0 - tw - 12, 12, W - tw - 12)), by), (int(np.clip(ax1 + 12, 12, W - tw - 12)), by)]
    cands += [(bx, a[3] + 12) for a in boxes_y]
    ok = [(cx, cy) for cx, cy in cands if lo <= cy <= hi and clear(cx, cy)]
    # rel: last frame's spot relative to its horse (the tag rides with the horse)
    rel = None if prev is None else (int(np.clip(x + prev[4], 12, W - tw - 12)), int(np.clip(y + prev[5], lo, hi)))
    if absolute and prev is not None:   # steps measured from last frame's tag itself (a noisy anchor does not shake it)
        rel = (int(prev[0]), int(prev[1]))
    if clear(bx, by):
        target = (bx, by)
    elif rel is not None and clear(*rel):
        target = rel
    elif ok:
        target = ok[0] if rel is None else min(ok, key=lambda c: abs(c[0] - rel[0]) + abs(c[1] - rel[1]))
    else:
        target = (bx, by)
    bx, by = target
    if rel is not None:   # relative to the horse, the tag slides at most max_step px a frame; on the way it may pass
        # over the soft boxes (the horses), never the hard ones (the other horse's tag)
        sx = int(np.clip(bx - rel[0], -max_step, max_step)) + rel[0]
        sy = int(np.clip(by - rel[1], -max_step, max_step)) + rel[1]
        sx, sy = int(np.clip(sx, 12, W - tw - 12)), int(np.clip(sy, lo, hi))
        if clear(sx, sy, hard):
            bx, by = sx, sy
        elif clear(rel[0], rel[1], hard):   # the slide is blocked: hold the tag with its horse rather than jump
            bx, by = rel
    col = BLUE if ghost else WHITE
    if y - 6 > by + th:   # leader line only when the horse is below the tag (never up into the HUD)
        d.line([(x, by + th), (x, y - 6)], fill=col + (230,), width=3)
    d.rectangle([bx, by, bx + tw, by + th], fill=INK + (225,))
    d.rectangle([bx, by, bx + 6, by + th], fill=col + (255,))
    d.text((bx + 20, by + 8), name, font=f_tag, fill=WHITE + (255,))
    d.text((bx + 20, by + 46), sub, font=f_sub, fill=(BLUE if ghost else MUTED) + (255,))
    return (bx, by, bx + tw, by + th, bx - x, by - y)


def shot_state(geo, trB_all, W, edge=0.05, hold=8):
    """Per frame: is the ghost out of shot (edge tag instead of the picture)? Decided on the ghost's predicted hoof x
    (median-filtered), then any spell shorter than `hold` frames is merged into its neighbours, so the picture and the
    edge tag never swap back and forth."""
    ts = sorted(t for t in geo if geo[t]["s"] in trB_all)
    if not ts:
        return {}
    px = np.array([apply(geo[t]["M"], np.array([trB_all[geo[t]["s"]]["hoof_x"], trB_all[geo[t]["s"]]["hoof_y"]]))[0]
                   for t in ts])
    raw = px.copy()
    px = medfilt(px, 9) if len(px) >= 9 else px
    out = (px < edge * W) | (px > (1 - edge) * W)
    changed = True
    while changed:
        changed = False
        runs, k = [], 0
        while k < len(out):
            j = k
            while j + 1 < len(out) and out[j + 1] == out[k]:
                j += 1
            runs.append((k, j))
            k = j + 1
        for i, (a, b) in enumerate(runs):
            if b - a + 1 < hold and 0 < i < len(runs) - 1:
                out[a:b + 1] = not out[a]
                changed = True
                break
    # the median filter moves a switch a few frames early: keep the picture while the raw prediction is still in view
    # (only shifts run boundaries, so it cannot add a flicker)
    inside = (raw >= edge * W) & (raw <= (1 - edge) * W)
    for k in range(1, len(out)):
        if out[k] and not out[k - 1]:
            j = k
            while j < len(out) and out[j] and inside[j]:
                out[j] = False
                j += 1
    for k in range(len(out) - 2, -1, -1):
        if out[k] and not out[k + 1]:
            j = k
            while j >= 0 and out[j] and inside[j]:
                out[j] = False
                j -= 1
    return {t: bool(o) for t, o in zip(ts, out)}


def read_along_table(path, ramp=25):
    """sideon_gap output -> {base frame: image shift vector}, ramped in and out over `ramp` frames at each end of
    every run so the ghost never jumps where the calibration starts or stops."""
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["frame"])] = np.array([float(r["shift_px"]) * float(r["ux"]), float(r["shift_px"]) * float(r["uy"])])
    out = {}
    for run in _runs(np.array(sorted(rows))):
        fs = np.array(sorted(rows))[run]
        for k, t in enumerate(fs):
            w = min(1.0, (k + 1) / ramp, (len(fs) - k) / ramp)
            out[int(t)] = w * rows[int(t)]
    return out


def render(cmp, clips, work, scratch, out, frame_range=None, along="footage", along_table=None, cold_from=None,
           lines_file="lines.csv", tags="fixed"):
    bclip, gclip = cmp.clip_path(cmp.base, clips), cmp.clip_path(cmp.ghost, clips)
    nA, W, H, _ = info(bclip)
    nB = info(gclip)[0]
    f0, f1 = frame_range or cmp.frames
    f1 = min(f1, nA - 1)
    rows = {int(r["frame"]): r for r in TL.build(cmp, (f0, f1))}
    CA, CB = FastChain(work / "base" / "camera.npz"), FastChain(work / "ghost" / "camera.npz")
    trA = valid_track(read_track(work / "base" / "track.csv"), W, H)
    trA_all = read_track(work / "base" / "track.csv")
    trB = valid_track(read_track(work / "ghost" / "track.csv"), W, H)
    trB_all = read_track(work / "ghost" / "track.csv")
    X = Cross(work / "cross.npz", CA, CB, trA, W, H)
    X_used = X
    if cold_from is not None and (work / "cold" / "cross.npz").exists():
        # wide gallop-out shots: direct registrations (gpu_cold) instead of the tracked ones from base frame cold_from
        Xc = Cross(work / "cold" / "cross.npz", CA, CB, trA, W, H, min_inliers=1500)
        print("cold pairs accepted", len(Xc.acc_idx), "of", len(Xc.a))
        X_used = lambda b, a, _X=X, _Xc=Xc, _f=cold_from: _Xc(b, a) if a >= _f else _X(b, a)  # noqa: E731
    L = _read_lines(work / lines_file)
    # along="official" moves the ghost along SB's path to the official split position. Not the default: in the
    # side-on pan (frames ~480-600) the base-path scale gives shifts of ~1000 px (v8) that push the ghost out of
    # shot where the footage already agrees with the official gap by eye; see PR notes.
    BP = BasePath(CA, trA) if along == "official" else None
    geo = plan(cmp, CA, CB, X_used, trA, trB, L, rows, nA, nB, W, H, f0, f1, BP)
    corr_b = None
    if along_table is not None:
        tab = read_along_table(along_table)
        corr_b = {}
        for t, d in tab.items():
            if t in geo:
                geo[t]["M"] = np.array([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1]], float) @ geo[t]["M"]
                geo[t]["along_px"] = float(np.hypot(*d))
                corr_b[geo[t]["s"]] = d
    steady_px = steady(geo, CA, CB, trB_all)
    out_of_shot = shot_state(geo, trB_all, W)
    SDS = load_strides(cmp)

    fonts = (_font(["CrimsonText-Bold.ttf", "DejaVuSerif-Bold.ttf"], 46), _font(["CrimsonText-Bold.ttf", "DejaVuSerif-Bold.ttf"], 28),
             _font(["Inter-SemiBold.otf", "DejaVuSans-Bold.ttf"], 15), _font(["Inter-Medium.otf", "DejaVuSans.ttf"], 20),
             _font(["Inter-Bold.otf", "DejaVuSans-Bold.ttf"], 40))
    f_tag, f_sub = _font(["Inter-Bold.otf", "DejaVuSans-Bold.ttf"], 30), _font(["Inter-Medium.otf", "DejaVuSans.ttf"], 19)
    need = {geo[t]["s"] for t in geo}
    gframes = {i: f for i, f in frames(gclip, min(need), max(need)) if i in need}
    gm_dir, bm_dir = scratch / "ghost" / "masks", scratch / "base" / "masks"
    raw_helm = {}
    for t in range(f0, f1 + 1):   # the base rider's helmet in every frame, smoothed: the tag hangs from it
        bm0 = cv2.imread(str(mask_path(bm_dir, t)), 0)
        if bm0 is not None and t in trA_all:
            hp = helmet_point(bm0 > 127)
            if hp is not None and hp[1] > 4:
                raw_helm[t] = hp[:2]
    base_helm = smooth_points(raw_helm, range(f0, f1 + 1))
    ghost_hist = []

    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(cmp.fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    log, sheet, stills = [], [], {}
    still_at = {f0 + (f1 - f0) * k // 6 for k in range(7)} | {int(round(cmp.base.sync.frame))}
    cap = (int(0.50 * W), int(0.815 * H), int(0.985 * W), int(0.97 * H))
    crest = (int(0.88 * W), int(0.03 * H), int(0.985 * W), 132)   # broadcaster crest at top right: left uncovered   # burned-in lot caption: stays on top
    hud = np.zeros((H, W), bool)
    hud[:132, :crest[0] - 4] = True
    hud[H - 170:, :560] = True
    hud[H - 48:] = True
    hud[cap[1]:cap[3], cap[0]:cap[2]] = True
    last_h = last_area = None
    prev_gtag = None
    prev_tags, edge_hold = {}, 0
    last_gap = None
    # one width for both fixed tags: the longest text they can carry
    _d = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    _subs = [cmp.base.label, cmp.ghost.label + "  -  0.00s behind", "edge of shot  -  0.00s behind",
             "out of shot  -  0.00s behind"]
    fixed_tw = int(max([_d.textlength(n_, font=f_tag) for n_ in (cmp.base.name.upper(), cmp.ghost.name.upper())] +
                       [_d.textlength(s_, font=f_sub) for s_ in _subs]) + 80)
    for t, fr in frames(bclip, f0, f1):
        g = geo[t]
        canvas = fr.copy()
        vis_frac = 0.0
        bm = cv2.imread(str(mask_path(bm_dir, t)), 0)
        bmask = (bm > 127) if bm is not None else np.zeros((H, W), bool)
        # 1 the ghost picture: its own frame at the same official time, registered into this frame
        s = g["s"]
        mw = None
        gx = gy = gtop = np.nan
        clipped = 0
        # where the ghost's hooves are, from its own clip's track carried into this frame (exists even when the
        # registered ghost falls outside this frame: then it is ahead or behind the camera's view)
        px = py = np.nan
        if s in trB_all:
            px, py = (float(v) for v in apply(g["M"], np.array([trB_all[s]["hoof_x"], trB_all[s]["hoof_y"]])))
        gm = cv2.imread(str(mask_path(gm_dir, s)), 0)
        if gm is not None and gm.any() and s in gframes:
            gw = cv2.warpPerspective(gframes[s], g["M"], (W, H), flags=cv2.INTER_LINEAR)
            mw = cv2.warpPerspective(cv2.GaussianBlur(gm, (0, 0), 1.6), g["M"], (W, H)).astype(np.float32) / 255.0
            # one horse: keep the largest connected blob of the warped mask (drops smears and stray bits)
            nlab, lab, st, _ = cv2.connectedComponentsWithStats((mw > 0.5).astype(np.uint8), 8)
            if nlab > 2:
                big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                keep = cv2.dilate((lab == big).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                mw[~keep] = 0.0
            mw[hud] = 0.0
            ys, xs = np.nonzero(mw > 0.5)
            if len(ys) > 50:
                low = ys >= np.percentile(ys, 85)
                gx, gy, gtop = float(xs[low].mean()), float(np.percentile(ys, 99)), float(ys.min())
                gx0, gx1 = float(xs.min()), float(xs.max())
                clipped = int(xs.min() <= 3 or xs.max() >= W - 4 or ys.max() >= H - 4)
                # the picture is always drawn as far as it is in frame (no pop at the edge); the tag uses the last
                # unclipped height so it does not jump when the edge eats the top of the ghost
                if not clipped:
                    last_h, last_area = gy - gtop, len(ys)
                    hp = helmet_point(mw > 0.5)
                    if hp is not None:
                        ghost_hist = (ghost_hist + [hp[:2]])[-7:]
                elif last_h is not None:
                    gtop = gy - last_h
                vis_frac = len(ys) / last_area if last_area else 1.0
            else:
                mw = None
        if mw is None:
            ghost_hist = []
        # 2 running lines, painted on the turf: under both horses, the HUD and the lot caption
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dl = ImageDraw.Draw(lay)
        hb = trA_all[t]["height"] if t in trA_all else 200.0
        wid = int(np.clip(hb / 40, 3, 14))
        for pts, jj in base_trail(trA, CA, t, W, H):
            _poly(dl, pts, WHITE, wid, W, H, 215)
        for pts, jj in ghost_trail(L, CA, t, s, W, H, BP, corr_b):
            if len(pts) > 1:
                _poly(dl, pts, BLUE, wid, W, H, 235)
        la = np.array(lay)
        block = bmask | hud
        if mw is not None:
            block |= mw > 0.2
        la[block, 3] = 0
        img = Image.alpha_composite(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA"),
                                    Image.fromarray(la))
        canvas = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        # 3 composite the ghost (behind the base horse when it is further from the camera)
        if mw is not None:
            if t in trA_all and gy < trA_all[t]["hoof_y"]:
                mw[bmask] = 0.0
            al = (GHOST_ALPHA * mw)[..., None]
            canvas = (canvas * (1 - al) + gw * al).astype(np.uint8)
            cs, _ = cv2.findContours((mw > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ol = np.zeros((H, W), np.uint8)
            cv2.drawContours(ol, cs, -1, 1, 2)
            edge = (ol > 0) & ~hud
            canvas[edge] = (0.4 * canvas[edge] + 0.6 * np.array(BLUE[::-1])).astype(np.uint8)
        canvas[cap[1]:cap[3], cap[0]:cap[2]] = fr[cap[1]:cap[3], cap[0]:cap[2]]
        # 4 panel + tags (ghost tag moved clear of the base tag)
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        srow = stride_rows(SDS, g["tau"]) if SDS is not None else None
        # after the base horse's line: the gap shown is the footage's (the official GO times disagree with the picture;
        # owner's thread, 22 Dec 2026); the official figure stays on screen beside it
        after_line = g["tau"] >= float(cmp.base.splits.t_knots[cmp.base.splits.point_index("line")])
        fgap = footage_gap(cmp, L, g["tau"]) if after_line else None
        shown_gap = fgap if fgap is not None else g["gap"]
        held = shown_gap is None and after_line and last_gap is not None
        if held:
            shown_gap, fgap = last_gap   # the clip's last frame past GO: hold the last figure and its source
        elif shown_gap is not None:
            last_gap = (shown_gap, fgap)
        gap_mode = "footage" if fgap is not None else ("official, no footage measurement" if after_line else None)
        panel(d, W, H, cmp, g["tau"], shown_gap, fonts, right=crest[0] - 16, official_gap=g["gap"], footage=gap_mode,
              stats=None if srow is None else [stride_text(r, g["tau"]) for r in srow],
              stride_scale=1.0 if SDS is None else SDS["scale"])
        items, fixed = [], []
        tag_overlap = ""
        if tags == "fixed":
            gsub = cmp.ghost.label + ("" if shown_gap is None else "  -  " + gap_words(shown_gap))
            edge = None
            if out_of_shot.get(t, False) and not np.isnan(px):
                seen = not np.isnan(gx) and vis_frac >= 0.25   # a quarter of the ghost in the picture
                state = "out of shot" if (not seen and edge_hold <= 0) else "edge of shot"
                edge_hold = 8 if seen else edge_hold - 1
                gsub = state + ("" if shown_gap is None else "  -  " + gap_words(shown_gap))
                edge = "right" if px > W / 2 else "left"
            boxes = fixed_tags(d, (cmp.base.name.upper(), cmp.base.label), (cmp.ghost.name.upper(), gsub), fixed_tw,
                               f_tag, f_sub, edge)
            vis = bmask.copy()
            if mw is not None:
                vis |= mw > 0.5
            vis &= ~hud
            tag_overlap = int(sum(vis[y0:y1 + 1, x0:x1 + 1].sum() for x0, y0, x1, y1 in boxes))
            prev_gtag = (FIXED_TAG_XY[1][0], FIXED_TAG_XY[1][1])
        if tags != "fixed" and t in trA_all:
            r = trA_all[t]
            hx, hy = base_helm.get(t, ((r["x0"] + r["x1"]) / 2, r["y0"]))
            bys, bxs = np.nonzero(bmask)
            bpts = sorted(body_points(bys, bxs, hy, r["height"]), key=lambda q: np.hypot(q[0] - hx, q[1] - hy))
            items.append(dict(key="base", name=cmp.base.name.upper(), sub=cmp.base.label, ghost=False,
                              x=hx, top=hy, h=r["height"], x0=r["x0"], x1=r["x1"], pts=bpts))
        if ghost_hist:   # the ghost rider's helmet, the median of its last 7 unclipped frames
            ghx, ghy = (float(np.median([p_[k] for p_ in ghost_hist])) for k in (0, 1))
        else:
            ghx, ghy = gx, gtop
        ghost_tag = tags != "fixed" and not np.isnan(gx) and -50 < gx < W + 50 and not out_of_shot.get(t, False)
        if ghost_tag:
            sub = cmp.ghost.label + ("" if shown_gap is None else "  -  " + gap_words(shown_gap))
            items.append(dict(key="ghost", name=cmp.ghost.name.upper(), sub=sub, ghost=True,
                              x=float(np.clip(ghx, 20, W - 20)), top=ghy, h=gy - gtop, x0=gx0, x1=gx1,
                              pts=sorted(body_points(ys, xs, ghy, gy - gtop), key=lambda q: np.hypot(q[0] - ghx, q[1] - ghy))))
        edge_state = None
        if tags != "fixed" and out_of_shot.get(t, False) and not np.isnan(px):
            edge_state = "out of shot" if (np.isnan(gx) and edge_hold <= 0) else "edge of shot"
            edge_hold = 8 if not np.isnan(gx) else edge_hold - 1   # 8-frame hold: no word flicker at a sliver
            fixed.append(edge_marker(d, px > W / 2, H, W, cmp.ghost.name.upper(), shown_gap, f_tag, f_sub, draw=False))
        if tags != "fixed":
            prev_tags = tag_row(d, items, W, H, f_tag, f_sub, prev=prev_tags, fixed=fixed)
            prev_gtag = (prev_tags["ghost"]["bx"], 196) if "ghost" in prev_tags else None
        if edge_state is not None:
            edge_marker(d, px > W / 2, H, W, cmp.ghost.name.upper(), shown_gap, f_tag, f_sub, state=edge_state)
        img = Image.alpha_composite(img, ov).convert("RGB")
        frame_out = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        frame_out[crest[1]:crest[3], crest[0]:crest[2]] = fr[crest[1]:crest[3], crest[0]:crest[2]]
        ff.stdin.write(frame_out.tobytes())
        if (t - f0) % 15 == 0:
            small = cv2.resize(frame_out, (480, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(small, str(t), (8, 262), 0, 0.7, (0, 0, 255), 2)
            sheet.append(small)
        if t in still_at:
            stills[t] = frame_out
        base_h = trA_all[t]["height"] if t in trA_all else np.nan
        log.append(dict(frame=t, tau=round(g["tau"], 4), ghost_frame=s, gap_s="" if g["gap"] is None else round(g["gap"], 4),
                        footage_gap_s="" if (fgap is None or held) else round(fgap, 4), gap_held=int(held),
                        ghost_tag_x="" if prev_gtag is None else int(prev_gtag[0]),
                        ghost_tag_y="" if prev_gtag is None else int(prev_gtag[1]),
                        base_tag_x=(FIXED_TAG_XY[0][0] if tags == "fixed" else
                                    int(prev_tags["base"]["bx"]) if "base" in prev_tags else ""),
                        tag_overlap_px=tag_overlap,
                        ghost_x=round(gx, 1), ghost_y=round(gy, 1), ghost_h_px=round(gy - gtop, 1) if not np.isnan(gx) else "",
                        base_x=round(trA_all[t]["hoof_x"], 1) if t in trA_all else "",
                        base_y=round(trA_all[t]["hoof_y"], 1) if t in trA_all else "", base_h_px=round(base_h, 1),
                        ghost_on_screen=int(not np.isnan(gx) and 0 <= gx < W and 0 <= gy < H),
                        ghost_edge_clipped=clipped, ghost_pred_x=round(px, 1), ghost_pred_y=round(py, 1),
                        ghost_pred_out=int(not np.isnan(px) and not (0.05 * W <= px <= 0.95 * W)), along_px=round(g["along_px"], 1),
                        **({} if srow is None else dict(
                            base_strides=_r(srow[0][0], 2), base_rate=_r(srow[0][1], 3), base_len_m=_r(srow[0][2], 2),
                            ghost_strides=_r(srow[1][0], 2), ghost_rate=_r(srow[1][1], 3), ghost_len_m=_r(srow[1][2], 2)))))
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    stem = out.with_suffix("")
    with open(f"{stem}.frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    while len(sheet) % 6:
        sheet.append(np.zeros_like(sheet[0]))
    cv2.imwrite(f"{stem}_sheet.jpg", np.vstack([np.hstack(sheet[k:k + 6]) for k in range(0, len(sheet), 6)]),
                [cv2.IMWRITE_JPEG_QUALITY, 82])
    for t, im in stills.items():
        cv2.imwrite(f"{stem}_still_{t:03d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    qa = qa_summary(log, X, L, cmp, CA, f1)
    sv = np.array(list(steady_px.values()))
    qa["steady_correction_px_p50_p95_max"] = [round(float(np.percentile(sv, q)), 1) for q in (50, 95, 100)] if len(sv) else None
    Path(f"{stem}.qa.json").write_text(json.dumps(qa, indent=1))
    plots(L, log, cmp, f"{stem}_plots.png", CA, f1)
    return qa


def jitter(log, CA):
    """Ghost ground-point acceleration with the camera motion removed (second difference of positions carried into
    the same frame), in base-horse heights per frame^2. Gait makes this non-zero; a placement step shows as a spike."""
    pos = {r["frame"]: np.array([r["ghost_x"], r["ghost_y"]]) for r in log
           if r["ghost_x"] == r["ghost_x"] and not r.get("ghost_edge_clipped")}   # a frame-edge cut moves the mask centroid
    hb = {r["frame"]: r["base_h_px"] for r in log}
    out = {}
    for t in pos:
        if t - 1 in pos and t - 2 in pos and hb.get(t) == hb.get(t):
            p1, p2 = apply(CA(t - 1, t), pos[t - 1]), apply(CA(t - 2, t), pos[t - 2])
            out[t] = float(np.linalg.norm(pos[t] - 2 * p1 + p2) / hb[t])
    return out


def qa_summary(log, X, L, cmp, CA, f1):
    drawn = [r for r in log if r["ghost_x"] == r["ghost_x"]]
    on = [r for r in log if r["ghost_on_screen"]]
    ratio = np.array([r["ghost_h_px"] / r["base_h_px"] for r in drawn if r["ghost_h_px"] != "" and r["base_h_px"] == r["base_h_px"]])
    jt = jitter(log, CA)
    jv = np.array(list(jt.values()))
    sel = L["a"] <= f1
    pct = lambda x, qs: [round(float(np.nanpercentile(x, q)), 3) for q in qs] if len(x) else None
    return dict(frames=len(log), ghost_drawn=len(drawn), ghost_on_screen=len(on),
                ghost_not_drawn_frames=[r["frame"] for r in log if r["ghost_x"] != r["ghost_x"]],
                ghost_off_screen_frames=[r["frame"] for r in drawn if not r["ghost_on_screen"]],
                ghost_edge_clipped_frames=[r["frame"] for r in log if r.get("ghost_edge_clipped")],
                ghost_not_drawn_outside_view=[r["frame"] for r in log if r["ghost_x"] != r["ghost_x"] and r["ghost_pred_out"]],
                ghost_to_base_height_ratio_p5_p50_p95=pct(ratio, (5, 50, 95)),
                ghost_jitter_hh_p50_p95_max=pct(jv, (50, 95, 100)),
                ghost_jitter_worst_frames=[int(k) for k, _ in sorted(jt.items(), key=lambda kv: -kv[1])[:8]],
                footage_minus_official_s_p10_p50_p90=pct(L["fo"][sel], (10, 50, 90)),
                footage_minus_official_s_min_max=pct(L["fo"][sel], (0, 100)),
                lateral_m_p10_p50_p90=pct(L["lat_m"][sel], (10, 50, 90)),
                timed_frames=sum(1 for r in log if r["gap_s"] != ""), cross=X.report())


def plots(L, log, cmp, path, CA, f1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = L["a"] <= f1
    fig, ax = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    ax[0].plot(L["a"][sel], L["lat_m"][sel], ".", ms=3, color="#4a8cdc")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("ghost across the track\nfrom base line (m, approx.)")
    ax[1].plot(L["a"][sel], L["fo"][sel], ".", ms=3, color="#333", label="cross-track split (ground model)")
    ax[1].plot(L["a"][sel], L["fo_perp"][sel], ".", ms=2, color="#bbb", label="image-perpendicular split (naive)")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].legend(fontsize=8)
    ax[1].set_ylabel("ghost: footage minus official\nalong position (s)")
    ax[2].plot(L["a"][sel], L["vs"][sel], ".", ms=2, color="#333")
    ax[2].set_ylabel("view elevation sine s\n(ground model)")
    jt = jitter(log, CA)
    ax[3].plot(list(jt), list(jt.values()), color="#4a8cdc", lw=0.8)
    ax[3].set_ylabel("ghost jitter\n(base heights / frame^2)")
    ax[3].set_xlabel(f"{cmp.base.name} clip frame = output frame (25 fps)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"racing2 QA - {cmp.title}: {cmp.base.name} v {cmp.ghost.name}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, default=Path("/content/r2/scratch"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", nargs=2, type=int)
    ap.add_argument("--along", choices=["footage", "official"], default="footage")
    ap.add_argument("--along-table", type=Path, help="sideon_gap CSV: rail-calibrated official along-track shifts")
    ap.add_argument("--lines", default="lines.csv", help="lines file in the work dir (gpu_lines --lines-out)")
    ap.add_argument("--tags", choices=["fixed", "follow"], default="fixed",
                    help="name tags fixed on screen (default) or following the horses with leader lines (v24)")
    ap.add_argument("--cold-from", type=int, help="use gpu_cold direct registrations from this base frame on")
    a = ap.parse_args(argv)
    cmp = C.load(a.config)
    print(json.dumps(render(cmp, a.clips, a.work / cmp.id, a.scratch, a.out, a.frames, a.along, a.along_table, a.cold_from,
                                 a.lines, a.tags), indent=1))


if __name__ == "__main__":
    main()

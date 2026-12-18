"""Render the ghost overlay MP4 on the official-times placement.

At base frame t (official clock tau), the ghost is at its official distance d_ghost(tau). The base horse was at
that distance at base frame t' (timeline.anchor_frame). The ghost is drawn where the base horse's own ground point
was at t', carried into frame t by the base camera's motion (camera.Chain), at the base horse's size there. So the
along-track gap equals the official split gap by construction; the footage supplies placement and the ghost's
picture only. An optional lateral CSV (frame, side_hh) moves the ghost across the track by side_hh base-horse
heights, perpendicular to the direction of travel (e.g. the RoMa notebook's measurements, or a railgap study).

Writes OUT.mp4 and OUT.gaps.csv (per frame: the gap printed on screen and where the ghost was drawn), which
`python -m breeze_ghost.reconcile CONFIG --overlay-log OUT.gaps.csv` checks against the official splits.
Usage: python -m breeze_ghost.render CONFIG --clips DIR --work DIR --out OUT.mp4 [--lateral CSV] [--frames a b]
"""
from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import medfilt, savgol_filter

from . import config as C
from . import timeline as TL
from .camera import Chain, apply, local_scale
from .video import frames, info, mask_path, read_track

GHOST_ALPHA = 0.62
INK, BLUE, WHITE, MUTED = (11, 11, 12), (74, 140, 220), (255, 255, 255), (190, 188, 182)
FONT_DIRS = ["/usr/share/fonts/opentype/inter/", "/usr/share/fonts/truetype/inter/", "/usr/share/fonts/truetype/dejavu/"]


def _font(names, size):
    for d in FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size=size)


def _smooth(x, w=25):
    x = np.asarray(x, float)
    idx = np.arange(len(x))
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        raise ValueError("too few frames with a horse to place the ghost")
    x = np.interp(idx, idx[ok], x[ok])
    if len(x) >= 7:
        x = medfilt(x, 7)
    w = min(w, len(x) - (1 - len(x) % 2))
    return savgol_filter(x, w, 2) if w >= 5 else x


def track_arrays(track: dict, n: int, start: int):
    get = lambda k: _smooth([track.get(start + i, {}).get(k, np.nan) for i in range(n)])
    return get("hoof_x"), get("hoof_y"), _smooth([track.get(start + i, {}).get("height", np.nan) for i in range(n)], 31)


def read_lateral(path):
    if not path:
        return None
    with open(path, newline="") as f:
        r = [(float(x["frame"]), float(x["side_hh"])) for x in csv.DictReader(f) if x.get("side_hh") not in ("", None)]
    if not r:
        raise ValueError(f"{path}: no side_hh values")
    r = np.array(sorted(r))
    return lambda t: float(np.interp(t, r[:, 0], r[:, 1]))


class Placement:
    def __init__(self, chain: Chain, hx, hy, hh, start, lateral=None):
        self.chain, self.hx, self.hy, self.hh, self.start, self.n = chain, hx, hy, hh, start, len(hx)
        self.lateral = lateral

    def _at(self, i, t):
        """base ground point and height of frame i, carried into frame t."""
        H = self.chain(i, t)
        p = apply(H, (self.hx[i - self.start], self.hy[i - self.start]))
        return p, self.hh[i - self.start] * local_scale(H, p)

    def ghost(self, t, anchor):
        """(x, y, height) where the ghost's ground point goes in base frame t."""
        lo, hi = self.start, self.start + self.n - 1
        tp = float(np.clip(anchor, lo, hi - 1.001))
        i0 = int(np.floor(tp))
        w = tp - i0
        (p0, h0), (p1, h1) = self._at(i0, t), self._at(i0 + 1, t)
        p, h = (1 - w) * p0 + w * p1, (1 - w) * h0 + w * h1
        if self.lateral is not None:
            a, b = max(lo, i0 - 3), min(hi, i0 + 4)
            u = self._at(b, t)[0] - self._at(a, t)[0]
            if np.linalg.norm(u) > 1e-6:
                u /= np.linalg.norm(u)
                p = p + np.array([-u[1], u[0]]) * self.lateral(t) * h
        return float(p[0]), float(p[1]), float(h)


def _clock_text(tau, total):
    if tau < 0:
        return f"{tau:+.2f}s", "pre-start (extrapolated)"
    if tau > total:
        return f"{tau:.2f}s", "after the timed run"
    return f"{tau:.2f}s", "official clock"


def draw_panel(d, W, H, cmp, tau, gap, fonts):
    f_word, f_sup, f_cap, f_small, f_big = fonts
    b, g = cmp.base, cmp.ghost
    d.rectangle([0, 0, W, 132], fill=INK + (205,))
    d.text((34, 12), "racing", font=f_word, fill=WHITE + (255,))
    d.text((38 + d.textlength("racing", font=f_word), 8), "2", font=f_sup, fill=WHITE + (255,))
    d.text((36, 76), "GHOST OVERLAY  -  OFFICIAL SPLITS", font=f_cap, fill=MUTED + (255,))
    d.text((36, 100), cmp.title.upper(), font=f_cap, fill=MUTED + (255,))
    lx = 560
    d.rectangle([lx, 34, lx + 26, 60], fill=WHITE + (255,))
    d.text((lx + 40, 30), b.name, font=f_small, fill=WHITE + (255,))
    d.text((lx + 40, 58), b.label + "  -  solid", font=f_cap, fill=MUTED + (255,))
    lx = 940
    d.rectangle([lx, 34, lx + 26, 60], outline=BLUE + (255,), width=3)
    d.text((lx + 40, 30), g.name, font=f_small, fill=WHITE + (255,))
    d.text((lx + 40, 58), g.label + "  -  ghost", font=f_cap, fill=MUTED + (255,))
    total = min(b.splits.total_time, g.splits.total_time)
    clk, sub = _clock_text(tau, total)
    d.text((1330, 20), "CLOCK", font=f_cap, fill=MUTED + (255,))
    d.text((1330, 42), clk, font=f_big, fill=WHITE + (255,))
    d.text((1330, 94), sub, font=f_cap, fill=MUTED + (255,))
    d.text((1590, 20), f"{g.name.upper()} GAP", font=f_cap, fill=MUTED + (255,))
    if gap is None:
        d.text((1590, 52), "-", font=f_small, fill=MUTED + (255,))
    else:
        word = "ahead" if gap < -0.005 else ("behind" if gap > 0.005 else "level")
        d.text((1590, 42), f"{abs(gap):.2f}s {word}", font=f_big, fill=BLUE + (255,))
    # splits ticker: cumulative official time at each timing point once reached
    y = H - 150
    d.rectangle([0, y - 10, 560, H - 44], fill=INK + (190,))
    d.text((20, y), "POINT", font=f_cap, fill=MUTED + (255,))
    d.text((190, y), b.name.split()[0].upper(), font=f_cap, fill=WHITE + (255,))
    d.text((370, y), g.name.split()[0].upper(), font=f_cap, fill=BLUE + (255,))
    shown = [k for k, p in enumerate(b.splits.points) if k > 0 and p in ("1F", "line", "GO")] or \
        list(range(1, len(b.splits.points)))
    for r, k in enumerate(shown):
        yy = y + 24 * (r + 1)
        d.text((20, yy), b.splits.points[k], font=f_cap, fill=MUTED + (255,))
        for x, sp, col in ((190, b.splits, WHITE), (370, g.splits, BLUE)):
            tk = float(sp.t_knots[k])
            d.text((x, yy), f"{tk:.2f}" if tau >= tk else "", font=f_cap, fill=col + (255,))
    d.text((34, H - 30), "Gap from the official sale splits; constant speed assumed between timing points. "
           "Footage used for placement and line only.", font=f_cap, fill=(230, 230, 225, 220))


def tag(d, x, y, name, sub, ghost, W, H, f_tag, f_sub):
    tw = max(d.textlength(name, font=f_tag), d.textlength(sub, font=f_sub)) + 40
    th = 78
    bx = int(np.clip(x - tw / 2, 12, W - tw - 12))
    by = int(np.clip(y - 70 - th, 150, H - th - 160))
    col = BLUE if ghost else WHITE
    d.line([(x, by + th), (x, y - 6)], fill=col + (230,), width=3)
    d.rectangle([bx, by, bx + tw, by + th], fill=INK + (225,))
    d.rectangle([bx, by, bx + 6, by + th], fill=col + (255,))
    d.text((bx + 20, by + 8), name, font=f_tag, fill=WHITE + (255,))
    d.text((bx + 20, by + 46), sub, font=f_sub, fill=(BLUE if ghost else MUTED) + (255,))


def render(cmp: C.Comparison, clips: Path, work: Path, out: Path, lateral_csv=None, frame_range=None) -> dict:
    bclip, gclip = cmp.clip_path(cmp.base, clips), cmp.clip_path(cmp.ghost, clips)
    nB, W, H, fps_b = info(bclip)
    nG = info(gclip)[0]
    f0, f1 = frame_range or cmp.frames
    f1 = min(f1, nB - 1)
    rows = {int(r["frame"]): r for r in TL.build(cmp, (f0, f1))}
    bt, gt = read_track(work / "base" / "track.csv"), read_track(work / "ghost" / "track.csv")
    chain = Chain(work / "base" / "camera.npz")
    hx, hy, hh = track_arrays(bt, chain.n, chain.start)
    place = Placement(chain, hx, hy, hh, chain.start, read_lateral(lateral_csv))
    gmasks, bmasks = work / "ghost" / "masks", work / "base" / "masks"

    fonts = (_font(["CrimsonText-Bold.ttf", "DejaVuSerif-Bold.ttf"], 46), _font(["CrimsonText-Bold.ttf", "DejaVuSerif-Bold.ttf"], 28),
             _font(["Inter-SemiBold.otf", "DejaVuSans-Bold.ttf"], 15), _font(["Inter-Medium.otf", "DejaVuSans.ttf"], 20),
             _font(["Inter-Bold.otf", "DejaVuSans-Bold.ttf"], 40))
    f_tag, f_sub = _font(["Inter-Bold.otf", "DejaVuSans-Bold.ttf"], 30), _font(["Inter-Medium.otf", "DejaVuSans.ttf"], 19)

    # ghost clip frames needed, read once sequentially (seeking is unreliable)
    need = {int(np.clip(round(rows[t]["ghost_frame"]), 0, nG - 1)) for t in range(f0, f1 + 1)}
    gframes = {i: f for i, f in frames(gclip, min(need), max(need)) if i in need}

    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(cmp.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    log, offscreen, no_ghost = [], 0, 0
    total = min(cmp.base.splits.total_time, cmp.ghost.splits.total_time)
    for t, a in frames(bclip, f0, f1):
        r = rows[t]
        tau = r["tau"]
        s = int(np.clip(round(r["ghost_frame"]), 0, nG - 1))
        gap = r["gap_s"] if r["timed"] else None
        canvas = a.copy()
        gx = gy = np.nan
        gm = cv2.imread(str(mask_path(gmasks, s)), 0)
        gtr = gt.get(s)
        if gm is not None and gtr is not None and gtr["height"] > 5:
            x, y, h = place.ghost(t, r["anchor_frame"])
            k = h / gtr["height"]
            M = np.array([[k, 0, x - k * gtr["hoof_x"]], [0, k, y - k * gtr["hoof_y"]]])
            gw = cv2.warpAffine(gframes[s], M, (W, H))
            mw = cv2.warpAffine(cv2.GaussianBlur(gm, (0, 0), 1.6), M, (W, H)).astype(np.float32) / 255.0
            al = (GHOST_ALPHA * mw)[..., None]
            canvas = (canvas * (1 - al) + gw * al).astype(np.uint8)
            edge = cv2.morphologyEx((mw > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            canvas[edge] = (0.4 * canvas[edge] + 0.6 * np.array(BLUE[::-1])).astype(np.uint8)
            gx, gy = x, y
            if not (0 <= x < W and 0 <= y < H):
                offscreen += 1
        else:
            no_ghost += 1
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_panel(d, W, H, cmp, tau, gap, fonts)
        bm = bt.get(t)
        if bm:
            tag(d, (bm["x0"] + bm["x1"]) / 2, bm["y0"], cmp.base.name.upper(), cmp.base.label, False, W, H, f_tag, f_sub)
        if not np.isnan(gx):
            sub = cmp.ghost.label + ("" if gap is None else f"  -  {abs(gap):.2f}s {'ahead' if gap < 0 else 'behind'}")
            tag(d, gx, gy - (gtr["height"] * k if gtr else 0), cmp.ghost.name.upper(), sub, True, W, H, f_tag, f_sub)
        img = Image.alpha_composite(img, ov)
        ff.stdin.write(cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR).tobytes())
        log.append(dict(frame=t, tau=round(tau, 4), ghost_frame=s, gap_s="" if gap is None else round(gap, 4),
                        ghost_x=round(gx, 1), ghost_y=round(gy, 1)))
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    with open(out.with_suffix(".gaps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    return dict(frames=len(log), ghost_missing=no_ghost, ghost_off_screen=offscreen,
                camera_steps_unbridged=chain.unbridged, out=str(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lateral", type=Path)
    ap.add_argument("--frames", nargs=2, type=int)
    a = ap.parse_args(argv)
    print(render(C.load(a.config), a.clips, a.work, a.out, a.lateral, a.frames))


if __name__ == "__main__":
    main()

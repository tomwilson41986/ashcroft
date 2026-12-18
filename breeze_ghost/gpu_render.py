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
from scipy.signal import medfilt

from . import config as C
from . import timeline as TL
from .camera import apply, local_scale
from .gpu_lines import Cross, FastChain, _savgol, valid_track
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
    return dict(b=b, a=np.array([x["a"] for x in r]).astype(int), g=np.array([[x["gx"], x["gy"]] for x in r]),
                j=jsm, lat=np.array([x.get("lateral_hh", np.nan) for x in r]),
                lat_m=np.array([x.get("lateral_m", np.nan) for x in r]),
                fo_perp=np.array([x.get("footage_minus_official_perp_s", np.nan) for x in r]),
                vs=np.array([x.get("view_s", np.nan) for x in r]),
                fo=np.array([x["footage_minus_official_s"] for x in r]))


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


def ghost_trail(L, CA, t, s, W, H):
    """ghost ground points (frames up to s + 40) carried into base frame t; returns (pts, j) smoothed, by runs."""
    sel = np.nonzero((L["b"] >= s - TRAIL_FRAMES) & (L["b"] <= s + 40))[0]
    out = []
    for run in _runs(L["b"][sel].astype(int)):
        k = sel[run]
        pts = np.array([apply(CA(int(L["a"][i]), t), L["g"][i]) for i in k])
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


def plan(cmp, CA, CB, X, trA, trB, L, rows, nA, nB, W, H, f0, f1):
    """Pass 1: geometry for every output frame (no pixels)."""
    geo = {}
    for t in range(f0, f1 + 1):
        r = rows[t]
        s = int(np.clip(round(r["ghost_frame"]), 0, nB - 1))
        g = dict(t=t, s=s, tau=r["tau"], anchor=r["anchor_frame"], gap=r["gap_s"] if r["timed"] else None)
        hit = np.nonzero(L["b"] == s)[0]
        if s in trB and len(hit):
            i = hit[0]
            a_s = int(L["a"][i])
            M = CA(a_s, t) @ X(s, a_s)
            M /= M[2, 2]
            gt = ghost_trail(L, CA, t, s, W, H)
            q_foot = _at(gt, L["j"][i])
            q_off = _at(gt, r["anchor_frame"])
            hoof = apply(M, (trB[s]["hoof_x"], trB[s]["hoof_y"]))
            if q_foot is None:
                q_foot = hoof
            delta = (q_off - q_foot) if q_off is not None else np.array([np.nan, np.nan])
            g.update(M=M, hoof=hoof, delta=delta, official_on_line=q_off is not None, j_s=float(L["j"][i]),
                     scale=local_scale(M, (trB[s]["hoof_x"], trB[s]["hoof_y"])), gh=trB[s]["height"])
        geo[t] = g
    # the along correction: fill frames where the official point is off the traced line, then smooth
    ts = [t for t in geo if "M" in geo[t]]
    if ts:
        D = np.array([geo[t]["delta"] for t in ts])
        ok = ~np.isnan(D[:, 0])
        if ok.sum() >= 2:
            for c in range(2):
                D[:, c] = np.interp(ts, np.array(ts)[ok], D[ok, c])
            D = _savgol(D, 9)
        else:
            D[:] = 0.0
        for t, d in zip(ts, D):
            geo[t]["delta_s"] = d
    return geo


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


def panel(d, W, H, cmp, tau, gap, fonts):
    f_word, f_sup, f_cap, f_small, f_big = fonts
    b, g = cmp.base, cmp.ghost
    d.rectangle([0, 0, W, 132], fill=INK + (205,))
    d.text((34, 12), "racing", font=f_word, fill=WHITE + (255,))
    d.text((38 + d.textlength("racing", font=f_word), 8), "2", font=f_sup, fill=WHITE + (255,))
    d.text((36, 76), "GHOST OVERLAY  -  OFFICIAL SPLITS, ACTUAL LINES", font=f_cap, fill=MUTED + (255,))
    d.text((36, 100), cmp.title.upper(), font=f_cap, fill=MUTED + (255,))
    for lx, rr, ghost in ((560, b, False), (940, g, True)):
        d.line([(lx, 47), (lx + 30, 47)], fill=(BLUE if ghost else WHITE) + (255,), width=6)
        d.text((lx + 44, 30), rr.name, font=f_small, fill=WHITE + (255,))
        d.text((lx + 44, 58), rr.label + ("  -  ghost" if ghost else "  -  solid"), font=f_cap, fill=MUTED + (255,))
    total = min(b.splits.total_time, g.splits.total_time)
    if tau < 0:
        clk, sub = f"{tau:+.2f}s", "pre-start (extrapolated)"
    elif tau > total:
        clk, sub = f"{tau:.2f}s", "after the timed run"
    else:
        clk, sub = f"{tau:.2f}s", "official clock"
    d.text((1330, 20), "CLOCK", font=f_cap, fill=MUTED + (255,))
    d.text((1330, 42), clk, font=f_big, fill=WHITE + (255,))
    d.text((1330, 94), sub, font=f_cap, fill=MUTED + (255,))
    d.text((1590, 20), f"{g.name.upper()} GAP", font=f_cap, fill=MUTED + (255,))
    if gap is None:
        d.text((1590, 52), "-", font=f_small, fill=MUTED + (255,))
    else:
        word = "ahead" if gap < -0.005 else ("behind" if gap > 0.005 else "level")
        d.text((1590, 42), f"{abs(gap):.2f}s {word}", font=f_big, fill=BLUE + (255,))
    y = H - 150
    d.rectangle([0, y - 10, 560, H - 44], fill=INK + (190,))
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
    d.text((34, H - 30), "Gap from the official sale splits (constant speed between timing points). "
           "Running lines and ghost position across the track traced from the footage.", font=f_cap,
           fill=(230, 230, 225, 220))


def render(cmp, clips, work, scratch, out, frame_range=None):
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
    X = Cross(work / "cross.npz", CA, CB, trA, W, H)
    L = _read_lines(work / "lines.csv")
    geo = plan(cmp, CA, CB, X, trA, trB, L, rows, nA, nB, W, H, f0, f1)

    fonts = (_font(["CrimsonText-Bold.ttf", "DejaVuSerif-Bold.ttf"], 46), _font(["CrimsonText-Bold.ttf", "DejaVuSerif-Bold.ttf"], 28),
             _font(["Inter-SemiBold.otf", "DejaVuSans-Bold.ttf"], 15), _font(["Inter-Medium.otf", "DejaVuSans.ttf"], 20),
             _font(["Inter-Bold.otf", "DejaVuSans-Bold.ttf"], 40))
    f_tag, f_sub = _font(["Inter-Bold.otf", "DejaVuSans-Bold.ttf"], 30), _font(["Inter-Medium.otf", "DejaVuSans.ttf"], 19)
    need = {geo[t]["s"] for t in geo}
    gframes = {i: f for i, f in frames(gclip, min(need), max(need)) if i in need}
    gm_dir, bm_dir = scratch / "ghost" / "masks", scratch / "base" / "masks"

    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(cmp.fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    log, sheet, stills = [], [], {}
    still_at = {f0 + (f1 - f0) * k // 6 for k in range(7)} | {int(round(cmp.base.sync.frame))}
    for t, fr in frames(bclip, f0, f1):
        g = geo[t]
        canvas = fr.copy()
        bm = cv2.imread(str(mask_path(bm_dir, t)), 0)
        bmask = (bm > 127) if bm is not None else np.zeros((H, W), bool)
        # 1 running lines, painted on the turf (under the horses)
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dl = ImageDraw.Draw(lay)
        hb = trA_all[t]["height"] if t in trA_all else 200.0
        wid = int(np.clip(hb / 40, 3, 14))
        for pts, jj in base_trail(trA, CA, t, W, H):
            _poly(dl, pts, WHITE, wid, W, H, 215)
        gx = gy = gscale = np.nan
        if "M" in g:
            for pts, jj in ghost_trail(L, CA, t, g["s"], W, H):
                k = jj <= g["anchor"] + 0.5
                if k.sum() > 1:
                    _poly(dl, pts[k], BLUE, wid, W, H, 235)
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
        img = Image.alpha_composite(img, lay)
        canvas = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        canvas[bmask] = fr[bmask]
        # 2 the ghost: its own frame, registered, slid along its own line to the official distance
        if "M" in g:
            s = g["s"]
            T = np.array([[1, 0, g["delta_s"][0]], [0, 1, g["delta_s"][1]], [0, 0, 1.0]]) @ g["M"]
            gm = cv2.imread(str(mask_path(gm_dir, s)), 0)
            if gm is not None and s in gframes:
                gw = cv2.warpPerspective(gframes[s], T, (W, H), flags=cv2.INTER_LINEAR)
                mw = cv2.warpPerspective(cv2.GaussianBlur(gm, (0, 0), 1.6), T, (W, H)).astype(np.float32) / 255.0
                hoof = apply(T, (trB[s]["hoof_x"], trB[s]["hoof_y"])) if s in trB else g["hoof"] + g["delta_s"]
                gx, gy = hoof
                gscale = g["scale"]
                if t in trA_all and gy < trA_all[t]["hoof_y"]:  # ghost further from camera: base horse in front
                    mw[bmask] = 0.0
                al = (GHOST_ALPHA * mw)[..., None]
                canvas = (canvas * (1 - al) + gw * al).astype(np.uint8)
                edge = cv2.morphologyEx((mw > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
                canvas[edge] = (0.4 * canvas[edge] + 0.6 * np.array(BLUE[::-1])).astype(np.uint8)
        # 3 panel + tags
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        panel(d, W, H, cmp, g["tau"], g["gap"], fonts)
        if t in trA_all:
            r = trA_all[t]
            tag(d, (r["x0"] + r["x1"]) / 2, r["y0"], cmp.base.name.upper(), cmp.base.label, False, W, H, f_tag, f_sub)
        if not np.isnan(gx):
            sub = cmp.ghost.label + ("" if g["gap"] is None else
                                     f"  -  {abs(g['gap']):.2f}s {'ahead' if g['gap'] < 0 else 'behind'}")
            tag(d, gx, gy - g["gh"] * gscale, cmp.ghost.name.upper(), sub, True, W, H, f_tag, f_sub)
        img = Image.alpha_composite(img, ov).convert("RGB")
        frame_out = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        ff.stdin.write(frame_out.tobytes())
        if (t - f0) % 15 == 0:
            small = cv2.resize(frame_out, (480, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(small, str(t), (8, 262), 0, 0.7, (0, 0, 255), 2)
            sheet.append(small)
        if t in still_at:
            stills[t] = frame_out
        base_h = trA_all[t]["height"] if t in trA_all else np.nan
        log.append(dict(frame=t, tau=round(g["tau"], 4), ghost_frame=g["s"], gap_s="" if g["gap"] is None else round(g["gap"], 4),
                        anchor_frame=round(g["anchor"], 3), ghost_x=round(gx, 1), ghost_y=round(gy, 1),
                        ghost_scale=round(gscale, 4), ghost_h_px=round(g.get("gh", np.nan) * gscale, 1) if not np.isnan(gscale) else "",
                        base_h_px=round(base_h, 1), along_shift_px=round(float(np.hypot(*g["delta_s"])), 1) if "delta_s" in g else "",
                        official_on_line=int(g.get("official_on_line", False))))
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
    qa = qa_summary(log, X, L, cmp)
    Path(f"{stem}.qa.json").write_text(json.dumps(qa, indent=1))
    plots(L, log, cmp, f"{stem}_plots.png")
    return qa


def qa_summary(log, X, L, cmp):
    drawn = [r for r in log if r["ghost_x"] == r["ghost_x"]]
    ratio = np.array([r["ghost_h_px"] / r["base_h_px"] for r in drawn if r["ghost_h_px"] != "" and r["base_h_px"] == r["base_h_px"]])
    shift = np.array([r["along_shift_px"] / r["base_h_px"] for r in drawn if r["along_shift_px"] != "" and r["base_h_px"] == r["base_h_px"]])
    timed = [r for r in log if r["gap_s"] != ""]
    return dict(frames=len(log), ghost_drawn=len(drawn), ghost_missing_frames=[r["frame"] for r in log if r["ghost_x"] != r["ghost_x"]][:60],
                official_point_on_traced_line=int(sum(r["official_on_line"] for r in log)),
                ghost_to_base_height_ratio_p5_p50_p95=[round(float(np.percentile(ratio, q)), 3) for q in (5, 50, 95)] if len(ratio) else None,
                along_shift_hh_p50_p95_max=[round(float(np.percentile(shift, 50)), 3), round(float(np.percentile(shift, 95)), 3),
                                            round(float(shift.max()), 3)] if len(shift) else None,
                footage_minus_official_s_p10_p50_p90=[round(float(np.nanpercentile(L["fo"], q)), 3) for q in (10, 50, 90)],
                lateral_m_p10_p50_p90=[round(float(np.nanpercentile(L["lat_m"], q)), 3) for q in (10, 50, 90)],
                timed_frames=len(timed), cross=X.report())


def plots(L, log, cmp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    ax[0].plot(L["a"], L["lat_m"], ".", ms=3, color="#4a8cdc")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("ghost across the track\nfrom base line (m, approx.)")
    ax[1].plot(L["a"], L["fo"], ".", ms=3, color="#333", label="cross-track split (used)")
    ax[1].plot(L["a"], L["fo_perp"], ".", ms=2, color="#bbb", label="image-perpendicular split")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].legend(fontsize=8)
    ax[1].set_ylabel("footage minus official\nalong position (s)")
    ax[2].plot(L["a"], L["vs"], ".", ms=2, color="#333")
    ax[2].set_ylabel("view elevation sine s")
    fr = [r["frame"] for r in log]
    ax[3].plot(fr, [r["along_shift_px"] / r["base_h_px"] if r["along_shift_px"] != "" and r["base_h_px"] == r["base_h_px"] else np.nan
                    for r in log], color="#4a8cdc")
    ax[3].set_ylabel("along correction applied\n(base horse heights)")
    ax[3].set_xlabel(f"{cmp.base.name} clip frame (25 fps)")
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
    a = ap.parse_args(argv)
    cmp = C.load(a.config)
    print(json.dumps(render(cmp, a.clips, a.work / cmp.id, a.scratch, a.out, a.frames), indent=1))


if __name__ == "__main__":
    main()

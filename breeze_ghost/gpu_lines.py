"""GPU stages for the running-lines ghost overlay (Colab, CUDA).

The along-track gap still comes ONLY from the official splits. What this adds is the line each horse actually ran,
traced from the footage, so the ghost is drawn on the part of the track it really breezed on.

Both clips are shot from the same camera position (pan / tilt / zoom), so one homography maps a whole frame of one
clip onto a frame of the other, at every depth. Stages (each cached under WORK, rerun-safe):

  frames   every frame of both clips to JPEG (RoMa reads files)                    WORK/frames/{A,B}/f00000.jpg
  segment  YOLOv8x-seg horse + rider mask, ground point, height                    WORK/{base,ghost}/track.csv, masks
  steps    RoMa frame-to-frame homographies inside each clip, background only      WORK/{base,ghost}/camera.npz
  cross    RoMa registration ghost frame b -> base frame a at the same official distance, every STEP base frames;
           each registration is checked against its neighbours carried along both camera chains, so a lock on the
           wrong (identical) rail post is out-voted and replaced                   WORK/cross.npz, cross.csv
  lines    ghost ground point mapped into the base clip and projected onto the base horse's own path:
           lateral offset (the line) and the footage-vs-official along check      WORK/lines.csv
Usage: python -m breeze_ghost.gpu_lines CONFIG --clips DIR --work DIR [--stages frames,segment,steps,cross,lines]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from . import pairs as P
from .camera import Chain, apply, local_scale
from .video import frames, furniture_mask, info, mask_path, read_track

STATIC_FURNITURE = ((0.40, 0.80, 1.0, 1.0), (0.84, 0.0, 1.0, 0.17))


def project_model(Hm, model="similarity", W=1920, H=1080):
    """Least-squares projection of a homography onto a similarity / affine over the frame.

    The breeze camera is a long-lens pan / tilt / zoom head: frame to frame it is a similarity to well under a pixel,
    and the free perspective terms of an 8-dof fit are what make long chains drift (they compound through the zoom)."""
    if model == "homography" or np.isnan(Hm[0, 0]):
        return Hm
    g = _grid(W, H, 9, 5, 0.05)
    q = cv2.perspectiveTransform(g.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    if model == "affine":
        A = np.c_[g, np.ones(len(g))]
        sol = np.linalg.lstsq(A, q, rcond=None)[0]
        return np.r_[sol.T, [[0, 0, 1.0]]]
    # similarity: x' = a x - b y + tx, y' = b x + a y + ty
    A = np.zeros((2 * len(g), 4))
    A[0::2] = np.c_[g[:, 0], -g[:, 1], np.ones(len(g)), np.zeros(len(g))]
    A[1::2] = np.c_[g[:, 1], g[:, 0], np.zeros(len(g)), np.ones(len(g))]
    a, b, tx, ty = np.linalg.lstsq(A, q.reshape(-1), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1.0]])


class FastChain(Chain):
    """Chain with cumulative products: frame a -> frame b in O(1) after one pass."""

    def __init__(self, path: Path, model: str = "similarity"):
        super().__init__(path)
        n = self.n
        self.model = model
        self.P = np.zeros((n, 3, 3))
        self.P[0] = np.eye(3)
        for t in range(n - 1):
            M = project_model(self.step(self.start + t), model) @ self.P[t]
            self.P[t + 1] = M / M[2, 2]
        self.Pi = np.linalg.inv(self.P)

    def __call__(self, a: int, b: int) -> np.ndarray:
        a, b = int(np.clip(a - self.start, 0, self.n - 1)), int(np.clip(b - self.start, 0, self.n - 1))
        M = self.P[b] @ self.Pi[a]
        return M / M[2, 2]


# ---------------------------------------------------------------- frames
def dump_frames(clip: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, f in frames(clip):
        p = out / f"f{i:05d}.jpg"
        if not p.exists():
            cv2.imwrite(str(p), f, [cv2.IMWRITE_JPEG_QUALITY, 96])
        n += 1
    return n


def fpath(d: Path, i: int) -> Path:
    return d / f"f{i:05d}.jpg"


# ---------------------------------------------------------------- RoMa
class Matcher:
    def __init__(self, device="cuda", num=10000):
        from romatch import roma_outdoor
        self.roma = roma_outdoor(device=device, use_custom_corr=False)
        self.device, self.num = device, num

    def __call__(self, pa: Path, pb: Path, W: int, H: int):
        warp, cert = self.roma.match(str(pa), str(pb), device=self.device)
        m, c = self.roma.sample(warp, cert, num=self.num)
        ka, kb = self.roma.to_pixel_coordinates(m, H, W, H, W)
        return ka.cpu().numpy(), kb.cpu().numpy(), c.cpu().numpy()


def _keep(k, bad):
    H, W = bad.shape
    x = np.clip(k[:, 0].astype(int), 0, W - 1)
    y = np.clip(k[:, 1].astype(int), 0, H - 1)
    return ~bad[y, x]


def homography(match, pa, pb, bad_a, bad_b, W, H, thr=2.5):
    """H mapping a pixels -> b pixels from background correspondences; (H, inliers, rms) or (None, 0, nan)."""
    ka, kb, _ = match(pa, pb, W, H)
    keep = _keep(ka, bad_a) & _keep(kb, bad_b)
    ka, kb = ka[keep], kb[keep]
    if len(ka) < 30:
        return None, 0, float("nan")
    Hm, inl = cv2.findHomography(ka, kb, cv2.USAC_MAGSAC, thr, maxIters=10000, confidence=0.9999)
    if Hm is None:
        return None, 0, float("nan")
    inl = inl.ravel().astype(bool)
    q = cv2.perspectiveTransform(ka[inl].reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((q - kb[inl]) ** 2, 1))))
    return Hm / Hm[2, 2], int(inl.sum()), rms


def bad_mask(masks_dir: Path, i: int, W: int, H: int, dil=61) -> np.ndarray:
    """True where matching is not allowed: broadcast furniture and the (dilated) horse + rider."""
    bad = furniture_mask(W, H, STATIC_FURNITURE) == 0
    m = cv2.imread(str(mask_path(masks_dir, i)), 0)
    if m is not None:
        bad |= cv2.dilate(m, np.ones((dil, dil), np.uint8)) > 0
    return bad


# ---------------------------------------------------------------- steps
def steps(match, fdir: Path, masks: Path, out: Path, n: int, W: int, H: int, min_inliers=150) -> dict:
    """Chain-compatible camera.npz: H1[t] frame t -> t+1, H2[t] frame t -> t+2 (both RoMa, background only)."""
    H1 = np.full((n, 3, 3), np.nan)
    H2 = np.full((n, 3, 3), np.nan)
    inl = np.zeros(n, int)
    rms = np.full(n, np.nan)
    bad = {}
    getbad = lambda i: bad.setdefault(i, bad_mask(masks, i, W, H))
    t0 = time.time()
    for t in range(n - 1):
        Hm, c, r = homography(match, fpath(fdir, t), fpath(fdir, t + 1), getbad(t), getbad(t + 1), W, H)
        inl[t], rms[t] = c, r
        if Hm is not None and c >= min_inliers:
            H1[t] = Hm
        if t + 2 < n and (t % 2 == 0 or Hm is None or c < min_inliers):
            Hm2, c2, _ = homography(match, fpath(fdir, t), fpath(fdir, t + 2), getbad(t), getbad(t + 2), W, H)
            if Hm2 is not None and c2 >= min_inliers:
                H2[t] = Hm2
        bad.pop(t - 1, None)
        if t % 50 == 0:
            print(f"  steps {fdir.name} {t}/{n} inliers {c} rms {r:.2f} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out, start=0, H1=H1, H2=H2, inliers=inl, rms=rms)
    # loop check: H2 against H1 composed (pixels, at the frame centre region)
    errs = []
    for t in range(n - 2):
        if not (np.isnan(H1[t, 0, 0]) or np.isnan(H1[t + 1, 0, 0]) or np.isnan(H2[t, 0, 0])):
            errs.append(_disc(H1[t + 1] @ H1[t], H2[t], W, H))
    return dict(frames=n, failed_steps=int(np.isnan(H1[:-1, 0, 0]).sum()), median_inliers=float(np.median(inl[:-1])),
                median_rms=float(np.nanmedian(rms[:-1])), loop_err_px_median=float(np.median(errs)) if errs else None,
                loop_err_px_p99=float(np.percentile(errs, 99)) if errs else None)


def _grid(W, H, nx=7, ny=5, margin=0.15):
    xs = np.linspace(W * margin, W * (1 - margin), nx)
    ys = np.linspace(H * margin, H * (1 - margin), ny)
    return np.array([(x, y) for x in xs for y in ys], np.float64)


def _disc(Ha, Hb, W, H, pts=None):
    """max pixel disagreement of two homographies over a grid of points."""
    p = _grid(W, H) if pts is None else pts
    a = cv2.perspectiveTransform(p.reshape(-1, 1, 2), Ha).reshape(-1, 2)
    b = cv2.perspectiveTransform(p.reshape(-1, 1, 2), Hb).reshape(-1, 2)
    return float(np.max(np.linalg.norm(a - b, axis=1)))


# ---------------------------------------------------------------- cross-clip
def cross(match, cmp, fa: Path, fb: Path, ma: Path, mb: Path, nA: int, nB: int, W: int, H: int, step: int, out: Path):
    prs = [p for p in P.build(cmp, 0, nA - 1, step) if 0 <= p["b"] < nB]
    X = np.full((len(prs), 3, 3), np.nan)
    inl = np.zeros(len(prs), int)
    rms = np.full(len(prs), np.nan)
    t0 = time.time()
    for k, p in enumerate(prs):
        Hm, c, r = homography(match, fpath(fb, p["b"]), fpath(fa, p["a"]), bad_mask(mb, p["b"], W, H),
                              bad_mask(ma, p["a"], W, H), W, H, thr=3.0)
        inl[k], rms[k] = c, r
        if Hm is not None:
            X[k] = Hm
        if k % 20 == 0:
            print(f"  cross {k}/{len(prs)} A{p['a']} B{p['b']} inliers {c} rms {r:.2f} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out, a=np.array([p["a"] for p in prs]), b=np.array([p["b"] for p in prs]), X=X, inliers=inl,
                        rms=rms)
    return dict(pairs=len(prs), registered=int((~np.isnan(X[:, 0, 0])).sum()), median_inliers=float(np.median(inl)))


def cross_track(match, fa: Path, fb: Path, ma: Path, mb: Path, W: int, H: int, work: Path, CA, CB, trA: dict,
                scratch: Path, model="similarity", min_inliers=200, max_corr_hh=0.5) -> dict:
    """Track the cross-clip registration pair to pair instead of matching each pair cold.

    Cold matching fails where the two clips are at very different zoom on near-featureless turf (and can lock onto
    the wrong identical rail post). So: start from the best cold registration in the wide head-on shots (and,
    separately, in the wide going-away shots), predict the next pair through both camera chains, warp the ghost frame
    into the base frame with that prediction, and let RoMa measure only the small residual. A residual larger than
    max_corr_hh base-horse heights is treated as a wrong-post lock and refused (the prediction is kept). Forward and
    backward passes from the two anchors meet in the middle; their disagreement is the QA number for this stage."""
    z = np.load(work / "cross.npz")
    a, b, inl0 = z["a"].astype(int), z["b"].astype(int), z["inliers"]
    X0 = np.array([project_model(x, model, W, H) for x in z["X"]])
    n = len(a)
    tmp = scratch / "warped_b.jpg"

    def pts(k):
        t = trA.get(int(a[k]))
        if t is None:
            return _grid(W, H), 200.0
        h = t["height"]
        g = np.array([(t["hoof_x"] + dx * h, t["hoof_y"] + dy * h) for dx in (-1.5, 0, 1.5) for dy in (-1, -0.5, 0)])
        return np.clip(g, 0, [W - 1, H - 1]).astype(np.float64), h

    def refine(k, Xp):
        A = fpath(fa, int(a[k]))
        B = cv2.imread(str(fpath(fb, int(b[k]))))
        Bw = cv2.warpPerspective(B, Xp, (W, H))
        cv2.imwrite(str(tmp), Bw, [cv2.IMWRITE_JPEG_QUALITY, 96])
        cover = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Xp, (W, H))
        bad_w = cv2.erode(cover, np.ones((31, 31), np.uint8)) == 0
        mbk = cv2.imread(str(mask_path(mb, int(b[k]))), 0)
        if mbk is not None:
            bad_w |= cv2.dilate(cv2.warpPerspective(mbk, Xp, (W, H)), np.ones((61, 61), np.uint8)) > 0
        bad_w |= furniture_mask(W, H, STATIC_FURNITURE) == 0
        if (~bad_w).mean() < 0.08:
            return Xp, "no_overlap", 0, np.nan
        Hc, c, _ = homography(match, tmp, A, bad_w, bad_mask(ma, int(a[k]), W, H), W, H, thr=3.0)
        if Hc is None or c < min_inliers:
            return Xp, "pred", c, np.nan
        Hc = project_model(Hc, model, W, H)
        p, h = pts(k)
        corr = _disc(Hc, np.eye(3), W, H, p)
        if corr > max_corr_hh * h:
            return Xp, "refused", c, corr
        M = Hc @ Xp
        return M / M[2, 2], "ok", c, corr

    def run(k0, ks):
        Xs = {k0: X0[k0]}
        st = {k0: ("anchor", int(inl0[k0]), 0.0)}
        prev = k0
        for k in ks:
            Xp = CA(int(a[prev]), int(a[k])) @ Xs[prev] @ CB(int(b[k]), int(b[prev]))
            Xp /= Xp[2, 2]
            Xs[k], s_, c, corr = refine(k, Xp)
            st[k] = (s_, c, corr)
            prev = k
        return Xs, st

    # anchors: the best cold registrations in the wide shots at each end
    def best(lo, hi):
        cand = [k for k in range(n) if lo <= a[k] <= hi and not np.isnan(X0[k, 0, 0])]
        return max(cand, key=lambda k: inl0[k])
    kf, kb = best(60, 200), best(585, 10 ** 6)
    t0 = time.time()
    Xf1, sf1 = run(kf, range(kf + 1, n))
    Xf0, sf0 = run(kf, range(kf - 1, -1, -1))
    Xb0, sb0 = run(kb, range(kb - 1, -1, -1))
    Xb1, sb1 = run(kb, range(kb + 1, n))
    print(f"  cross_track {time.time() - t0:.0f}s", flush=True)
    XF = np.array([{**Xf0, **Xf1}[k] for k in range(n)])
    XB = np.array([{**Xb0, **Xb1}[k] for k in range(n)])
    SF, SB = {**sf0, **sf1}, {**sb0, **sb1}
    dis = np.array([_disc(XF[k], XB[k], W, H, pts(k)[0]) / pts(k)[1] for k in range(n)])
    np.savez_compressed(work / "cross_track.npz", a=a, b=b, XF=XF, XB=XB, disagree_hh=dis, kf=kf, kb=kb)
    with open(work / "cross_track.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "fwd_status", "fwd_inliers", "fwd_corr_px", "bwd_status", "bwd_inliers", "bwd_corr_px",
                    "fwd_vs_bwd_hh"])
        for k in range(n):
            w.writerow([a[k], b[k], *SF[k], *SB[k], round(float(dis[k]), 3)])
    cnt = lambda S, v: sum(1 for x in S.values() if x[0] == v)
    return dict(anchor_fwd_a=int(a[kf]), anchor_bwd_a=int(a[kb]), pairs=n,
                fwd={v: cnt(SF, v) for v in ("ok", "pred", "refused", "no_overlap")},
                bwd={v: cnt(SB, v) for v in ("ok", "pred", "refused", "no_overlap")},
                fwd_vs_bwd_hh_p50=float(np.median(dis)), fwd_vs_bwd_hh_p90=float(np.percentile(dis, 90)),
                fwd_vs_bwd_hh_max=float(dis.max()))


class Cross:
    """Consensus cross-clip registration, ghost frame b -> base frame a, for any (a, b)."""

    def __init__(self, path: Path, CA: Chain, CB: Chain, trackA: dict, W: int, H: int, window=40, min_inliers=300,
                 model="similarity"):
        z = np.load(path)
        self.a, self.b, self.X, self.inl = z["a"], z["b"], z["X"].copy(), z["inliers"]
        for k in range(len(self.X)):
            self.X[k] = project_model(self.X[k], model, W, H)
        trk = Path(path).with_name("cross_track.npz")
        self.tracked = trk.exists()
        if self.tracked:  # tracked registrations replace the cold ones; all pairs usable, no voting needed
            t = np.load(trk)
            self.X = t["XF"].copy()
            self.inl = np.full(len(self.X), 10 ** 6)
        self.CA, self.CB, self.W, self.H = CA, CB, W, H
        n = len(self.a)
        ok = ~np.isnan(self.X[:, 0, 0]) & (self.inl >= min_inliers)
        # agreement threshold per pair: a quarter of the base horse's height, at least 12 px
        thr = np.array([max(12.0, 0.25 * trackA.get(int(a), {}).get("height", 48.0)) for a in self.a])
        pts = [self._pts(int(a), trackA) for a in self.a]
        E = np.full((n, n), np.inf)
        for m in range(n):
            if not ok[m]:
                continue
            for k in range(max(0, m - window), min(n, m + window + 1)) if not self.tracked else ():
                if k != m and ok[k]:
                    E[m, k] = _disc(self.transport(k, int(self.a[m]), int(self.b[m])), self.X[m], W, H, pts[m])
        self.E = E
        acc = ok.copy()
        for _ in range(0 if self.tracked else 5):  # iterate: support counted among accepted neighbours only
            sup = np.array([(E[m, acc] < thr[m]).sum() for m in range(n)])
            tot = np.array([np.isfinite(E[m, acc]).sum() for m in range(n)])
            new = ok & (sup >= np.maximum(2, 0.5 * tot))
            if (new == acc).all():
                break
            acc = new
        if self.tracked:
            sup = tot = np.zeros(n, int)
        self.ok, self.acc, self.support, self.total, self.thr = ok, acc, sup, tot, thr
        self.acc_idx = np.nonzero(acc)[0]
        if len(self.acc_idx) == 0:
            raise RuntimeError("no cross-clip registration survived the consistency check")

    def _pts(self, a, trackA):
        t = trackA.get(a)
        if t is None:
            return _grid(self.W, self.H)
        cx, cy, h = t["hoof_x"], t["hoof_y"], t["height"]
        g = np.array([(cx + dx * h, cy + dy * h) for dx in (-1.5, 0, 1.5) for dy in (-1, -0.5, 0, 0.5)])
        return np.clip(g, 0, [self.W - 1, self.H - 1]).astype(np.float64)

    def transport(self, k, a, b):
        """pair k's registration carried to (ghost frame b -> base frame a)."""
        return self.CA(int(self.a[k]), a) @ self.X[k] @ self.CB(b, int(self.b[k]))

    def __call__(self, b, a):
        """ghost frame b -> base frame a: the two accepted pairs either side (by ghost frame) carried to (b, a) along
        both camera chains and blended linearly, so the registration has no steps where the nearest pair changes."""
        bb = self.b[self.acc_idx]
        i = int(np.searchsorted(bb, b))
        if i <= 0 or i >= len(bb):
            k = self.acc_idx[0 if i <= 0 else -1]
            Hm = self.transport(k, a, b)
            return Hm / Hm[2, 2]
        k0, k1 = self.acc_idx[i - 1], self.acc_idx[i]
        w = float((b - self.b[k0]) / max(self.b[k1] - self.b[k0], 1e-9))
        H0, H1 = self.transport(k0, a, b), self.transport(k1, a, b)
        Hm = (1 - w) * H0 / H0[2, 2] + w * H1 / H1[2, 2]
        return Hm / Hm[2, 2]

    def report(self):
        n = len(self.a)
        return dict(pairs=n, registered=int(self.ok.sum()), accepted=int(self.acc.sum()),
                    rejected_as_inconsistent=int((self.ok & ~self.acc).sum()),
                    rejected_frames=[int(self.a[m]) for m in range(n) if self.ok[m] and not self.acc[m]])


# ---------------------------------------------------------------- lines
def _savgol(x, w):
    from scipy.signal import savgol_filter
    x = np.asarray(x, float)
    w = min(w, len(x) - (1 - len(x) % 2))
    return savgol_filter(x, w, 2, axis=0) if w >= 5 else x


def valid_track(tr: dict, W: int, H: int, plate: bool = False) -> dict:
    """Drop detections touching the frame edge or the lot caption (ground point not seen). plate=True uses the
    caption plate's own top (0.815 H, right of 0.45 W) instead of the broad legacy box (0.80 H, right of 0.40 W)."""
    out = {}
    for i, r in tr.items():
        if r["x0"] <= 2 or r["x1"] >= W - 3 or r["y1"] >= H - 3 or r["y0"] <= 2 or r["height"] < 20:
            continue
        # the legacy box also drops hooves visibly above the plate (Libertango's gallop out, ghost frames 642-678)
        if plate and r["hoof_y"] > 0.815 * H - 4 and r["hoof_x"] > 0.45 * W:
            continue
        if not plate and r["hoof_y"] > 0.80 * H and r["hoof_x"] > 0.40 * W:
            continue
        out[i] = r
    return out


def base_path_in(a: int, CA: Chain, trA: dict, half=60, smooth=13):
    """Base horse ground points of frames a-half..a+half mapped into base frame a, smoothed along the path."""
    js = [j for j in range(a - half, a + half + 1) if j in trA]
    if len(js) < 8:
        return None, None, None
    pts = np.array([apply(CA(j, a), (trA[j]["hoof_x"], trA[j]["hoof_y"])) for j in js])
    hs = np.array([trA[j]["height"] * local_scale(CA(j, a), (trA[j]["hoof_x"], trA[j]["hoof_y"])) for j in js])
    js = np.array(js, float)
    # robust: median filter then Savitzky-Golay along the path
    from scipy.signal import medfilt
    pts = np.c_[medfilt(pts[:, 0], 5), medfilt(pts[:, 1], 5)]
    return js, _savgol(pts, smooth), _savgol(hs, smooth)


def project(js, path, hs, q):
    """Nearest point of a polyline to q: (fractional frame j*, signed lateral px, height there)."""
    best = None
    for i in range(len(js) - 1):
        p0, p1 = path[i], path[i + 1]
        d = p1 - p0
        L2 = float(d @ d)
        if L2 < 1e-9:
            continue
        u = float(np.clip((q - p0) @ d / L2, 0, 1))
        foot = p0 + u * d
        dist = float(np.linalg.norm(q - foot))
        if best is None or dist < best[0]:
            cr = d[0] * (q - p0)[1] - d[1] * (q - p0)[0]
            best = (dist, js[i] + u * (js[i + 1] - js[i]), np.sign(cr) * dist, hs[i] + u * (hs[i + 1] - hs[i]), u, i)
    if best is None:
        return None
    dist, jstar, lat, h, u, i = best
    end = (i == 0 and u == 0) or (i == len(js) - 2 and u == 1)
    return jstar, lat, h, end


GROUND_FIT: dict = {}
HORSE_M = 2.4   # hoof to jockey's helmet at the gallop, metres: an ASSUMED scale, used only for the ground geometry


def ground_geometry(cmp, CA, trA: dict, nA: int, half=12) -> dict:
    """Per base frame j: the image direction of a cross-track step on the turf.

    Long-lens camera, no roll: a ground direction (right r, forward v) images as k * (r, -s v), with k px per metre
    at the horse's depth and s the sine of the camera's elevation angle. The base horse's image velocity gives the
    track direction u and, with the official speed and k = horse height / HORSE_M, its foreshortening R = |u| / k;
    then s^2 = uy^2 / (1/R^2 - ux^2) and the cross-track direction images as (uy, -s^2 ux). In a head-on view that is
    image-horizontal, in a side-on view image-vertical; in between it is NOT perpendicular to the path in the image,
    which is why an image-perpendicular split of along / across is wrong on the oblique parts of the run."""
    from scipy.signal import savgol_filter
    raw = {}
    for j in range(nA):
        if j not in trA:
            continue
        ks = [i for i in range(j - half, j + half + 1) if i in trA]
        if len(ks) < half:
            continue
        P = np.array([apply(CA(i, j), (trA[i]["hoof_x"], trA[i]["hoof_y"])) for i in ks])
        t = np.array(ks, float) - j
        vx, vy = np.polyfit(t, P[:, 0], 1)[0], np.polyfit(t, P[:, 1], 1)[0]   # px per frame, frame j coords
        sp = float(np.hypot(vx, vy))
        v = cmp.base.splits.speed(cmp.base.sync.tau(j))
        k = trA[j]["height"] / HORSE_M
        if sp < 1e-6 or v <= 0:
            continue
        raw[j] = (vx / sp, vy / sp, sp * cmp.fps / (v * k))
    js = np.array(sorted(raw))
    U = np.array([raw[j] for j in js])
    w = min(25, len(js) - (1 - len(js) % 2))
    R = savgol_filter(U[:, 2], w, 2) if w >= 5 else U[:, 2]
    # s is only measurable where the path is oblique in the image; near side-on (path ~horizontal, R ~1) the ratio is
    # 0/0. So fit the physical model s = h / dist, dist = sqrt(d0^2 + (x - x0)^2) (camera h metres up, d0 metres
    # from the line of running, closest at official distance x0) to the well-conditioned frames and use it everywhere.
    from scipy.optimize import least_squares
    x = np.array([cmp.base.splits.dist(cmp.base.sync.tau(j)) for j in js])
    den = 1.0 / np.clip(R, 0.02, 0.999) ** 2 - U[:, 0] ** 2
    good = (np.abs(U[:, 1]) > 0.05) & (R < 0.85) & (den > 0.02)
    s_raw = np.sqrt(np.clip(U[:, 1] ** 2 / np.maximum(den, 1e-9), 1e-6, 1.0))
    f = lambda p: np.log(p[0] / np.sqrt(p[1] ** 2 + (x[good] - p[2]) ** 2)) - np.log(s_raw[good])
    x_side = float(x[np.argmax(R)])
    fit = least_squares(f, [5.0, 60.0, x_side], bounds=([0.1, 2.0, -500.0], [200.0, 2000.0, 1500.0]), loss="soft_l1")
    h_cam, d0, x0 = fit.x
    s_model = h_cam / np.sqrt(d0 ** 2 + (x - x0) ** 2)
    GROUND_FIT.update(camera_height_m=round(float(h_cam), 2), line_distance_m=round(float(d0), 1),
                      closest_at_official_m=round(float(x0), 1), frames_used=int(good.sum()),
                      log_s_rms=round(float(np.sqrt(np.mean(fit.fun ** 2))), 3))
    out = {}
    for j, (ux, uy, _), r, sm in zip(js, U, R, s_model):
        r = float(np.clip(r, 0.02, 0.999))
        s2 = float(np.clip(sm * sm, 0.002 ** 2, 1.0))
        c = np.array([uy, -s2 * ux])
        c /= np.linalg.norm(c)
        sq = np.sqrt(s2)
        N = np.sqrt(ux * ux + uy * uy / s2)
        a_r, a_v = ux / N, -uy / (sq * N)
        out[int(j)] = dict(u=np.array([ux, uy]), c=c, R=r, s=float(sq), cross_scale=float(np.sqrt(a_v ** 2 + s2 * a_r ** 2)))
    return out


def project_cross(js, path, hs, geo, q, a_hint):
    """Where the cross-track line through the ghost point q meets the base path: (j*, lateral metres, end flag)."""
    f = []
    for i, j in enumerate(js):
        g = geo.get(int(round(j)))
        v = q - path[i]   # 2D cross product (numpy 2 refuses np.cross on 2-vectors)
        f.append(np.nan if g is None else float(v[0] * g["c"][1] - v[1] * g["c"][0]))
    f = np.array(f)
    roots = []
    for i in range(len(js) - 1):
        if np.isfinite(f[i]) and np.isfinite(f[i + 1]) and f[i] * f[i + 1] <= 0 and f[i] != f[i + 1]:
            u = f[i] / (f[i] - f[i + 1])
            roots.append((js[i] + u * (js[i + 1] - js[i]), i, u))
    if not roots:
        return None
    jstar, i, u = min(roots, key=lambda r: abs(r[0] - a_hint))
    foot = path[i] + u * (path[i + 1] - path[i])
    h = hs[i] + u * (hs[i + 1] - hs[i])
    g = geo[int(round(jstar))] if int(round(jstar)) in geo else geo[int(round(js[i]))]
    lat_px = float((q - foot) @ g["c"])
    lat_m = lat_px / ((h / HORSE_M) * g["cross_scale"]) if h > 1 else np.nan
    end = (i == 0 and u == 0) or (i == len(js) - 2 and u == 1)
    return jstar, lat_px, lat_m, h, end


def lines(cmp, CA: Chain, CB: Chain, X: Cross, trA: dict, trB: dict, nA: int, nB: int, out: Path) -> dict:
    """Per ghost frame b: its ground point in base frame a (same official distance), located against the base path
    along the cross-track direction of the turf (ground_geometry), plus the old image-perpendicular split for QA."""
    b_, g_ = cmp.base, cmp.ghost
    geo = ground_geometry(cmp, CA, trA, nA)
    rows = []
    for b in range(nB):
        if b not in trB:
            continue
        a_off = b_.sync.frame_of(b_.splits.time_at(g_.splits.dist(g_.sync.tau(b))))
        a = int(round(a_off))
        if not (0 <= a < nA) or a not in geo:
            continue
        js, path, hs = base_path_in(a, CA, trA)
        if js is None:
            continue
        Xb = X(b, a)
        q = apply(Xb, (trB[b]["hoof_x"], trB[b]["hoof_y"]))
        pr = project_cross(js, path, hs, geo, q, a_off)
        pp = project(js, path, hs, q)
        if pr is None or pp is None:
            continue
        jstar, lat_px, lat_m, h, end = pr
        ga = geo[a]
        rows.append(dict(b=b, a=a, a_official=round(a_off, 3), gx=round(q[0], 2), gy=round(q[1], 2),
                         j_star=round(jstar, 3), lateral_px=round(lat_px, 2), lateral_m=round(lat_m, 3),
                         base_height_px=round(h, 2), lateral_hh=round(pp[1] / h, 4) if h > 1 else "",
                         ghost_scale=round(local_scale(Xb, q), 4),
                         footage_minus_official_s=round((jstar - a_off) / cmp.fps, 4),
                         footage_minus_official_perp_s=round((pp[0] - a_off) / cmp.fps, 4),
                         view_R=round(ga["R"], 4), view_s=round(ga["s"], 4), path_end=int(end or pp[3])))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    inner = [r for r in rows if not r["path_end"]]
    fo = np.array([r["footage_minus_official_s"] for r in inner])
    lm = np.array([r["lateral_m"] for r in inner], float)
    sv = np.array([r["view_s"] for r in inner])
    pct = lambda x: [round(float(np.nanpercentile(x, q)), 3) for q in (10, 50, 90)] if len(x) else None
    return dict(ground_fit=dict(GROUND_FIT), ghost_frames=len(rows), interior=len(inner), footage_minus_official_s_p10_p50_p90=pct(fo),
                lateral_m_p10_p50_p90=pct(lm), view_s_p10_p50_p90=pct(sv))


# ---------------------------------------------------------------- driver
def fetch_clips(clips: Path, base_zip_id: str, base_member: str, ghost_id: str):
    import zipfile
    import gdown
    clips.mkdir(parents=True, exist_ok=True)
    if not (clips / "sb.mp4").exists():
        z = clips / "base.zip"
        gdown.download(id=base_zip_id, output=str(z), quiet=False)
        with zipfile.ZipFile(z) as zf:
            n = [x for x in zf.namelist() if base_member in x][0]
            (clips / "sb.mp4").write_bytes(zf.read(n))
    if not (clips / "lib.mp4").exists():
        gdown.download(id=ghost_id, output=str(clips / "lib.mp4"), quiet=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="cache dir (put it on Drive so reruns skip stages)")
    ap.add_argument("--scratch", type=Path, default=Path("/content/r2/scratch"), help="local dir for frames + masks")
    ap.add_argument("--stages", default="frames,segment,steps,cross,track,lines")  # "render" is ignored here (gpu_render)
    ap.add_argument("--cross-step", type=int, default=3)
    ap.add_argument("--weights", default="yolov8x-seg.pt")
    ap.add_argument("--force", default="", help="comma list of stages to redo")
    ap.add_argument("--cold-from", type=int, help="lines: use gpu_cold direct registrations from this base frame on "
                    "(the same registration gpu_render --cold-from draws the ghost with)")
    ap.add_argument("--plate", action="store_true", help="lines: ghost hooves dropped only under the caption plate")
    ap.add_argument("--lines-out", default="lines.csv", help="lines: output file name in the work dir")
    ap.add_argument("--fetch", nargs=3, metavar=("BASE_ZIP_ID", "BASE_MEMBER", "GHOST_ID"))
    a = ap.parse_args(argv)
    cmp = C.load(a.config)
    stages, force = set(a.stages.split(",")), set(filter(None, a.force.split(",")))
    if a.fetch:
        fetch_clips(a.clips, *a.fetch)
    ca, cb = cmp.clip_path(cmp.base, a.clips), cmp.clip_path(cmp.ghost, a.clips)
    nA, W, H, _ = info(ca)
    nB = info(cb)[0]
    work = a.work / cmp.id
    work.mkdir(parents=True, exist_ok=True)
    fa, fb = a.scratch / "frames" / "A", a.scratch / "frames" / "B"
    rep_p = work / "report.json"
    rep = json.loads(rep_p.read_text()) if rep_p.exists() else {}

    def save():
        rep_p.write_text(json.dumps(rep, indent=1))

    if "frames" in stages:
        rep["frames"] = dict(A=dump_frames(ca, fa), B=dump_frames(cb, fb), W=W, H=H)
        print("frames", rep["frames"])
    for role, clip in (("base", ca), ("ghost", cb)):
        d = work / role
        local = a.scratch / role
        if "segment" in stages and ("segment" in force or not (d / "track.csv").exists()
                                    or not (local / "masks").exists()):
            from . import segment
            n, found = segment.run(clip, local, a.weights)
            d.mkdir(parents=True, exist_ok=True)
            (d / "track.csv").write_bytes((local / "track.csv").read_bytes())
            rep[f"segment_{role}"] = dict(frames=n, horse_found=found)
            print("segment", role, n, found)
            save()
    match = None
    if {"steps", "cross", "track"} & stages:
        match = Matcher()
    for role, fdir, n in (("base", fa, nA), ("ghost", fb, nB)):
        out = work / role / "camera.npz"
        if "steps" in stages and ("steps" in force or not out.exists()):
            rep[f"steps_{role}"] = steps(match, fdir, a.scratch / role / "masks", out, n, W, H)
            print("steps", role, rep[f"steps_{role}"])
            save()
    if "cross" in stages and ("cross" in force or not (work / "cross.npz").exists()):
        rep["cross_raw"] = cross(match, cmp, fa, fb, a.scratch / "base" / "masks", a.scratch / "ghost" / "masks",
                                 nA, nB, W, H, a.cross_step, work / "cross.npz")
        print("cross", rep["cross_raw"])
        save()
    if "track" in stages and ("track" in force or not (work / "cross_track.npz").exists()):
        CA, CB = FastChain(work / "base" / "camera.npz"), FastChain(work / "ghost" / "camera.npz")
        trA = valid_track(read_track(work / "base" / "track.csv"), W, H)
        match = match or Matcher()
        rep["cross_track"] = cross_track(match, fa, fb, a.scratch / "base" / "masks", a.scratch / "ghost" / "masks",
                                         W, H, work, CA, CB, trA, a.scratch)
        print("cross_track", rep["cross_track"])
        save()
    if "lines" in stages:
        CA, CB = FastChain(work / "base" / "camera.npz"), FastChain(work / "ghost" / "camera.npz")
        trA = valid_track(read_track(work / "base" / "track.csv"), W, H)
        # ghost hooves: the plate's own top (base track and ground fit unchanged)
        trB = valid_track(read_track(work / "ghost" / "track.csv"), W, H, plate=a.plate)
        X = Cross(work / "cross.npz", CA, CB, trA, W, H)
        rep["cross"] = X.report()
        with open(work / "cross.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["a", "b", "inliers", "support", "neighbours", "accepted"])
            for m in range(len(X.a)):
                w.writerow([int(X.a[m]), int(X.b[m]), int(X.inl[m]), int(X.support[m]), int(X.total[m]), int(X.acc[m])])
        X_used = X
        if a.cold_from is not None and (work / "cold" / "cross.npz").exists():
            Xc = Cross(work / "cold" / "cross.npz", CA, CB, trA, W, H, min_inliers=1500)
            X_used = lambda b, aa, _X=X, _Xc=Xc, _f=a.cold_from: _Xc(b, aa) if aa >= _f else _X(b, aa)
        rep["lines"] = lines(cmp, CA, CB, X_used, trA, trB, nA, nB, work / a.lines_out)
        print("cross", rep["cross"])
        print("lines", rep["lines"])
        save()
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

"""Segment horse + jockey in every frame of a clip with YOLOv8-seg and track one horse through the clip.

Writes OUT/masks/mNNNNN.png (255 = horse and jockey) and OUT/track.csv with, per frame, the box, the ground point
(hoof_x = mean x of the lowest 15% of mask pixels, hoof_y = 99th percentile y) and the mask height in pixels.
Frames with no horse found have empty fields: they are interpolated downstream, never invented here.
Usage: python -m breeze_ghost.segment CLIP.mp4 OUTDIR [--weights yolov8m-seg.pt] [--frames 0 650]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from .video import TRACK_COLS, frames, mask_path

HORSE, PERSON = 17, 0


def pick(result, prev, w, h):
    """Horse mask (with its rider) closest to the previous horse; None if no horse."""
    if result.masks is None or not len(result.boxes):
        return None, prev
    cls = result.boxes.cls.cpu().numpy().astype(int)
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    ms = result.masks.data.cpu().numpy()
    horses = [k for k in range(len(cls)) if cls[k] == HORSE]
    if not horses:
        return None, prev
    ref = prev if prev is not None else (w / 2, h / 2)

    def score(k):
        x0, y0, x1, y1 = xyxy[k]
        return -np.hypot((x0 + x1) / 2 - ref[0], (y0 + y1) / 2 - ref[1]) / w + 0.3 * conf[k]

    k = max(horses, key=score)
    x0, y0, x1, y1 = xyxy[k]
    bw, bh = x1 - x0, y1 - y0
    m = np.zeros((h, w), np.uint8)
    m[ms[k] > 0.5] = 255
    for j in range(len(cls)):  # rider: a person centred over the horse's back
        if cls[j] != PERSON:
            continue
        px0, py0, px1, py1 = xyxy[j]
        pcx, pcy = (px0 + px1) / 2, (py0 + py1) / 2
        if x0 - 0.1 * bw < pcx < x1 + 0.1 * bw and y0 - 1.2 * bh < pcy < y0 + 0.6 * bh and py1 > y0 - 0.1 * bh:
            m[ms[j] > 0.5] = 255
    return m, ((x0 + x1) / 2, (y0 + y1) / 2)


def ground_point(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    low = ys >= np.percentile(ys, 85)
    return dict(x0=xs.min(), y0=ys.min(), x1=xs.max(), y1=ys.max(), hoof_x=float(xs[low].mean()),
                hoof_y=float(np.percentile(ys, 99)), height=float(np.percentile(ys, 99) - ys.min()))


def run(clip: Path, out: Path, weights: str, start=0, stop=None, imgsz=1280, device=None) -> tuple[int, int]:
    from ultralytics import YOLO

    model = YOLO(weights)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    rows, prev, n = [], None, 0
    for i, fr in frames(clip, start, stop):
        h, w = fr.shape[:2]
        r = model.predict(fr, imgsz=imgsz, conf=0.15, classes=[PERSON, HORSE], retina_masks=True, verbose=False,
                          device=device)[0]
        m, prev = pick(r, prev, w, h)
        if m is None:
            m = np.zeros((h, w), np.uint8)
        cv2.imwrite(str(mask_path(out / "masks", i)), m)
        g = ground_point(m)
        rows.append({"frame": i, **({k: round(float(v), 2) for k, v in g.items()} if g else {})})
        n += 1
    with open(out / "track.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=TRACK_COLS)
        wr.writeheader()
        wr.writerows(rows)
    found = sum(1 for r in rows if "x0" in r)
    return n, found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights", default="yolov8m-seg.pt")
    ap.add_argument("--frames", nargs=2, type=int, default=(0, None))
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    n, found = run(a.clip, a.out, a.weights, a.frames[0], a.frames[1], device=a.device)
    print(f"{a.clip.name}: {n} frames, horse found in {found}, missing {n - found}")


if __name__ == "__main__":
    main()

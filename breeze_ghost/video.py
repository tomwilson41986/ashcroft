"""Small video helpers shared by the stages."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

# Broadcast furniture to ignore when matching backgrounds, as fractions of the frame (x0, y0, x1, y1).
# Tattersalls breeze clips: lot caption bottom right, logo top right.
DEFAULT_FURNITURE = ((0.40, 0.80, 1.0, 1.0), (0.84, 0.0, 1.0, 0.17))


def frames(path: Path, start: int = 0, stop: int | None = None):
    """Yield (index, BGR frame) reading sequentially (seeking in MP4 can land on the wrong frame)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    i = 0
    try:
        while True:
            ok, f = cap.read()
            if not ok or (stop is not None and i > stop):
                break
            if i >= start:
                yield i, f
            i += 1
    finally:
        cap.release()


def info(path: Path) -> tuple[int, int, int, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    out = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
           int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), float(cap.get(cv2.CAP_PROP_FPS)))
    cap.release()
    return out


def furniture_mask(w: int, h: int, boxes=DEFAULT_FURNITURE) -> np.ndarray:
    """uint8 mask, 255 where the background may be matched."""
    m = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[int(h * y0):int(h * y1), int(w * x0):int(w * x1)] = 0
    return m


TRACK_COLS = ["frame", "x0", "y0", "x1", "y1", "hoof_x", "hoof_y", "height"]


def read_track(path: Path) -> dict[int, dict]:
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["x0"] != "":
                out[int(r["frame"])] = {k: float(r[k]) for k in TRACK_COLS[1:]}
    return out


def mask_path(d: Path, k: int) -> Path:
    return d / f"m{k:05d}.png"

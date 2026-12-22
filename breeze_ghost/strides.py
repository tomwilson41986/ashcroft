"""Stride figures for the overlay, from hand-counted marks (one mark per stride, same phase, frame numbers in each
horse's own clip). Nothing is estimated beyond linear interpolation between marks.

- count(frame): strides completed since the clip's first mark, fractional between marks.
- strides since the official start: count(now) - count(start frame on the official clock).
- rate: strides per second over the last `n` completed strides (marks at or before now).
- section stride length: official section distance x `dist_scale` / strides counted inside the section."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def read_marks(path: str | Path) -> np.ndarray:
    with open(path) as f:
        fr = np.array([float(r["frame"]) for r in csv.DictReader(f)])
    if len(fr) < 2 or np.any(np.diff(fr) <= 0):
        raise ValueError(f"{path}: marks must be at least 2 and strictly increasing")
    return fr


@dataclass(frozen=True)
class Strides:
    marks: np.ndarray     # frames, own clip
    fps: float

    def count(self, frame: float) -> float:
        """Fractional strides since the first mark; NaN outside the marked span."""
        m = self.marks
        if frame < m[0] or frame > m[-1]:
            return float("nan")
        return float(np.interp(frame, m, np.arange(len(m), dtype=float)))

    def between(self, f0: float, f1: float) -> float:
        return self.count(f1) - self.count(f0)

    def rate(self, frame: float, n: int = 3) -> float:
        """Strides per second over the last n completed strides at `frame`; NaN if fewer than n+1 marks so far."""
        k = int(np.searchsorted(self.marks, frame, side="right"))
        if k < n + 1:
            return float("nan")
        return n * self.fps / float(self.marks[k - 1] - self.marks[k - 1 - n])


def sections(splits, sync, st: Strides, dist_scale: float, pairs=((1, 2), (2, 4), (4, 5))):
    """[(k0, k1, strides, avg_stride_m)] for knot pairs of the official splits; avg uses distance x dist_scale."""
    out = []
    for k0, k1 in pairs:
        n = st.between(sync.frame_of(float(splits.t_knots[k0])), sync.frame_of(float(splits.t_knots[k1])))
        d = float(splits.d_knots[k1] - splits.d_knots[k0]) * dist_scale
        out.append((k0, k1, n, d / n if n > 0 else float("nan")))
    return out

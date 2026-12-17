"""Official breeze timing: distance-time profile per horse and the clip <-> official clock sync.

Everything here comes from the official splits. Between timing points speed is taken as constant (linear distance
in time), so positions are exact at the timing points and interpolated between them. Before the timed start and
after the last timing point the first / last segment speed is extrapolated; callers mark those spans as "no data".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Splits:
    """One horse's official splits.

    seg_dist: metres per timed segment (e.g. 10, 192.9, 10, 195.4, 73.5 from RAW(2 CALC) row 1).
    seg_time: seconds per segment (RAW(1) SEC1..SEC5 for the lot).
    points:   names of the timing points at each knot, len(seg_dist) + 1 (first is the timed start).
    """

    lot: str
    name: str
    seg_dist: tuple[float, ...]
    seg_time: tuple[float, ...]
    points: tuple[str, ...]
    source: str = ""
    d_knots: np.ndarray = field(init=False, repr=False, compare=False)
    t_knots: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if len(self.seg_dist) != len(self.seg_time):
            raise ValueError(f"lot {self.lot}: {len(self.seg_dist)} distances but {len(self.seg_time)} times")
        if len(self.points) != len(self.seg_dist) + 1:
            raise ValueError(f"lot {self.lot}: need {len(self.seg_dist) + 1} timing point names")
        if any(t <= 0 for t in self.seg_time) or any(d <= 0 for d in self.seg_dist):
            raise ValueError(f"lot {self.lot}: segment times and distances must be positive")
        object.__setattr__(self, "d_knots", np.concatenate([[0.0], np.cumsum(self.seg_dist)]))
        object.__setattr__(self, "t_knots", np.concatenate([[0.0], np.cumsum(self.seg_time)]))

    def point_index(self, name: str) -> int:
        return self.points.index(name)

    def time_at(self, d: float) -> float:
        """Official time (s from the timed start) at distance d (m); extrapolated outside the timed run."""
        T, D = self.t_knots, self.d_knots
        if d <= D[0]:
            return float(T[0] + (d - D[0]) * (T[1] - T[0]) / (D[1] - D[0]))
        if d >= D[-1]:
            return float(T[-1] + (d - D[-1]) * (T[-1] - T[-2]) / (D[-1] - D[-2]))
        return float(np.interp(d, D, T))

    def dist(self, t: float) -> float:
        """Metres from the timed start at official time t; extrapolated outside the timed run."""
        T, D = self.t_knots, self.d_knots
        if t <= T[0]:
            return float(D[0] + (t - T[0]) * (D[1] - D[0]) / (T[1] - T[0]))
        if t >= T[-1]:
            return float(D[-1] + (t - T[-1]) * (D[-1] - D[-2]) / (T[-1] - T[-2]))
        return float(np.interp(t, T, D))

    def speed(self, t: float) -> float:
        """m/s in the segment containing official time t."""
        T, D = self.t_knots, self.d_knots
        k = int(np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2))
        return float((D[k + 1] - D[k]) / (T[k + 1] - T[k]))

    @property
    def total_time(self) -> float:
        return float(self.t_knots[-1])


@dataclass(frozen=True)
class ClipSync:
    """Locks a clip's frame numbers to the official clock.

    The nose crosses timing point `point` at (fractional) clip frame `frame`. Official time there is the horse's own
    cumulative split to that point, so tau(frame) = t_knot[point] + (frame - sync_frame) / fps.
    """

    splits: Splits
    point: str
    frame: float
    fps: float

    @property
    def t_sync(self) -> float:
        return float(self.splits.t_knots[self.splits.point_index(self.point)])

    def tau(self, frame: float) -> float:
        return self.t_sync + (frame - self.frame) / self.fps

    def frame_of(self, t: float) -> float:
        return self.frame + (t - self.t_sync) * self.fps


def gap_seconds(base: Splits, ghost: Splits, tau: float) -> float:
    """Time gap of the ghost at the base horse's current distance (>0: ghost behind)."""
    return ghost.time_at(base.dist(tau)) - tau


def gap_metres(base: Splits, ghost: Splits, tau: float) -> float:
    """Distance gap at the same official time (>0: ghost behind)."""
    return base.dist(tau) - ghost.dist(tau)


def official_gaps(base: Splits, ghost: Splits) -> list[tuple[str, float, float]]:
    """(timing point, distance m, ghost cumulative time minus base cumulative time) at every timing point."""
    if not np.allclose(base.d_knots, ghost.d_knots):
        raise ValueError("the two horses were timed over different segment distances")
    return [(p, float(d), float(tg - tb)) for p, d, tb, tg in zip(base.points, base.d_knots, base.t_knots, ghost.t_knots)]

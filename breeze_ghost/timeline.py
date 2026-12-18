"""Per-frame official timeline for a comparison: no video needed.

For every base clip frame t:
  tau          official clock (s from the timed start) from the base clip's sync
  ghost_frame  ghost clip frame on the same official clock (fractional)
  base_m / ghost_m   each horse's official distance from the timed start
  gap_s        ghost's time gap at the base horse's distance (>0: ghost behind)  - what the overlay shows
  gap_m        distance gap at the same moment (>0: ghost behind)
  anchor_frame base clip frame where the base horse stood at the ghost's current distance - where the ghost is drawn
  timed        1 when both horses are inside the timed run (start..last timing point), else 0 (extrapolated)
Usage: python -m breeze_ghost.timeline CONFIG.yaml --out timeline.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from . import config as C
from .official import gap_metres, gap_seconds

COLS = ["frame", "tau", "ghost_frame", "base_m", "ghost_m", "gap_s", "gap_m", "anchor_frame", "timed"]


def build(cmp: C.Comparison, frames: tuple[int, int] | None = None) -> list[dict]:
    b, g = cmp.base, cmp.ghost
    f0, f1 = frames or cmp.frames
    rows = []
    for t in range(f0, f1 + 1):
        tau = b.sync.tau(t)
        gm = g.splits.dist(tau)
        timed = 0.0 <= tau <= min(b.splits.total_time, g.splits.total_time)
        rows.append(dict(frame=t, tau=round(tau, 6), ghost_frame=round(g.sync.frame_of(tau), 4),
                         base_m=round(b.splits.dist(tau), 4), ghost_m=round(gm, 4),
                         gap_s=round(gap_seconds(b.splits, g.splits, tau), 6),
                         gap_m=round(gap_metres(b.splits, g.splits, tau), 4),
                         anchor_frame=round(b.sync.frame_of(b.splits.time_at(gm)), 4), timed=int(timed)))
    return rows


def write(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows = build(C.load(a.config))
    write(rows, a.out)
    print(f"wrote {len(rows)} frames to {a.out}")


if __name__ == "__main__":
    main()

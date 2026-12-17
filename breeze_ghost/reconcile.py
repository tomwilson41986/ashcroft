"""Reconcile overlay gaps against the official splits at every timing point. Exit 1 on any mismatch.

Checks, per comparison config:
  1. the RAW sections add up to the published MAIN 1F / 2F / GO / OT (to the 0.01 s rounding);
  2. the placement model's gap at each timing point equals the official cumulative-time difference (exact);
  3. the per-frame timeline the renderer draws from, interpolated to the frame where the base horse reaches each
     timing point, is within --tol seconds of the official gap;
  4. optionally (--overlay-log), the per-frame gaps a render actually printed on screen, same test.
Usage: python -m breeze_ghost.reconcile CONFIG.yaml [CONFIG.yaml ...] [--timeline CSV] [--overlay-log CSV] [--tol 0.01]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from . import config as C
from . import sheet, timeline
from .official import gap_seconds, official_gaps


def _interp_at(rows, frame, col):
    f = np.array([r["frame"] for r in rows])
    v = np.array([r[col] for r in rows], float)
    ok = ~np.isnan(v)
    if not ok.any() or frame < f[ok][0] or frame > f[ok][-1]:
        return None
    return float(np.interp(frame, f[ok], v[ok]))


def reconcile(cmp: C.Comparison, rows=None, overlay=None, tol=0.01):
    """Returns (report lines, failures)."""
    b, g = cmp.base.splits, cmp.ghost.splits
    rows = rows if rows is not None else timeline.build(cmp)
    lines, fails, checked = [], [], 0
    recs = sheet.load(cmp.splits_path)
    for runner in (cmp.base, cmp.ghost):
        fails += sheet.cross_check(recs[runner.lot])
    lines.append(f"{cmp.id}: {cmp.base.name} (lot {b.lot}) v {cmp.ghost.name} (lot {g.lot}), ghost gap >0 = behind")
    lines.append(f"{'point':10} {'metres':>7} {'official':>9} {'model':>9} {'timeline':>9} {'overlay':>9}  frame")
    for k, (pt, d, off) in enumerate(official_gaps(b, g)):
        tau = float(b.t_knots[k])
        model = gap_seconds(b, g, tau)
        fr = cmp.base.sync.frame_of(tau)
        tl = _interp_at(rows, fr, "gap_s")
        ov = _interp_at(overlay, fr, "gap_s") if overlay is not None else None
        if abs(model - off) > 1e-9:
            fails.append(f"{pt}: model gap {model:+.4f}s v official {off:+.4f}s")
        for name, v in (("timeline", tl), ("overlay", ov)):
            if v is not None:
                checked += 1
                if abs(v - off) > tol:
                    fails.append(f"{pt}: {name} gap {v:+.4f}s v official {off:+.4f}s (tol {tol}s)")
        fmt = lambda v: f"{v:+9.3f}" if v is not None else f"{'-':>9}"
        lines.append(f"{pt:10} {d:7.1f} {off:+9.3f} {model:+9.3f} {fmt(tl)} {fmt(ov)}  {fr:.2f}"
                     + ("" if tl is not None else "  (outside rendered frames)"))
    if checked == 0:
        fails.append("no timing point falls inside the rendered frames")
    return lines, fails


def _read_overlay(path):
    with open(path, newline="") as f:
        return [{"frame": float(r["frame"]), "gap_s": float(r["gap_s"]) if r["gap_s"] not in ("", "nan") else np.nan}
                for r in csv.DictReader(f)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--timeline", type=Path, help="timeline CSV to check (default: rebuilt from the config)")
    ap.add_argument("--overlay-log", type=Path, help="per-frame gap log written by breeze_ghost.render")
    ap.add_argument("--tol", type=float, default=0.01)
    a = ap.parse_args(argv)
    all_fails = []
    for path in a.configs:
        cmp = C.load(path)
        rows = timeline.read(a.timeline) if a.timeline else None
        ov = _read_overlay(a.overlay_log) if a.overlay_log else None
        lines, fails = reconcile(cmp, rows, ov, a.tol)
        print("\n".join(lines))
        for f in fails:
            print("FAIL", f)
        print("PASS" if not fails else f"{len(fails)} failure(s)", "\n")
        all_fails += fails
    return 1 if all_fails else 0


if __name__ == "__main__":
    sys.exit(main())

"""Run the whole pipeline for one comparison. Each stage is skipped when its output exists (use --force to redo).

  1 timeline   official per-frame timeline (no video)                     WORK/timeline.csv
  2 segment    horse masks + ground point for both clips (YOLOv8-seg)      WORK/{base,ghost}/masks, track.csv
  3 camera     base clip frame-to-frame camera motion                      WORK/base/camera.npz
  4 render     ghost overlay MP4 + per-frame gap log                       OUT.mp4, OUT.gaps.csv
  5 reconcile  overlay gaps v official splits at every timing point        exit 1 on mismatch

Usage: python -m breeze_ghost.run CONFIG.yaml --clips DIR --work DIR --out OUT.mp4 [--lateral CSV] [--weights W]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config as C
from . import reconcile, timeline


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lateral", type=Path)
    ap.add_argument("--weights", default="yolov8m-seg.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cmp = C.load(a.config)
    work = a.work / cmp.id
    tl = work / "timeline.csv"
    if a.force or not tl.exists():
        timeline.write(timeline.build(cmp), tl)
    print("timeline", tl)

    from . import camera, segment
    for runner in (cmp.base, cmp.ghost):
        d = work / runner.role
        if a.force or not (d / "track.csv").exists():
            n, found = segment.run(cmp.clip_path(runner, a.clips), d, a.weights, device=a.device)
            print(f"segment {runner.role}: {n} frames, horse in {found}")
    cam = work / "base" / "camera.npz"
    if a.force or not cam.exists():
        print("camera", camera.run(cmp.clip_path(cmp.base, a.clips), work / "base" / "track.csv", cam))

    from . import render
    if a.force or not a.out.exists():
        print("render", render.render(cmp, a.clips, work, a.out, a.lateral))
    ov = reconcile._read_overlay(a.out.with_suffix(".gaps.csv"))
    lines, fails = reconcile.reconcile(cmp, timeline.read(tl), ov)
    print("\n".join(lines))
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"{len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

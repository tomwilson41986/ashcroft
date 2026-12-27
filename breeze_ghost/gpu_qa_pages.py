"""QA pages from a rendered overlay: 2x2 grids of frames (every STEP frames) at 1280x720, plus a page index.
Usage: python -m breeze_ghost.gpu_qa_pages OUT.mp4 PAGES_DIR [--step 20] [--frames 100 200 ...]"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .video import frames


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--frames", nargs="*", type=int)
    ap.add_argument("--full", nargs="*", type=int, default=[])
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    want = set(a.frames) if a.frames else None
    tiles, names = [], []
    for i, f in frames(a.video):
        if i in a.full:
            cv2.imwrite(str(a.out / f"full_{i:03d}.jpg"), cv2.resize(f, (1600, 900), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        if (want is None and i % a.step == 0) or (want is not None and i in want):
            s = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(s, (0, 0), (92, 30), (0, 0, 0), -1)
            cv2.putText(s, f"{i}", (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            tiles.append(s)
    k = 0
    for p in range(0, len(tiles), 4):
        t = tiles[p:p + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[p:p + 4]))
        cv2.imwrite(str(a.out / f"page_{k:02d}.jpg"), np.vstack([np.hstack(t[:2]), np.hstack(t[2:])]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        k += 1
    print("pages", k, "full", len(a.full))


if __name__ == "__main__":
    main()

"""Compact diagnostics of the cross-clip registrations (prints a table that fits a terminal screenshot)."""
import sys
from pathlib import Path

import numpy as np

from .gpu_lines import Cross, FastChain, valid_track
from .video import read_track

work = Path(sys.argv[1])
step = int(sys.argv[2]) if len(sys.argv) > 2 else 6
W, H = 1920, 1080
CA, CB = FastChain(work / "base" / "camera.npz"), FastChain(work / "ghost" / "camera.npz")
trA = valid_track(read_track(work / "base" / "track.csv"), W, H)
X = Cross(work / "cross.npz", CA, CB, trA, W, H, window=10)
E = X.E
print("m a b inl thr | E-1 E+1 E-3 E+3 E-10 E+10 | acc")
for m in range(0, len(X.a), step):
    e = [E[m, k] if 0 <= k < len(X.a) else np.nan for k in (m - 1, m + 1, m - 3, m + 3, m - 10, m + 10)]
    print(m, X.a[m], X.b[m], X.inl[m], int(X.thr[m]), "|", " ".join("%.0f" % v if np.isfinite(v) else "-" for v in e), "|", int(X.acc[m]))
print(X.report()["accepted"], "accepted of", len(X.a))

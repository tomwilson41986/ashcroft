"""Loop test: cross registration carried from the wide early shots vs the wide late shots, through both camera chains."""
import sys
from pathlib import Path

import numpy as np

from .gpu_lines import Cross, FastChain, _disc, valid_track
from .video import read_track

work = Path(sys.argv[1])
lo, hi = int(sys.argv[2]), int(sys.argv[3])   # early anchors a <= lo, late anchors a >= hi
W, H = 1920, 1080
MODEL = sys.argv[-1] if sys.argv[-1] in ("similarity", "affine", "homography") else "similarity"
CA, CB = FastChain(work / "base" / "camera.npz", MODEL), FastChain(work / "ghost" / "camera.npz", MODEL)
trA = valid_track(read_track(work / "base" / "track.csv"), W, H)
X = Cross(work / "cross.npz", CA, CB, trA, W, H, window=10, model=MODEL)
acc = X.acc_idx
early = [k for k in acc if X.a[k] <= lo]
late = [k for k in acc if X.a[k] >= hi]
ke, kl = early[-1], late[0]
print("early anchor a", X.a[ke], "late anchor a", X.a[kl], "| m a h | early-vs-late  direct-vs-early direct-vs-late (px)")
for m in range(0, len(X.a), 6):
    a, b = int(X.a[m]), int(X.b[m])
    pts = X._pts(a, trA)
    Te, Tl = X.transport(ke, a, b), X.transport(kl, a, b)
    h = trA.get(a, {}).get("height", np.nan)
    d = X.X[m]
    f = lambda A, B: "%.0f" % _disc(A, B, W, H, pts)
    print(m, a, "%.0f" % h, "|", f(Te, Tl), f(d, Te) if not np.isnan(d[0, 0]) else "-", f(d, Tl) if not np.isnan(d[0, 0]) else "-")

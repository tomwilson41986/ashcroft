"""Frame pairs at the same official distance, for cross-clip matching tests (the Colab dense-matching notebook).

For each base frame a: the base horse is at d = base.dist(tau_a). The ghost reached d at official time
tg = ghost.time_at(d), which is ghost clip frame b and, on the shared official clock, output frame t.
Registering ghost frame b onto base frame a should put the ghost's ground point level with the base horse's along
the track (both at d); what is left is the across-track (lateral) offset - the line each horse actually ran.
Usage: python -m breeze_ghost.pairs CONFIG.yaml --frames 400 560 --step 2 [--json]
"""
from __future__ import annotations

import argparse
import json

from . import config as C


def build(cmp: C.Comparison, a0: int, a1: int, step: int = 1) -> list[dict]:
    b, g = cmp.base, cmp.ghost
    out = []
    for a in range(a0, a1 + 1, step):
        d = b.splits.dist(b.sync.tau(a))
        tg = g.splits.time_at(d)
        bf = g.sync.frame_of(tg)
        out.append(dict(a=a, b=int(round(bf)), b_exact=round(bf, 3), t=round(b.sync.frame_of(tg), 3), metres=round(d, 2)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--frames", nargs=2, type=int, required=True)
    ap.add_argument("--step", type=int, default=1)
    a = ap.parse_args(argv)
    print(json.dumps(build(C.load(a.config), a.frames[0], a.frames[1], a.step)))


if __name__ == "__main__":
    main()

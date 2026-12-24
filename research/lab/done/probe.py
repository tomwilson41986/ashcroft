"""probe: the lab read against what is already known, before anything is fitted on it.

The served gate, the member with the composite and their half and half from the earlier runs' files, on the lab's own rows, folds, prices
and money; what each group of features correlates with the half's race-centred miss. Nothing is fitted; the numbers must repeat
0.3643, 0.3559 and 0.3547 (reports/research_ledger.jsonl, 24 Dec 2026), or the lab is wrong.
"""
import numpy as np

from research.lab import core


def run(lab):
    half = lab.race_softmax((lab.base("gate_fxhm") + lab.base("cx2")) / 2)
    lab.report("half_gate_cx2", half)
    te = np.flatnonzero(np.isfinite(half))
    miss = lab.centre((lab.y - half)[te], te)
    core.say("\ncorrelation with the half's race-centred miss (above zero: starts shorter than we say), the first forty, with the folds that agree in sign")
    got = []
    for c in lab.names:
        x = lab.centre(lab.col(c)[te], te)
        ok = np.isfinite(x)
        if ok.sum() < 5000 or np.std(x[ok]) == 0:
            continue
        r = np.corrcoef(x[ok], miss[ok])[0, 1]
        f = [np.corrcoef(x[w], miss[w])[0, 1] for k in range(5) if (w := ok & (lab.fold[te] == k)).sum() > 1000]
        got.append((abs(r), r, sum(np.sign(f) == np.sign(r)), c, lab.group(c), ok.mean()))
    for _, r, n, c, g, share in sorted(got, reverse=True)[:40]:
        core.say(f"   {c:32s} {g:20s} {r:+.4f}  {n} of 5  filled {share:.2f}")


core.main(run)

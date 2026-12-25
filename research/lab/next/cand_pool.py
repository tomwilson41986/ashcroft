"""cand_pool: the candidate of research/lab/candidate.json on the scored folds, from the price files of the runs it names; nothing is fitted but its weights.

Each member that is a lab run is read as an experiment is (lab.report) and, with the memory and its curve matched, against the winner at the short recipe:
final_long's own test. Then the pool, the layer and the last step walked forward over the folds, read on folds 1 to 4 against the served gate with the memory, the pool of cx2 and rx16, and the same
members at equal weights, each with the same freedom to redraw its price curve. Last, the weights are fitted on all five folds and the frozen file is put in
out/candidate.json with the line the ledger needs: copy both into the repository to freeze it.

PASS: the candidate less the pool (cx2, rx16) at least 0.0007 lower with the 90% race interval below zero, cross-entropy, Brier skill and concordance not
resolved worse; and the weights by price less equal weights the same, or equal weights are kept."""
# needs: db
import shutil
from pathlib import Path

from research.lab import candidate as cand, core


def run(lab):
    c = cand.load()
    short = c["half_years"]["winner"]["prices"]
    for m in c["members"]:
        u = cand.price(lab, m["prices"], c["runs"])
        if m["prices"] not in core.BASES:
            lab.report(m["prices"], u)
            if m["prices"] != short:
                d = cand.duel(lab, c, m["prices"], short)
                core.say(f"{'PASS' if cand.passes(d) else 'no pass'}; at least 0.001, the long form's own bar: {'yes' if d['error'][0] <= -.001 else 'no, serve the short one'}")
    cand.pooled(lab, c)
    Path("out").mkdir(exist_ok=True)
    shutil.copy(cand.FILE, "out/candidate.json")
    cand.freeze(lab, "out/candidate.json")


if __name__ == "__main__":
    core.main(run)

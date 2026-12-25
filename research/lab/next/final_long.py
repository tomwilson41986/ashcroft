"""final_long: the main member of the candidate (research/lab/candidate.json, the member named main: the winning loss, columns and extras) at length: 6,000 rounds
at 0.04 and 255 bins for 3,000 at 0.06 and 63. One job a fold. The pace is printed first; the fit stops at 300 minutes with the trees it has and says so.

Idea: the served main member is still improving at its cap of 12,000 rounds at 0.02 (the same rate x rounds as here); the short recipe (R) was chosen to
compare losses, not to be served.

PASS: over folds 1 to 4 (cand_pool.py reads the five jobs' files together) less the same member at the short recipe, both with the memory and curve matched, at
least 0.0007 lower with the 90% race interval below zero, cross-entropy, Brier skill and concordance not resolved worse. It is kept only when it gains at least
0.001: under that the short booster is the one to serve."""
# needs: db
# folds: 0 1 2 3 4
import os

from research.lab import candidate as cand, core


def run(lab):
    m = next(m for m in cand.load()["members"] if m["name"] == "main")
    want = os.environ.get("LAB_FOLD") or ""
    for k, tr, te in lab.folds():
        if want in ("", str(k)):
            name = f"final_long_f{k}"
            u = cand.fit_member(lab, m, tr, te, k)
            cand.save(lab, name, te, {"predicted_bfsp": u})             # before anything else can go wrong
            lab.report(name, u, rows=te)
            cand.save(lab, name, te, {"predicted_bfsp": u})             # the report's own file leaves out a race a base did not price


if __name__ == "__main__":
    core.main(run)

"""folds_2024: what the night chose, on two half-years no choice of the night was made on. Three members at the short recipe (candidate.json half_years: control,
winner, ce), fitted to 30 Nov 2023 and priced January to June 2024, fitted to 31 May 2024 and priced July to 27 December 2024 (30 days left out before each).

One job a half; the second waits for the first's prices and reads both. The pool (candidate.json's form), its weights and the layers are those of the later folds (28 Dec 2024 to 27 Mar
2026), never fitted here: a handful of numbers from later days, the same for both sides. The one thing fitted here is the control for a redrawn price
curve: on the first half, read on the second. The memory starts empty on 1 January 2024: prices of ours before that are not used.

READING: an arm leaves the candidate when its gain here (second half, layered, curve matched) is under half its gain on folds 1 to 4: the winner less the
control, the pool (winner, ce) less the pool (control, ce), and the pool (winner, ce) less the winner alone."""
# needs: db
# parts: h1 h2
import os

import numpy as np

from research.lab import candidate as cand, core, pool, score

HALVES = {"h1": ("2023-11-30", "2024-01-01", "2024-06-30"), "h2": ("2024-05-31", "2024-07-01", "2024-12-27")}
SETS = {"control": ("control",), "winner": ("winner",), "ce": ("ce",), "pool (control, ce)": ("control", "ce"), "pool (winner, ce)": ("winner", "ce")}
PAIRS = (("winner", "control"), ("pool (winner, ce)", "pool (control, ce)"), ("pool (winner, ce)", "winner"))


def rows_of(lab, h):
    d, (to, a, b) = lab.meta["race_date"].to_numpy(str), HALVES[h]
    return np.flatnonzero((d <= to) & np.isfinite(lab.y)), np.flatnonzero((d >= a) & (d <= b))


def read(lab, c, frames):
    M, d = c["half_years"], lab.meta["race_date"].to_numpy(str)
    half = np.select([(d >= a) & (d <= b) for _, a, b in HALVES.values()], [0, 1], -1)
    U = {r: cand.place(lab, frames, r) for r in M}
    sets = {n: rs for n, rs in SETS.items() if n == "control" or not cand.same(M["winner"], M["control"]) or "control" not in rs}
    got = {n: cand.on_new(lab, c, [M[r] for r in rs], half >= 0, U) for n, rs in sets.items()}
    # the later folds first: the gains the choices were made on
    was, at = cand.common(*got.values(), of=lambda f: (f > 0) & (f < cand.NEW))
    R = score.Races(lab, was)
    then = {n: R.stats(R.soft(g[2]["curve"][i])) for (n, g), i in zip(got.items(), at)}
    keep, at = cand.common(*got.values())
    v, lb, h = cand.view(lab, fold=half), np.log(lab.meta["bfsp"].to_numpy(float)[keep]), half[keep]
    arms = {}
    for (n, g), i in zip(got.items(), at):
        u = g[2]["layered"][i]
        arms |= {f"{n}, raw": g[2]["raw"][i], f"{n}, layered": u, f"{n}, curve": pool.curve(u, lb, lab.race[keep], h)}
    pairs = [(a, b) for a, b in PAIRS if a in got and b in got and sets[a] != sets[b]]
    core.say(f"\n2024 whole, {len(keep):,} runners: the weights and layers of the later folds, nothing fitted here")
    pool.read(score.Races(v, keep), {n: u for n, u in arms.items() if not n.endswith("curve")}, {f"{a}, {k}": f"{b}, {k}" for a, b in pairs for k in ("raw", "layered")}, say=core.say)
    Q = score.Races(v, keep[h == 1])
    late = {n: Q.soft(u[h == 1]) for n, u in arms.items() if n.endswith("curve")}
    core.say(f"\nJuly to December 2024, {len(Q.rows):,} runners, layered, the curve redrawn on January to June")
    pool.read(Q, late, {f"{a}, curve": f"{b}, curve" for a, b in pairs}, say=core.say)
    core.say("\nThe gain here against the gain on folds 1 to 4 (layered, curve matched)")
    for a, b in pairs:
        now, old = Q.paired(Q.stats(late[f"{a}, curve"]), Q.stats(late[f"{b}, curve"])), R.paired(then[a], then[b])
        e, f = now["error"][0], old["error"][0]
        core.say(f"  {a} less {b}\n     2024   {cand.words(now)}\n     folds  {cand.words(old)}\n     " + (f"{e / f:.2f} of the gain on the folds: {'KEEPS' if e / f >= .5 else 'LEAVES the candidate'}" if f < 0 else "no gain on the folds"))


def run(lab):
    c, want, frames = cand.load(), os.environ.get("LAB_FOLD") or "", []
    M = c["half_years"]
    for h in HALVES:
        if want in ("", h):
            tr, te = rows_of(lab, h)
            u = {r: cand.fit_member(lab, m, tr, te, h) for r, m in M.items() if r != "winner" or not cand.same(m, M["control"])}
            frames.append(cand.save(lab, f"folds_2024_{h}", te, {**u, "winner": u.get("winner", u["control"])}))
    if want == "h1":
        return core.say("the second half's job reads both")
    read(lab, c, frames + (cand.wait("folds_2024", "h1") if want else []))


if __name__ == "__main__":
    core.main(run)

"""pool_last_mile: one smooth pool of the members, the miss memory on it, then a ridge and small trees on what is left (24 Dec 2026).

Idea: the rank gate gives the race cross-entropy member a step weight and nothing past rank 7, and half-and-half dilutes what each
new member knows; research/lab/pool.py weighs all of them smoothly in the price. What the pool and the memory still miss is
correlated with sums of features that trees under-fit; research/lab/lastmile.py adds them up over the whole matrix.
Bases: the served gate; the pool of stn2, rx16, cx2 and rob in two forms (`free` may subtract, `pos` never does).

Read locally on 24 Dec 2026, folds 1 to 4, 118,558 runners, the memory at two days' lag under all of them (the horse's own and its
rivals' misses; no jockey's name was held, so the served jockey term is not in it and every level is a little high). Error, and in
brackets the difference from the trees that see the price alone (90%, by week):
    gate and memory 0.3518; its curve 0.3471; trees 0.3447 (-0.0024, -0.0028 to -0.0021); `both` 0.3446 (-0.0025, -0.0029 to -0.0022)
    free pool and memory 0.3390; its curve 0.3375; trees 0.3357 (-0.0018, -0.0021 to -0.0015); `both` 0.3356 (-0.0019, -0.0022 to -0.0017)
Those are the 118 features of the residual member: 50 by the served members' gain, 68 picked by the gate's own misses on these very
folds. The 50 alone: trees -0.0021 and -0.0016, `both` -0.0023 and -0.0017. 68 columns picked the same way from 1,298 that know nothing
(the 118 dealt to other horses of the race) add nothing to the 50 (+0.0002), so the picking itself is not the gain.
`both` was put together after the plain mean had been read on those folds (the ridge's cubic is a poor curve). There the ridge added
0.0001 to 0.0002 to the trees; here it reads every column of the matrix, which is the question.

Pass, on each base: `both` beats `curve` by more than `trees` does (90% race interval of both less trees below zero), the
cross-entropy not resolved worse, and the placebo (the same columns dealt to other horses of the race) not better than the curve.
The memory here has no jockey term unless the lab's meta holds the jockey."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from research.lab import core, lastmile, pool, score  # noqa: E402

MEMBERS = ("stn2", "fxhm_rx16_stn", "cx2", "fxhm_rob")


def run():
    lab = core.open_lab()
    B = {k: lab.base(k) for k in ("gate_fxhm", *MEMBERS)}
    use = lab.fold >= 0
    for b in B.values():
        use &= np.isfinite(b)
    use &= (np.bincount(lab.race, ~use, lab.R) == 0)[lab.race]
    rows = np.flatnonzero(use)
    m = lab.meta.iloc[rows].reset_index(drop=True)
    race, fold, lb, s = lab.race[rows], lab.fold[rows], np.log(m["bfsp"].to_numpy(float)), pool.starts(lab.race[rows])
    B = {k: pool.soft(b[rows], s) for k, b in B.items()}
    L = np.column_stack([B[k] for k in MEMBERS])
    core.say(f"{len(rows):,} runners; fold 0 is fitted on and never scored; the last mile is read on folds 1 to 4")
    mem, arms, control, final = pool.Memory(m, lag=2), {}, {}, {}
    core.say(f"the memory reads {', '.join(mem.coef)}" + ("" if "jky" in mem.coef else ": no jockey is named here, and the served memory has his term"))
    P = {"gate": B["gate_fxhm"]}
    for form in ("free", "pos"):
        P[form], fits = pool.pool_smooth(L, lb, race, fold, form)
        for k, f in fits.items():
            core.say(f"  {form}, fold {k}: weights at 77, 15 and 2.9: " + "; ".join(f"{n} " + "/".join(f"{x:+.2f}" for x in w) for n, w in zip(MEMBERS, f.weights())))
    names = [c for c in lab.names if lab.group(c) != "composite"] if os.environ.get("NO_CX") else lab.names
    # 50 of the 118 are the served members' largest gains, 68 were picked by the gate's misses on the folds scored here (read above)
    want = set(json.loads((core.ROOT / "data/models/residual_member/residual_member_meta.json").read_text())["features"])
    few = [c for c in lab.names if c in want]
    core.say(f"the ridge reads {len(names):,} columns, the trees {len(few)}")
    deal = lastmile.dealt(lab.race, 1)
    for k, p in P.items():
        base = arms[f"{k} + memory"] = mem.on(p)
        control[f"{k} + memory"] = None if k == "gate" else "gate + memory"
        got = lastmile.walk(lab.X, names, base, lab.race_softmax(lab.y)[rows], lb, race, fold, m["race_date"].to_numpy(), rows=rows, tree_names=few,
                            placebo=lambda r, c: lab.X(deal[r], c), threads=int(os.environ.get("LAB_THREADS") or os.cpu_count() or 1), say=core.say)
        for a, u in got.items():
            arms[f"{k}: {a}"], control[f"{k}: {a}"] = u, f"{k} + memory" if "curve" in a else f"{k}: ridge curve" if a.endswith("ridge") else f"{k}: curve"
        final[k] = got["both"]
    on = fold >= 1
    R = score.Races(lab, rows[on])
    now = {k: u[on] for k, u in arms.items()}
    pool.read(R, now, control, base="gate + memory", say=core.say)
    for k in P:
        d = R.paired(R.stats(now[f"{k}: both"]), R.stats(now[f"{k}: trees"]))
        core.say(f"  {k}: both less trees, error {pool._iv(d['error'], '+.5f')}, CE {pool._iv(d['ce'], '+.2f')}")
    core.say("In the reports below the section 'with the miss memory on both sides' puts it on these prices a second time: do not read it")
    for k, u in final.items():
        full = np.full(lab.n, np.nan)
        full[rows[on]] = u[on]
        lab.report(f"pool_last_mile_{k}", full)


if __name__ == "__main__":
    core.main(run)

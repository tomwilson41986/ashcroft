"""live_once: the frozen candidate against its twin without composite, class_move and the seven blocks, on 1 October to 21 December 2026, read ONCE.

It refuses to open those days unless research/lab/candidate.json says "frozen": true, the ledger holds the registration of its tag, the ledger's last
candidate_sha256 for that tag is the hash of the file's text, and the tag has no result yet. Both sides fitted on 2021-01-01 to 27 Mar 2026. The trees are dealt
over three jobs, which print no error on those days (the results are taken from them before the fit); a fit the clock would cut is an error, no reading. Job a
waits for the others and reads.

PASS: the candidate less the twin, both layered and with the curve frozen on the folds, at least 0.0007 lower with the 90% race interval below zero,
cross-entropy, Brier skill and concordance not resolved worse; and the same against the twin at the CANDIDATE's weights and curve. The twin's own were fitted on
the served members (another loss at another length), so they may draw its price wrongly, which would flatter the candidate: it has to beat both. The money (the owner's staking at the morning average price) is reported, no veto. A pass earns a
forward shadow, no more: the days are not virgin (the miss memory and the second-stage tests read them). The served gate has no price in the lab on these days.

Every number the reading uses, and where it was fixed; none on these days:
  the trees' loss, columns, rounds, rate, bins, seeds     candidate.json, before the freeze (folds 0 to 4; folds_2024's half-years)
  the trees themselves                                    race dates 2021-01-01 to 2026-03-27 (core.TRAIN_FROM, core.HOLDOUT); category codes of those rows
  the pool's weights, candidate and twin                  candidate.json numbers.*.pool: folds 0 to 4 (28 Dec 2024 to 27 Mar 2026), the twin's on the served
                                                          members without the new blocks (fxhm_stn, fxhm_rx16_stn); and once more at the candidate's
  the memory's coefficients                               candidate.json coef, copied by the freeze from data/models/miss_memory.json (memory-layer-1224: the served
                                                          gate's folds, 29 Mar 2025 to 27 Mar 2026)
  the memory's decay, lag and shrinkage                   model/miss_memory.py's constants; lag 2 days, what the 03:00 run holds
  a fitted layer or last step, where the candidate has one   learned on folds 0 to 4 in this job, by a fixed seed
  the price curve, candidate and twin                     candidate.json numbers.*.curve: folds 0 to 4, layered prices
  the bar, the draws, the seed                            0.0007, 1,000, 7: the night's plan, 24 Dec 2026
  the money: bar 3%, GBP250 to win, GBP100 matched, 5%    core.BAR, model/race_book.py; the closing model of a month is fitted on the months before it, the folds'
                                                          and then these days' own earlier months, by a rule fixed in scripts/clv_betfair.py
What these days do give is state, never a choice: a horse's features and its misses of two days before and earlier, as the 03:00 run would hold them."""
# needs: db
# parts: a b c
# live: yes
import json
import os

import numpy as np

from research.lab import candidate as cand, core, pool, score

JOBS = ("a", "b", "c")
HELD = {"candidate": ("candidate",) * 2, "twin": ("twin",) * 2, "twin at the candidate's": ("twin", "candidate")}      # whose members, whose weights and curve


def boosters(c) -> dict:
    return {m["name"]: m for ms in cand.sides(c).values() for m in ms}


def deal(B) -> dict:
    """The boosters over the jobs, the longest first, each to the job with the least; job a has the most, it reads last."""
    at = {j: [] for j in JOBS}
    cost = lambda n: B[n]["rounds"] * len(B[n]["seeds"]) * B[n]["params"].get("feature_fraction", .3)  # noqa: E731
    for n in sorted(B, key=lambda n: (-cost(n), n)):
        at[min(JOBS, key=lambda j: (sum(map(cost, at[j])), j))].append(n)
    return dict(zip(JOBS, sorted(at.values(), key=lambda ns: -sum(map(cost, ns)))))


def read(lab, c, frames) -> dict:
    S, new = cand.sides(c), lab.fold == -2
    U = {n: cand.place(lab, frames, n) for n in boosters(c)}
    got = {}
    for name, (side, whose) in HELD.items():
        core.say(f"\n{name}")
        got[name] = cand.on_new(cand.shown(lab, side), c, S[side], new, U, held=c["numbers"][whose])
    keep, at = cand.common(*got.values())
    R = score.Races(lab, keep)
    d = lab.meta["race_date"].to_numpy(object)[keep]
    core.say(f"\n{len(keep):,} runners in {R.G:,} races, {d.min()} to {d.max()}: {int(new.sum()) - len(keep):,} runners in races without every price left out")
    arms = {f"{s}, {k}": R.soft(g[2][k][i]) for (s, g), i in zip(got.items(), at) for k in ("raw", "layered", "curve")}
    out = pool.read(R, arms, {f"candidate, {k}": f"twin, {k}" for k in ("raw", "layered", "curve")}, base="twin, curve", say=core.say)
    less = {n: R.paired(R.stats(arms["candidate, curve"]), R.stats(arms[f"{n}, curve"])) for n in got if n != "candidate"}
    for n, x in less.items():
        core.say(f"\nREADING, candidate less {n}, layered, the curve frozen on the folds: {cand.words(x)}: {'passes' if cand.passes(x) else 'does not pass'}")
    ok = all(map(cand.passes, less.values()))
    core.say(f"\n{'PASS' if ok else 'FAIL'}\n")
    try:
        cash = cand.money(lab, {s: (got[s][0], got[s][1], got[s][2]["layered"]) for s in S})
    except Exception as e:  # noqa: BLE001 - the price reading stands without it
        cash = core.say(f"  the money was not read: {type(e).__name__}: {e}")
    res = {"tag": c["tag"], "candidate_sha256": cand.sha(), "runners": len(keep), "races": R.G, "pass": ok, "less": less, "arms": out, "money": cash}
    (core.out_dir() / "live_once.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    return res


def run():
    c = cand.frozen()                                             # before a single row of those days is opened
    core.say(f"candidate {cand.sha()[:16]}, registered as {c['tag']}:\n{cand.FILE.read_text()}")
    lab = core.open_lab()
    dev, live = lab.live_rows()
    B, want = boosters(c), os.environ.get("LAB_FOLD") or ""
    jobs = deal(B)
    core.say(f"the trees by job: {jobs}")
    frames = []
    for j in ([want] if want else JOBS):
        if jobs[j]:
            u = {n: cand.fit_member(lab, B[n], dev, live, "live", blind=True) for n in jobs[j]}
            frames.append(cand.save(lab, f"live_once_{j}", live, u))
    if want in ("", JOBS[0]):
        read(lab, c, frames + [f for j in JOBS[1:] if want and jobs[j] for f in cand.wait("live_once", j)])


if __name__ == "__main__":
    core.main(run)

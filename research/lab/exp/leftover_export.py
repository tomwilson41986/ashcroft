"""leftover_export (ledger leftover-live-1224, part 1): the plain sum on the price live from 26 December, frozen, and its number for every runner of
1 October to 21 December 2026. research/queries/leftover_live_1224.py (part 2) puts the numbers on the prices served those mornings and reads them.

lab-last-ridge-gate-1224: the served gate with the miss memory, its curve redrawn, plus one ridge-weighted sum of race-centred features fitted on that
price's own past misses, GBP+42.49 a day more at morning averages with October 2023 to December 2024 as teaching rows too; lab-leftover-newer-1224: no
shorter list of columns holds as much. Here leftover.fit, the same rule, learns once from ALL of those rows: the older ones and the five folds, race dates
to 27 March 2026.
    SETS     the columns and whether the older rows teach; PRIMARY the one the test is about. Both are in the ledger's line: this file refuses to open the
             live days when the two do not agree, before the line is there, and after its result
    placebo  the true weights of PRIMARY on another runner of the race: each live race's columns dealt among its runners
The live rows' results are taken from them before anything is fitted, and no error of theirs is printed: part 2 reads them, once.

What goes out (public): leftover_live.csv, the key and one number a runner a set; leftover_live.json, the curve and the penalties; leftover_form_<set>.txt,
each column's name, winsor points, spread and weight, from which leftover.number() makes the numbers again (checked here). No feature of a runner.
"""
# needs: db
# live: yes
import json
import os

import numpy as np
import pandas as pd

from research.lab import build, core, leftover as lo, linear as ln, pool, stage2 as s2

TAG = "leftover-live-1224"
SETS = {"all_old": ("all", True), "newer_old": ("newer", True)}            # name: (all | newer | newer+118 | served, the older rows teach)
PRIMARY = "all_old"


def columns(R, which) -> np.ndarray:
    new = np.isin(R.groups, build.NEWER)
    more = json.loads((core.ROOT / "data/models/residual_member/residual_member_meta.json").read_text())["features"] if which == "newer+118" else []
    return {"all": np.ones(len(new), bool), "newer": new, "newer+118": new | np.isin(R.cols, more), "served": ~new}[which]


def level(lab, c) -> str:
    """The category a column's code stands for (-1: none of those the matrix knows)."""
    name, _, k = c.partition("=")
    return "" if not k else str(lab.info["cats"][name][int(k)]) if int(k) >= 0 and lab.info["cats"].get(name) else "none known"


def drift(R, Z, cols, w, x, dev, new, code, month):
    """The numbers and the columns under them on the live rows against the folds': a feature that stopped, or moved, shows here."""
    sd = lambda i: float(np.sqrt(np.mean(x[i] ** 2)))  # noqa: E731
    f = dev[R.label[dev] >= 0]
    core.say(f"   spread by fold {[round(sd(f[R.label[f] == k]), 4) for k in range(5)]}, live by month "
             f"{({m: round(sd(new[month[new] == m]), 4) for m in np.unique(month[new]).tolist()})}")
    core.say(f"   spread by code, folds and live: { {c: (round(sd(f[code[f] == c]), 3), round(sd(new[code[new] == c]), 3)) for c in np.unique(code[new]).tolist()} }")
    a, b = (np.sqrt(np.mean(Z[i] ** 2, 0, dtype=np.float64)) * np.abs(w) for i in (f, new))
    dead, nm = (b == 0) & (a > 0), np.asarray(R.cols)[cols]
    core.say(f"   columns that say nothing on the live rows: {int(dead.sum())} of {len(w):,} ({a[dead].sum() / a.sum():.4f} of the weight x spread): "
             f"{', '.join(nm[dead][:12]) or 'none'}; at the +-10 stop {np.mean(np.abs(Z[f]) >= ln.CLIP):.5f} of the folds' values, {np.mean(np.abs(Z[new]) >= ln.CLIP):.5f} of the live")
    o = np.argsort(-np.abs(b - a))[:12]
    core.say("   weight x spread that moved most, folds to live: " + ", ".join(f"{nm[i]} {a[i]:.4f} to {b[i]:.4f}" for i in o))


def run():
    if PRIMARY not in SETS or len({old for _, old in SETS.values()}) > 1:
        raise ValueError("one curve for every set: the older rows teach all of them or none")
    lo.registered(TAG, primary=PRIMARY, sets=list(SETS))                                   # before a single row of those days is opened
    lab = core.open_lab()
    _, live = lab.live_rows()                                                              # refuses without LAB_LIVE=1
    lab.y[live] = np.nan                                                                   # no result of theirs is there to be read
    use_old, te = SETS[PRIMARY][1], np.flatnonzero(lab.fold >= 0)
    z = s2.earlier(lab, 43713746163, "research-iter124b", "oos_stack_b.csv")
    z = np.where((lab.fold == -1) & (lab.meta["race_date"] < "2024-12-28").to_numpy() & use_old, z, np.nan)
    z[te] = lab.base("gate_fxhm")[te]
    dev = np.flatnonzero(np.isfinite(z))
    M = pool.Memory(lab.meta.iloc[dev].reset_index(drop=True).assign(jockey=lab.people()["jockey"].to_numpy()[dev]), lag=2)
    R = lo.Rows(lab, np.r_[dev, live], np.r_[np.where(lab.fold[dev] >= 0, lab.fold[dev], -1), np.full(len(live), -2)])
    n, d = len(dev), lab.meta["race_date"].to_numpy(object)
    if not (d[dev] < core.HOLDOUT).all() or not np.isfinite(np.r_[R.y[:n], z[te]]).all() or np.isfinite(R.ly[n:]).any():
        raise ValueError("a teaching row after 27 March 2026 or without a price, or a live row with its result")
    s, tr, new = pool.starts(R.race[:n]), np.arange(n), np.arange(n, len(R.rows))
    p = pool.soft(M.on(z[dev]), s)
    T, base, C = lo.terms(p, s), np.zeros(len(R.rows)), np.zeros((len(R.rows), 3))
    spread = T.std(0)
    base[:n], C[:n] = pool.centre(p, s), T / spread
    core.say(f"{n:,} rows teach, {d[dev[0]]} to {d[dev[-1]]}, {int((R.label[:n] < 0).sum()):,} of them before the folds; {len(new):,} live rows in "
             f"{len(np.unique(R.race[n:])):,} races on {len(np.unique(d[live]))} days, {d[live[0]]} to {d[live[-1]]}, get a number; the memory reads {', '.join(M.coef)}")
    out, code, month = lab.meta.iloc[live][core.KEY].copy(), lab.meta["code"].to_numpy(object)[R.rows].astype(str), d[R.rows].astype("U7")
    held = {"tag": TAG, "run": os.environ.get("GITHUB_RUN_ID"), "matrix": lab.info.get("key"), "primary": PRIMARY, "sets": {},
            "rows": {"teach": n, "first": d[dev[0]], "last": d[dev[-1]], "live": len(new), "live_first": d[live[0]], "live_last": d[live[-1]]}, "memory": M.coef}
    mine = np.lexsort((np.arange(len(new)), R.race[n:]))
    deal = np.empty(len(new), int)
    deal[mine] = np.lexsort((np.random.default_rng(7).random(len(new)), R.race[n:]))
    for nm, (which, _) in SETS.items():
        cols = columns(R, which)
        Z = R.Z if cols.all() else R.Z[:, cols]
        bend, w, lam, e = lo.fit(R, base, C, Z, tr)
        held["curve"] = {"form": "p a race log share; z = clip((p + 2.7) / 1.1, -3, 2); the terms p, p z, p z^2 less their race's mean, over `spread`, times "
                                 "`weights`, added to p", "spread": spread.tolist(), "weights": bend.tolist(), "ridge_rows": 50}
        x = pool.centre(lo.dot(Z, np.arange(len(R.rows)), w).astype(float), R.s)
        core.say(f"\n{nm}: {cols.sum():,} columns, penalty {lam:g} (held-out error by penalty {', '.join(f'{l:g} {v:.5f}' for l, v in zip(lo.LAMS, e))})")
        drift(R, Z, cols, w, x, tr, new, code, month)
        f = lo.form(R, cols, w)
        f.insert(1, "level", [level(lab, c) for c in f["column"]])
        f.to_csv(text := core.out_dir() / f"leftover_form_{nm}.txt", sep="\t", index=False, float_format="%.9g")
        off = np.abs(lo.number(lab, live, pd.read_csv(text, sep="\t")) - x[n:]).max()
        core.say(f"   the numbers made again from the text alone differ by {off:.1e} at most")
        if off > 1e-3:
            raise ValueError("the frozen form does not make its own numbers")
        big = np.argsort(-np.abs(w))[:40]
        held["sets"][nm] = {"columns": int(cols.sum()), "of": which, "older_rows": use_old, "penalty": lam,
                            "held_out": dict(zip(map(str, lo.LAMS), np.round(e, 6).tolist())), "spread_live": float(x[n:].std()),
                            "largest": {f["column"].iloc[i]: round(float(w[i]), 5) for i in big}}
        core.say("   heaviest " + ", ".join(f"{k} {v:+.4f}" for k, v in list(held["sets"][nm]["largest"].items())[:25]))
        out[nm] = np.round(x[n:], 5)
        if nm == PRIMARY:
            out["placebo"] = np.round(x[n:][deal], 5)
        del Z
    core.say(f"\nthe curve: {held['curve']['weights']} on terms over {held['curve']['spread']}\nthe numbers' correlations on the live rows\n"
             + out[[*SETS, "placebo"]].corr().round(3).to_string())
    out.to_csv(core.out_dir() / "leftover_live.csv", index=False)
    (core.out_dir() / "leftover_live.json").write_text(json.dumps(held, indent=1) + "\n")


if __name__ == "__main__":
    core.main(run)

"""lab.report: one experiment's score a runner read against the BSP, against earlier runs, blended, with the miss memory, and in money.

Everything is paired on the same whole races. Intervals are 90%, races resampled whole (1,000 draws, seed 7, the draws of
scripts/compare_quick.py). Negative error and cross-entropy differences and positive skill and concordance ones favour the experiment.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from research.lab.core import BANDS, BAR, DRAWS, GRID, KEY, ROOT, SEED, log_sums, out_dir, say


class Races:
    """The runners read, their races, and every total a race needs. p is always a log share, one a runner read."""

    def __init__(self, lab, rows):
        self.lab, self.rows, m = lab, rows, lab.meta.iloc[rows]
        self.m = m
        self.g = pd.factorize(m["race"])[0]
        self.G = int(self.g.max()) + 1
        self.lb = np.log(m["bfsp"].to_numpy(float))
        self.lq = self.soft(-self.lb)
        self.q, self.won = np.exp(self.lq), np.nan_to_num(m["won"].to_numpy(float))
        self.fold = lab.fold[rows]
        self.count = self.sum(np.ones(len(rows)))
        self.ref = self.sum((self.q - self.won) ** 2)
        rng = np.random.default_rng(SEED)
        self.W = np.stack([np.bincount(i, minlength=self.G) for i in rng.integers(0, self.G, (DRAWS, self.G), dtype=np.int32)]).astype(np.float64)
        # every pair of runners of a race with a finishing position that differs: the first finished better
        pos = m["placing"].to_numpy(float)
        o = np.lexsort((pos, self.g))
        o = o[np.isfinite(pos[o])]
        c = np.bincount(self.g[o], minlength=self.G)
        after = np.repeat(np.cumsum(c), c) - np.arange(len(o)) - 1       # how many of its race come after each
        i = np.repeat(np.arange(len(o)), after)
        j = i + 1 + np.arange(len(i)) - np.repeat(np.cumsum(after) - after, after)
        self.a, self.b = o[i], o[j]
        k = pos[self.a] < pos[self.b]
        self.a, self.b = self.a[k], self.b[k]
        self.pairs = np.bincount(self.g[self.a], minlength=self.G).astype(float)

    def sum(self, x):
        return np.bincount(self.g, x, self.G)

    def soft(self, u):
        return u - log_sums(u, self.g, self.G)[self.g]

    def stats(self, p) -> dict:
        d = p[self.a] - p[self.b]
        return {"err": np.abs(-p - self.lb), "ce": self.q * (self.lq - p), "brier": (np.exp(p) - self.won) ** 2,
                "conc": np.bincount(self.g[self.a], (d > 0) + 0.5 * (d == 0), self.G)}

    def level(self, s) -> dict:
        return {"error": s["err"].mean(), "ce": 1e3 * s["ce"].sum() / self.G, "brier_skill": 1 - s["brier"].sum() / self.ref.sum(),
                "concordance": s["conc"].sum() / self.pairs.sum()}

    def ratio(self, num, den) -> tuple:
        """(value, low, high) of sum(num) / sum(den), both a race."""
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (self.W @ num) / (self.W @ den)
            v = num.sum() / den.sum()
        return (float(v), float(np.nanquantile(z, .05)), float(np.nanquantile(z, .95))) if np.isfinite(z).any() else (float(v), np.nan, np.nan)

    def paired(self, s, r) -> dict:
        """s less r."""
        return {"error": self.ratio(self.sum(s["err"] - r["err"]), self.count), "ce": self.ratio(1e3 * self.sum(s["ce"] - r["ce"]), np.ones(self.G)),
                "brier_skill": self.ratio(self.sum(r["brier"] - s["brier"]), self.ref), "concordance": self.ratio(s["conc"] - r["conc"], self.pairs)}

    def within(self, s, r, mask) -> tuple:
        w = mask.astype(float)
        return self.ratio(self.sum((s["err"] - r["err"]) * w), self.sum(w)), self.ratio(1e3 * self.sum((s["ce"] - r["ce"]) * w), self.sum(self.q * w))


def _iv(t, f="+.5f") -> str:
    return f"{t[0]:{f}} ({t[1]:{f}} to {t[2]:{f}})"


def _line(name, lv) -> str:
    return (f"  {name:28s} error {lv['error']:.4f}  cross-entropy {lv['ce']:7.2f}  Brier skill {lv['brier_skill']:+.4f}  "
            f"concordance {lv['concordance']:.4f}")


def _pair(name, d) -> str:
    return (f"  {name:28s} error {_iv(d['error'])}  cross-entropy {_iv(d['ce'], '+.2f')}  Brier skill {_iv(d['brier_skill'])}  "
            f"concordance {_iv(d['concordance'])}")


def blend(R: Races, p, a) -> tuple:
    """softmax(w p + (1 - w) a), w the best mean error on the earlier folds; one half on the first. (log share, {fold: w})"""
    mixes = [R.soft(w * p + (1 - w) * a) for w in GRID]
    errs = np.stack([np.abs(-m - R.lb) for m in mixes])
    out, at = np.empty(len(p)), {}
    for f in np.unique(R.fold):
        past, now = R.fold < f, R.fold == f
        k = int(errs[:, past].mean(1).argmin()) if past.any() else len(GRID) // 2
        out[now], at[int(f)] = mixes[k][now], float(round(GRID[k], 2))
    return out, at


class Memory:
    """The miss memory on a price of ours (model/miss_memory.backtest, own and riv, the frozen coefficients), its index of runs built once."""

    def __init__(self, R: Races, p):
        from model import miss_memory as mm
        coef = json.loads((ROOT / "data" / "models" / "miss_memory.json").read_text())["coef"]
        self.R, self.coef = R, {t: float(coef[t]) for t in ("own", "riv")}
        m = R.m
        code = m["code"].astype(str)
        past = pd.DataFrame({"date": m["race_date"].to_numpy(), "race": m["race"].to_numpy(), "horse": m["horse_name"].to_numpy(), "track": m["track"].to_numpy(),
                             "race_type": code.map(mm._CODE_TYPE).fillna("").to_numpy(), "code": code.to_numpy(), "dist": m["dist"].to_numpy(),
                             "price": np.exp(-p), "jockey": "", "trainer": "", "bsp": m["bfsp"].to_numpy(float)})
        self.p, self.book, _ = mm.frame(past)
        self.g = pd.factorize(self.p["race"])[0]

    def on(self, p) -> np.ndarray:
        i = self.p.index.to_numpy()
        mean = lambda x: (np.bincount(self.g, x) / np.bincount(self.g))[self.g]  # noqa: E731
        miss = self.R.lb[i] + p[i]
        s = self.book.solve(miss - mean(miss), self.coef)[1]
        shift = np.zeros(len(p))
        shift[i] = s - mean(s)
        return self.R.soft(p - shift)


class Money:
    """The owner's staking (scripts/clv_betfair.py): every horse whose expected CLV under the closing model, fitted on the months before, is at
    least 3%, backed to win GBP250 at the morning average price and closed at the BSP; commission off a race's net winnings."""

    def __init__(self, R: Races):
        m = R.m
        self.d = pd.DataFrame({"race_date": m["race_date"].to_numpy(), "race": (m["race_date"] + "|" + m["track"] + "|" + m["race_time"]).to_numpy(),
                               "morningwap": m["wap"].to_numpy(float), "morning_vol": m["wap_vol"].to_numpy(float),
                               "bsp": m["wap_bsp"].to_numpy(float), "won": R.won > 0, "g": R.g})
        self.R = R

    def line(self, name, b) -> tuple:
        rate = self.R.ratio(100 * b["clv"], b["staked"])
        n = {"bets": int(b["bets"].sum()), "staked": b["staked"].sum(), "clv": b["clv"].sum(), "clv_pct": rate, "clv_a_day": b["clv"].sum() / b["days"],
             "held": b["result"].sum()}
        return n, (f"  {name:28s} {n['bets']:6,} bets, turnover GBP{n['staked']:,.0f}, net CLV GBP{n['clv']:+,.0f} ({_iv(rate, '+.2f')}%), "
                   f"GBP{n['clv_a_day']:+.2f} a day; held GBP{n['held']:+,.0f}")

    def less(self, b, r) -> dict:
        """b less r: GBP a day as staked, and at r's turnover (the rates' difference on r's stakes)."""
        W, n = self.R.W, b["days"]
        rate = lambda x: x["clv"].sum() / x["staked"].sum()  # noqa: E731
        with np.errstate(invalid="ignore", divide="ignore"):
            z = ((W @ b["clv"]) / (W @ b["staked"]) - (W @ r["clv"]) / (W @ r["staked"])) * (W @ r["staked"]) / n
        z0 = (rate(b) - rate(r)) * r["staked"].sum() / n
        d = (W @ (b["clv"] - r["clv"])) / n
        q = lambda x: (float(np.nanquantile(x, .05)), float(np.nanquantile(x, .95)))  # noqa: E731
        return {"a_day": (float((b["clv"] - r["clv"]).sum() / n), *q(d)), "a_day_equal_stakes": (float(z0), *q(z))}


def _bets(d: pd.DataFrame, G: int) -> dict | None:
    """One price's bets (d: Money.d with predicted_bfsp), summed a race."""
    from model import race_book as rb
    w = rb.whole_races(d, field=d.groupby("race").size()).sort_values(["race_date", "race", "predicted_bfsp"]).reset_index(drop=True)
    s = rb.expected_clv_walk_forward(w) if len(w) else w
    if s.empty:
        return None
    b = rb.to_win_selection(s, bar=BAR, race_col="g")
    g = b["g"].to_numpy(int)
    return {"days": s["race_date"].nunique(), "races": s["race"].nunique(), "from": s["race_date"].min(), "to": s["race_date"].max(),
            **{c: np.bincount(g, b[c].to_numpy(float), G) for c in ("bets", "staked", "clv", "result")}}


def _all_bets(d: pd.DataFrame, G: int, jobs: dict) -> dict:
    """_bets for each price, a process each (the closing model is refitted a month and every race drawn by itself). Plain programs, not
    multiprocessing: an experiment's threads do not survive a fork, and a spawned child would run the experiment again."""
    with tempfile.TemporaryDirectory() as tmp:
        run, env = {}, {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(ROOT)}
        for i, (name, p) in enumerate(jobs.items()):
            f = os.path.join(tmp, f"{i}.pkl")
            with open(f, "wb") as h:
                pickle.dump((d.assign(predicted_bfsp=np.exp(-p)), G), h)
            run[name] = (f, subprocess.Popen([sys.executable, "-m", "research.lab.score", f], env=env, cwd=ROOT))
        got = {}
        for name, (f, proc) in run.items():
            if proc.wait():
                raise RuntimeError(f"the bets of {name} failed")
            with open(f + ".out", "rb") as h:
                got[name] = pickle.load(h)
    return got


def report(lab, tag, u, rows=None, against=("gate_fxhm", "cx2")) -> dict:
    t0 = time.time()
    u = np.asarray(u, float).ravel()
    if rows is not None:
        rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows, np.int64)
        if len(u) == len(rows):
            full = np.full(lab.n, np.nan)
            full[rows] = u
            u = full
    if len(u) != lab.n:
        raise ValueError(f"{len(u):,} scores for {lab.n:,} runners" + ("" if rows is None else f" ({len(rows):,} rows)"))
    want = (lab.fold >= 0) | (lab.fold == -2)
    if rows is not None:
        want &= np.isin(np.arange(lab.n), rows)
    want &= np.isfinite(u)
    if want[lab.fold == -2].any() and want[lab.fold >= 0].any():
        want &= lab.fold >= 0                      # the live days are read on their own: rows=lab.live_rows()[1]
        say("  (the live rows are left out here: report them on their own)")
    bases = {}
    for a in dict.fromkeys(("gate_fxhm", *against)):
        try:
            b = lab.base(a)
            if np.isfinite(b[want]).mean() > 0.5:
                bases[a] = b
            else:
                say(f"  {a}: no prices on these rows, left out")
        except Exception as e:  # noqa: BLE001 - a base that cannot be fetched is said and the rest is read
            say(f"  {a}: {type(e).__name__}: {e}; left out")
    use = want.copy()
    for b in bases.values():
        use &= np.isfinite(b)
    whole = np.bincount(lab.race, ~use, lab.R) == 0
    use &= whole[lab.race]
    rows = np.flatnonzero(use)
    d = lab.meta["race_date"].to_numpy()
    if not len(rows):
        raise ValueError(f"{tag}: no whole race with a score and every base")
    R = Races(lab, rows)
    say(f"\n=== {tag}: {len(rows):,} runners in {R.G:,} races, {d[rows[0]]} to {d[rows[-1]]}; {int(want.sum()) - len(rows):,} scored runners dropped "
        f"(a race with a runner unscored or unpriced by a base) ===")
    p = R.soft(u[rows])
    price = {"race_date": lab.meta["race_date"], "track": lab.meta["track"], "race_time": lab.meta["race_time"], "horse_name": lab.meta["horse_name"]}
    pd.DataFrame({k: v.to_numpy()[rows] for k, v in price.items()} | {"predicted_bfsp": np.exp(-p)})[KEY + ["predicted_bfsp"]].to_csv(out_dir() / f"{tag}.csv", index=False)
    B = {a: R.soft(b[rows]) for a, b in bases.items()}
    S = {a: R.stats(b) for a, b in B.items()}
    mine = R.stats(p)
    out = {"tag": tag, "runners": len(rows), "races": R.G, "from": d[rows[0]], "to": d[rows[-1]], "level": {tag: R.level(mine), **{a: R.level(s) for a, s in S.items()}}}
    say("Levels: mean |log(price / BSP)|; race cross-entropy to the BSP book over the BSP's own, x1000")
    for a, lv in out["level"].items():
        say(_line(a, lv))
    say(f"{tag} less each, 90% race interval")
    out["paired"] = {a: R.paired(mine, s) for a, s in S.items()}
    for a, x in out["paired"].items():
        say(_pair(f"less {a}", x))
    code, bsp = R.m["code"].to_numpy(), np.exp(R.lb)
    cuts = [(f"fold {k}", R.fold == k) for k in np.unique(R.fold)] + [(c, code == c) for c in ("flat", "aw", "hurdle", "chase", "nhflat")] \
        + [(f"BSP {lo:g}-{hi:g}" if hi < 1e6 else f"BSP {lo:g}+", (bsp >= lo) & (bsp < hi)) for lo, hi in BANDS]
    out["cuts"] = {}
    for a, s in S.items():
        say(f"  against {a}, by fold, code and BSP: runners, error here, difference; cross-entropy difference")
        for name, k in cuts:
            if k.any():
                e, c = R.within(mine, s, k)
                out["cuts"].setdefault(a, {})[name] = {"n": int(k.sum()), "error": float(mine["err"][k].mean()), "d_error": e, "d_ce": c}
                say(f"    {name:12s} {int(k.sum()):8,} {mine['err'][k].mean():.4f}  {_iv(e)}  {_iv(c, '+.2f')}")
    out["blend"], mixes = {}, {}
    say("Blends (geometric; the weight on the experiment is the best on the earlier folds, one half on the first)")
    for a in S:
        mixes[a], w = blend(R, p, B[a])
        s = R.stats(mixes[a])
        out["blend"][a] = {"weights": w, "level": R.level(s), "less_base": R.paired(s, S[a]), "less_experiment": R.paired(s, mine)}
        say(_line(f"with {a}", out["blend"][a]["level"]) + f"  weights {list(w.values())}")
        say(_pair(f"  less {a}", out["blend"][a]["less_base"]))
        say(f"  {'  less ' + tag:28s} error {_iv(out['blend'][a]['less_experiment']['error'])}")
    say(f"  [{time.time() - t0:.0f}s]")
    try:
        M = Memory(R, p)
        own = R.stats(M.on(p))
        out["memory"] = {"level": {tag: R.level(own)}, "paired": {}}
        say("The same with the miss memory on both sides (own and rivals' misses, frozen coefficients)")
        say(_line(tag, out["memory"]["level"][tag]))
        for a in S:
            r, s = R.stats(M.on(B[a])), R.stats(M.on(mixes[a]))
            out["memory"]["level"] |= {a: R.level(r), f"blend with {a}": R.level(s)}
            out["memory"]["paired"] |= {a: R.paired(own, r), f"blend with {a}": R.paired(s, r)}
            say(_line(a, R.level(r)))
            say(_line(f"blend with {a}", R.level(s)))
            say(_pair(f"less {a}", out["memory"]["paired"][a]))
            say(_pair(f"blend less {a}", out["memory"]["paired"][f"blend with {a}"]))
    except Exception as e:  # noqa: BLE001
        say(f"  the miss memory was not read: {type(e).__name__}: {e}")
    say(f"  [{time.time() - t0:.0f}s]")
    try:
        out["matched"] = _matched(lab, R, rows, tag, p)
    except Exception as e:  # noqa: BLE001
        say(f"  the curve-matched reading was not made: {type(e).__name__}: {e}")
    say(f"  [{time.time() - t0:.0f}s]")
    try:
        out["money"] = _money(R, tag, p, B, mixes)
    except Exception as e:  # noqa: BLE001
        say(f"  the money was not read: {type(e).__name__}: {e}")
    out["seconds"] = round(time.time() - t0, 1)
    (out_dir() / f"{tag}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    say(f"=== {tag}: {out['seconds']:.0f}s, prices in {out_dir() / (tag + '.csv')} ===")
    return out


def _matched(lab, R, rows, tag, p) -> dict:
    """The reading that decides (24 Dec 2026): each price with the miss memory (as the 03:00 run holds it: a miss two days old), then with its curve
    redrawn on the earlier folds by the same freedom, because a redrawn curve lowers the error and earns nothing; and what the experiment adds to
    the pool of two members (the composite's and the race cross-entropy one, weights by price, none below zero)."""
    from research.lab import pool
    fold = R.fold
    if len(np.unique(fold)) < 2 or (fold < 0).any():
        say("Curve matched: not read (it needs two scored folds)")
        return {}
    B = {n: R.soft(lab.base(n)[rows]) for n in ("gate_fxhm", "cx2", "fxhm_rx16_stn")}
    if not all(np.isfinite(b).all() for b in B.values()):
        raise ValueError("a member has no price on some of these rows")
    M = pool.Memory(R.m, lag=2)
    pos = lambda *m: pool.pool_smooth(np.column_stack(m), R.lb, R.g, fold, "pos", first=np.unique(fold)[1])[0]  # noqa: E731
    two = pos(B["cx2"], B["fxhm_rx16_stn"])
    prices = {tag: p, "gate_fxhm": B["gate_fxhm"], "cx2": B["cx2"], "half (gate, cx2)": R.soft((B["gate_fxhm"] + B["cx2"]) / 2), "pool (cx2, rx16)": two,
              f"pool (cx2, rx16, {tag})": pos(B["cx2"], B["fxhm_rx16_stn"], p), f"pool (rx16, {tag})": pos(B["fxhm_rx16_stn"], p)}
    late = np.flatnonzero(fold > np.unique(fold)[0])
    Q = Races(lab, rows[late])
    S = {}
    for n, u in prices.items():
        m = M.on(u)
        S[n] = {"raw": Q.stats(Q.soft(u[late])), "memory": Q.stats(Q.soft(m[late])),
                "curve": Q.stats(Q.soft(pool.curve(m, R.lb, R.g, fold, first=np.unique(fold)[1])[late]))}
    out = {"runners": len(late), "level": {n: {k: Q.level(s) for k, s in v.items()} for n, v in S.items()}, "paired": {}}
    say(f"Curve matched, {len(late):,} runners of folds {', '.join(str(int(f)) for f in np.unique(fold)[1:])}: error (cross-entropy) raw, with the memory, "
        "and with its curve redrawn on the earlier folds")
    for n, v in out["level"].items():
        say(f"  {n:34s}" + "".join(f"  {k} {x['error']:.4f} ({x['ce']:.2f})" for k, x in v.items()))
    for a, b in ((tag, "gate_fxhm"), (tag, "cx2"), (f"pool (cx2, rx16, {tag})", "pool (cx2, rx16)"), (f"pool (rx16, {tag})", "pool (cx2, rx16)"),
                 ("pool (cx2, rx16)", "gate_fxhm")):
        d = out["paired"][f"{a} less {b}"] = Q.paired(S[a]["curve"], S[b]["curve"])
        say(_pair(f"{a} less {b}", d))
    return out


def _money(R, tag, p, B, mixes) -> dict:
    m, out = Money(R), {}
    jobs = {tag: p, **({"gate_fxhm": B["gate_fxhm"], "blend with gate_fxhm": mixes["gate_fxhm"]} if "gate_fxhm" in B else {})}
    got = _all_bets(m.d, R.G, jobs)
    if got[tag] is None:
        say("Money: no data found (too few whole races with a Betfair morning price)")
        return out
    b = got[tag]
    say(f"Money: GBP250 to win on every horse whose expected CLV is at least {100 * BAR:.0f}%, at the morning average price, closed at the BSP; "
        f"{b['races']:,} whole races on {b['days']} days, {b['from']} to {b['to']}")
    for a, x in got.items():
        if x is not None:
            out[a], text = m.line(a, x)
            say(text)
    for a in got:
        if a != "gate_fxhm" and got.get("gate_fxhm") is not None and got[a] is not None:
            z = out[a]["less_gate_fxhm"] = m.less(got[a], got["gate_fxhm"])
            say(f"  {a + ' less gate_fxhm':28s} GBP a day {_iv(z['a_day'], '+.2f')} as staked, {_iv(z['a_day_equal_stakes'], '+.2f')} at gate_fxhm's turnover")
    return out


if __name__ == "__main__":                      # _all_bets' child: one price's bets
    with open(sys.argv[1], "rb") as f:
        r = _bets(*pickle.load(f))
    with open(sys.argv[1] + ".out", "wb") as f:
        pickle.dump(r, f)

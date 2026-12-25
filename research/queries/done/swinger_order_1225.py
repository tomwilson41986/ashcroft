"""Which pair does each of the Tote's three swinger dividends belong to? (diagnostic of forecasts-1225's one PASS, 25 Dec 2026)

The Tote's answer lists three dividends without naming the pairs. forecasts_1225.py took them as 1st+2nd, 1st+3rd, 2nd+3rd because that
order fitted best of the two it tried. If the order is another one, a cheap pair is handed a dear pair's dividend and looks like a gold mine.
Printed: which order the dividends follow, and rule S1 (the favourite with the 2nd favourite, GBP 1 a race) under each, with the SMALLEST of
the three dividends, which no wrong order can flatter. Read-only; text only; nothing is bet."""
import importlib.util
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
spec = importlib.util.spec_from_file_location("f", os.path.join("research", "queries", "done", "forecasts_1225.py"))
f = importlib.util.module_from_spec(spec)
sys.modules["f"] = f
spec.loader.exec_module(f)

days = f.days_of()
R, P = f.read_tote(days)
D = f.read_db()
races = [x for x in f.build(R, P, D, None, None) if "swinger" in x["pools"]]
names = {k: g["k"].tolist() for k, g in D.groupby("race", sort=False)}
R = R.assign(k=R["name"].map(f.bp.normalise_horse))
cloth = R.assign(c=pd.to_numeric(R["cloth"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")).drop_duplicates(["race_date", "k"], keep=False).set_index(["race_date", "k"])["c"]
rows = []
for x in races:
    x["S"] = f.tc.swinger_matrix(x["p"], x["gam"], x["dlt"])
    a, b, c = x["abc"]
    nm = names[x["race"]]
    num = {i: cloth.get((x["day"], nm[i]), np.nan) for i in (a, b, c)}
    d = [v if v else np.nan for v in x["pools"]["swinger"]["D"]]
    by_no = sorted((a, b, c), key=lambda i: num[i]) if all(np.isfinite(v) for v in num.values()) else None
    rows.append({"x": x, "d": d, "abc": (a, b, c), "no": by_no})
ok = [r for r in rows if np.isfinite(r["d"]).all()]
dd = np.array([r["d"] for r in ok])
print(f"races with three swinger dividends {len(ok):,} of {len(rows):,}; cloth numbers for all three {sum(r['no'] is not None for r in ok):,}")
print(f"the list as given: rising {np.mean((np.diff(dd, axis=1) >= 0).all(1)):.1%}, falling {np.mean((np.diff(dd, axis=1) <= 0).all(1)):.1%} (either is 16.7% by chance); median by place in the list {np.median(dd, axis=0).round(2)}")

P3 = list(itertools.permutations(range(3)))
pairs = lambda t: [(t[0], t[1]), (t[0], t[2]), (t[1], t[2])]  # noqa: E731
print("\nrank correlation of each pair's fair chance with 1/dividend, and how often each order is the best fit of the six (16.7% by chance)")
fits = {}
for base in ("finishing order", "cloth number"):
    use = [r for r in ok if base == "finishing order" or r["no"] is not None]
    ch = np.array([[r["x"]["S"][i, j] for i, j in pairs(r["abc"] if base == "finishing order" else r["no"])] for r in use])
    dv = np.array([r["d"] for r in use])
    err = np.array([np.abs(np.log(ch[:, p]) + np.log(dv) - (np.log(ch) + np.log(dv)).mean(1, keepdims=True)).sum(1) for p in P3])
    best = err.argmin(0)
    for i, p in enumerate(P3):
        lab = ",".join(("12", "13", "23")[j] for j in p)
        r = pd.Series(ch[:, p].ravel()).corr(pd.Series(1 / dv.ravel()), method="spearman")
        fits[(base, p)] = r
        print(f"   {base:16s} {lab:9s} correlation {r:.3f}   best fit in {np.mean(best == i):.1%} of {len(use):,}")
top = max(fits, key=fits.get)
print("   the best: ", top, round(fits[top], 3))


def s1(pay, label):
    """S1's return a race: the dividend this reading gives the favourite's pair with the second favourite, when both are in the first three."""
    z = []
    for r in ok:
        o = np.argsort(-r["x"]["p"], kind="stable")[:2]
        v = -1.0
        if set(o) <= set(r["abc"]):
            got = pay(r, tuple(sorted(o)))
            v = got - 1 if got is not None else -1.0
        z.append((r["x"]["day"], v))
    z = pd.DataFrame(z, columns=["day", "v"])
    g = np.random.default_rng(7)
    out = []
    for nm, q in (("SELECT", z[z.day <= "2026-11-15"]), ("CONFIRM", z[z.day > "2026-11-15"])):
        t = q.groupby("day")["v"].agg(["sum", "size"]).to_numpy(float)
        i = g.integers(0, len(t), (10000, len(t)))
        b = t[i, 0].sum(1) / t[i, 1].sum(1)
        out.append(f"{nm} {q.v.mean():+.1%} ({np.quantile(b, .05):+.1%} to {np.quantile(b, .95):+.1%}), {len(q)} races")
    print(f"   {label:46s} " + "; ".join(out))


def by(base, p):
    def pay(r, pr):
        t = r["abc"] if base == "finishing order" else r["no"]
        if t is None:
            return None
        return dict(zip([tuple(sorted(pairs(t)[j])) for j in p], r["d"])).get(pr)
    return pay


print("\nrule S1, GBP 1 a race on the favourite with the 2nd favourite")
s1(by("finishing order", (0, 1, 2)), "as forecasts-1225 read it (12, 13, 23)")
s1(by(*top), f"the best-fitting order ({top[0]}, {','.join(('12', '13', '23')[j] for j in top[1])})")
s1(lambda r, pr: min(r["d"]), "the SMALLEST of the three (cannot be flattered)")
s1(lambda r, pr: float(np.mean(r["d"])), "the average of the three")


def fitted(r, pr):
    """The dividends sorted against the chances: the likeliest pair gets the smallest."""
    prs = sorted((tuple(sorted(q)) for q in pairs(r["abc"])), key=lambda q: -r["x"]["S"][q])
    return dict(zip(prs, sorted(r["d"]))).get(pr)


s1(fitted, "smallest to the likeliest pair")
ch3 = np.array([sum(r["x"]["S"][i, j] for i, j in pairs(r["abc"])) for r in ok])
print(f"\nno order needed: the three winning pairs' share of the net pool, a third each: 1/dividends sum to {np.mean((1 / dd).sum(1)):.3f} a race against fair chances of {ch3.mean():.3f}; "
      f"over the fair (after the 30%) {np.mean((1 / dd).sum(1)) / ch3.mean():.2f}, where 1.43 is a pool as well judged as the SP")

"""benter-by-time-1224 (register in the ledger before the run; read-only): Benter's second stage by time of day on the
recorded books. Days BEFORE 22 Dec 2026 only: spread-close-forward-1222's test days are never opened (hard stop below).

The owner, 24 Dec 2026: "Blending with market a la Benter?" A conditional logit of (a) the BSP book and (b) the winner
on our price, the market's mid, the spread, the time to the off, the code, the price band and the rank.

Reads: the first whole book at 05:16, 06:00, 07:00, 08:00, 09:00, 10:00 and 12:00 UK (12 minutes' grace) and the last
at or before T-60, T-15 and T-5. A race-read counts when every active runner has a back price and our price. Inputs are
normalised over the card as it stood (later non-runners in, as live); errors are read on the horses that ran.
Walk-forward by day: a day is scored by weights fitted on the days before it (at least 14).

    A0     the served closing model (data/models/closing_model_novol.json: 0.774 market_now, 0.263 ours)
    A1     its two inputs refitted, every read
    A2     second-stage-1221's five inputs (market_now, ours, mid, mid x spread, ours x spread), fitted on the
           05:16-09:00 reads, as spread-close-replay-1221 fitted them
    A2t    the same five inputs fitted on the same mark's reads alone (does time matter at all?)
    B1     A2 + ours and mid x time to the off, and x time x spread: weights smooth in time and spread
    B2     B1 + ours and mid x jumps and x all-weather, + the race's mean spread
    B3     B2 + the shape by price: squares, and the gap (ours less mid) x favourite, x 21 and longer
    B3_nr  B3 fitted to the SETTLED book: each runner's cut/BSP, the later non-runners holding what the cuts remove
    A2_win A2 fitted to the winner; A2_mix to the BSP book plus 0.03 of the winner (dev window: a race's BSP book is
           worth about 36 results for a weight, rev/benter c_followup.py, so the winner's fair share is about 1/36)
Interactions carry a ridge, its strength chosen on the last 5 earlier days. Not in the served trader anywhere.

PRIMARY (one rule): B3 less A2, race KL to the BSP book, all reads 05:16-09:00. PROMISING if the 90% day-bootstrap
interval lies below zero, it is below zero from 22 Nov as well (the served recipe's days), and mean |log error| is not
resolved worse. Everything else is descriptive. A pass changes nothing: closing_spread.json stays frozen to 1 Mar 2027;
the next step would be a registered replay on days after its reading.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
UK = ZoneInfo("Europe/London")
FIRST = date.fromisoformat(os.environ.get("BENTER_FIRST", "2026-10-12"))
LAST = date.fromisoformat(os.environ.get("BENTER_LAST", "2026-12-21"))
if LAST >= date(2026, 12, 22):
    raise SystemExit("refused: days from 22 Dec 2026 belong to spread-close-forward-1222")
WARM, GRACE, OUT = 14, timedelta(minutes=12), "out/benter_1224"
CLOCK = ("05:16", "06:00", "07:00", "08:00", "09:00", "10:00", "12:00")
BEFORE = {"T-60": 60, "T-15": 15, "T-5": 5}
MORNING = CLOCK[:5]
SERVED_FROM = "2026-11-22"                      # the served blend (gate_stn) from this card
AW = ("kempton", "lingfield", "wolverhampton", "southwell", "newcastle", "chelmsford", "dundalk")
B_SERVED = (0.7740312675756482, 0.2626841875491709)
A2 = ["lm", "lf", "lmid", "lmid_s", "lf_s"]
B1 = A2 + ["lf_t", "lmid_t", "lf_ts", "lmid_ts"]
B2 = B1 + ["lf_j", "lmid_j", "lf_a", "lmid_a", "lf_r", "lmid_r"]
B3 = B2 + ["lf2", "lmid2", "gap_fav", "gap_long"]
RIDGE = (3e-4, 3e-3, 3e-2, 3e-1)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
pd.set_option("display.max_columns", 60)


# ------------------------------------------------------------------------------------------------ the recorded reads
def at(d, hhmm):
    h, m = (int(x) for x in hhmm.split(":"))
    return datetime(d.year, d.month, d.day, h, m, tzinfo=UK).astimezone(timezone.utc)


def day_panel(day: str):
    try:
        from model import race_book as rb
        from research.arms import core as ac
        from research.strat100 import data_b
        d = date.fromisoformat(day)
        with data_b._memo_s3():
            D = ac.load_day(d, "win")
            if D is None:
                return day, None, "no data found: price file or books"
            rem = data_b.removals_of(data_b.read_raw(day))
        price = {(str(m), int(s)): float(p) for m, s, p in
                 D.preds[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)}
        rows, seen, dropped = [], 0, 0
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED" and t < m.start
                     and not getattr(b, "inplay", False)]
            picks = {}
            for hh in CLOCK:
                x = [p for p in polls if at(d, hh) <= p[0] <= at(d, hh) + GRACE]
                if x:
                    picks[hh] = x[0]
            for nm, mins in BEFORE.items():
                x = [p for p in polls if m.start - timedelta(minutes=mins) - GRACE <= p[0] <= m.start - timedelta(minutes=mins)]
                if x:
                    picks[nm] = x[-1]
            for mark, (t, b) in picks.items():
                seen += 1
                act = [(s, q) for s, q in b.runners.items() if q.status == "ACTIVE"]
                if len(act) < 2 or any(not q.back or not price.get((m.market_id, s), 0) > 1 for s, q in act):
                    dropped += 1
                    continue
                back = np.array([q.back[0][0] for _, q in act], float)
                lay = np.array([q.lay[0][0] if q.lay else np.nan for _, q in act], float)
                st = [D.settled.get((m.market_id, s)) for s, _ in act]
                f = pd.DataFrame({
                    "day": day, "race": m.market_id, "mark": mark, "t": t, "mto": (m.start - t).total_seconds() / 60,
                    "venue": str(m.venue), "name": str(m.name), "country": str(m.country), "sel": [int(s) for s, _ in act],
                    "back": back, "size": [q.back[0][1] for _, q in act], "lay": lay,
                    "now": rb.market_now(back, lay), "ours": [price[(m.market_id, s)] for s, _ in act],
                    "bsp": [x[0] if x else np.nan for x in st],
                    "won": [float(x[1] == "WINNER") if x else np.nan for x in st]})
                f["cut"] = data_b.cut_factor(rem, f["race"], f["sel"].astype("int64"), pd.to_datetime(f["t"], utc=True), 0.0)
                rows.append(f)
        note = f"{seen} race-reads, {dropped} not whole"
        return day, (pd.concat(rows, ignore_index=True) if rows else None), note
    except Exception:  # noqa: BLE001 -- said, the day left out
        return day, None, "error: " + traceback.format_exc(limit=4)


# --------------------------------------------------------------------------------------------------- the second stage
def lsm(u, g, n):
    m = np.full(n, -np.inf)
    np.maximum.at(m, g, u)
    z = u - m[g]
    return z - np.log(np.bincount(g, np.exp(z), n))[g]


def fit(X, y, g, ridge=0.0, pen=None, b0=None):
    """Conditional logit by Newton: y sums to 1 a race (a book or a winner); a ridge on the columns ``pen`` marks."""
    g = pd.factorize(g)[0]
    n, k = g.max() + 1, X.shape[1]
    P = np.diag((np.zeros(k) if pen is None else np.asarray(pen, float)) * ridge * n + 1e-6 * n)
    b = np.zeros(k) if b0 is None else b0.copy()
    lp = lsm(X @ b, g, n)
    L = float((y * lp).sum() - b @ P @ b / 2)
    for _ in range(50):
        p = np.exp(lp)
        ex = np.column_stack([np.bincount(g, p * X[:, j], n) for j in range(k)])
        H = (X * p[:, None]).T @ X - ex.T @ ex + P
        step, t = np.linalg.solve(H, X.T @ (y - p) - P @ b), 1.0
        while True:
            lp2 = lsm(X @ (b + t * step), g, n)
            L2 = float((y * lp2).sum() - (b + t * step) @ P @ (b + t * step) / 2)
            if L2 >= L - 1e-10 or t < 1e-4:
                break
            t /= 2
        gain, b, lp, L = L2 - L, b + t * step, lp2, L2
        if gain < 1e-8 * n:
            break
    r = (y - np.exp(lp))[:, None] * X
    return b, H, np.column_stack([np.bincount(g, r[:, j], n) for j in range(k)]), g


def features(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values(["day", "race", "mark", "sel"], kind="stable").reset_index(drop=True)
    p["rr"] = p["race"] + "|" + p["mark"]
    g = pd.factorize(p["rr"])[0]
    n = g.max() + 1
    lq = lambda x: lsm(-np.log(np.asarray(x, float)), g, n)  # noqa: E731
    has = p["lay"].gt(1)
    mid = np.sqrt(p["back"] * p["lay"].where(has, p["back"]))
    p["lm"], p["lf"], p["lmid"] = lq(p["now"]), lq(p["ours"]), lq(mid)
    p["spr"] = np.where(has, np.log(p["lay"].where(has, 1.0) / p["back"]), np.log(2.0)).clip(0, 1.5)
    tau = np.log(p["mto"].clip(1, 1200) / 300.0)                       # 0 at five hours out
    rs = pd.Series(p["spr"]).groupby(g).transform("mean")
    name = p["name"].str.lower()
    jump = name.str.contains(r"hrd|chs|hurdle|chase|nhf|inhf|bumper|hunt").to_numpy(float)
    aw = (p["venue"].str.lower().str.contains("|".join(AW)).to_numpy() & (jump == 0)).astype(float)
    p["code"] = np.where(jump == 1, "jumps", np.where(aw == 1, "all-weather", "turf flat"))
    fav = pd.Series(p["lmid"]).groupby(g).transform("max").eq(p["lmid"]).to_numpy(float)
    gap = p["lf"] - p["lmid"]
    for c, x in (("s", p["spr"]), ("t", tau), ("ts", tau * p["spr"]), ("j", jump), ("a", aw), ("r", rs)):
        p[f"lf_{c}"], p[f"lmid_{c}"] = p["lf"] * x, p["lmid"] * x
    p["lf2"], p["lmid2"], p["gap_fav"] = p["lf"] ** 2, p["lmid"] ** 2, gap * fav
    p["gap_long"] = gap * (p["lmid"] < np.log(1 / 21)).astype(float)
    ran = p["bsp"].gt(1)
    p["ran"] = ran
    iv = (1.0 / p["bsp"]).where(ran, 0.0)
    p["q"] = iv / np.bincount(g, iv, n)[g]                             # the BSP book of the horses that ran
    win = p["won"].fillna(0.0)
    p["one"] = np.bincount(g, win, n)[g] == 1
    p["y"] = win
    c = p["cut"].where(ran).groupby(g).transform("max").fillna(1.0).clip(upper=1.0)
    nr = np.exp(p["lmid"]).where(~ran, 0.0)
    share = np.bincount(g, nr, n)[g]
    c = np.where(share > 0, c, 1.0)
    p["q_nr"] = np.where(ran, p["q"] * c, np.divide(nr * (1 - c), share, out=np.zeros(len(p)), where=share > 0))
    ok = np.bincount(g, ran, n)[g] >= 2
    return p[ok].reset_index(drop=True)


def ci(x: pd.DataFrame, col: str, draws=10_000):
    """mean a race-read and its 90% interval, days drawn with replacement"""
    a = x.groupby("day")[col].agg(["sum", "size"]).to_numpy(float)
    if len(a) < 5:
        return "too few days"
    i = np.random.default_rng(7).integers(0, len(a), (draws, len(a)))
    v = a[i, 0].sum(1) / a[i, 1].sum(1)
    return f"{a[:, 0].sum() / a[:, 1].sum():+.5f} ({np.quantile(v, .05):+.5f} to {np.quantile(v, .95):+.5f})"


ARMS = {"A1": (["lm", "lf"], "q", "all"), "A2": (A2, "q", "morning"), "A2t": (A2, "q", "mark"), "B1": (B1, "q", "all"),
        "B2": (B2, "q", "all"), "B3": (B3, "q", "all"), "B3_nr": (B3, "q_nr", "all"), "A2_win": (A2, "y", "morning"),
        "A2_mix": (A2, "mix", "morning")}


def walk(p: pd.DataFrame) -> pd.DataFrame:
    days = sorted(p["day"].unique())
    p["mix"] = np.where(p["one"], (p["q"] + 0.03 * p["y"]) / 1.03, p["q"])
    dn = p["day"].map({d: i for i, d in enumerate(days)}).to_numpy()
    ran, morn, mark = p["ran"].to_numpy(), p["mark"].isin(MORNING).to_numpy(), p["mark"].to_numpy()
    one, rr = p["one"].to_numpy(), pd.factorize(p["rr"])[0]
    cols = {a: p[c].to_numpy(float) for a, (c, _, _) in ARMS.items()}
    p["A0"] = B_SERVED[0] * p["lm"] + B_SERVED[1] * p["lf"]
    U = {a: np.full(len(p), np.nan) for a in ARMS}
    last, lam = {}, {}
    for k in range(WARM, len(days)):
        te = dn == k
        for a, (c, tgt, where) in ARMS.items():
            y = p[tgt].to_numpy(float)
            base = (dn < k) & (np.ones(len(p), bool) if tgt == "q_nr" else ran) & (one if tgt == "y" else True)
            X, pen = cols[a], np.array([0.0] * min(5, len(c)) + [1.0] * max(0, len(c) - 5))
            for mk in (np.unique(mark[te]) if where == "mark" else [None]):
                tr = base & (morn if where == "morning" else (mark == mk) if mk is not None else True)
                if len(np.unique(rr[tr])) < 100:
                    continue
                if pen.any() and (k - WARM) % 7 == 0:                   # the ridge: chosen weekly on the last 5 days
                    fitd, val, s = tr & (dn < k - 5), tr & (dn >= k - 5), {}
                    gv = pd.factorize(rr[val])[0]
                    for r in RIDGE:
                        b = fit(X[fitd], y[fitd], rr[fitd], r, pen)[0]
                        s[r] = float((y[val] * lsm(X[val] @ b, gv, gv.max() + 1)).sum())
                    lam[a] = max(s, key=s.get)
                b = fit(X[tr], y[tr], rr[tr], lam.get(a, 0.0), pen, last.get((a, mk)))[0]
                last[(a, mk)] = b
                q = te if mk is None else te & (mark == mk)
                U[a][q] = X[q] @ b
    print("the last fits' weights")
    for (a, mk), b in last.items():
        print(f"  {a:7s}{mk or '':6s} ridge {lam.get(a, 0.0):<7} " + ", ".join(f"{c} {v:+.3f}" for c, v in zip(ARMS[a][0], b)))
    s = p.assign(**U)
    return s[s[list(ARMS)].notna().all(axis=1)].reset_index(drop=True)


def report(s: pd.DataFrame):
    names = ["market mid", "ours", "A0", *ARMS]
    s["market mid"], s["ours_u"] = s["lmid"], s["lf"]
    s = s[s.groupby("rr")["ran"].transform("sum") >= 2].copy()
    gf = pd.factorize(s["rr"])[0]
    full = {a: np.exp(lsm(s["ours_u" if a == "ours" else a].to_numpy(float), gf, gf.max() + 1)) for a in names}
    keep = s["ran"].to_numpy()
    r = s[keep].reset_index(drop=True)
    g = pd.factorize(r["rr"])[0]
    n = g.max() + 1
    H = np.bincount(g, r["q"] * np.log(r["q"]), n)
    head = r.drop_duplicates("rr")[["day", "mark", "code", "one", "rr"]].reset_index(drop=True)
    for a in names:
        lp = np.log(full[a][keep])
        lp = lp - np.log(np.bincount(g, np.exp(lp), n))[g]
        r["e_" + a] = np.abs(lp - np.log(r["q"]))
        head["kl_" + a] = H - np.bincount(g, r["q"] * lp, n)
        head["ll_" + a] = np.where(head["one"], np.bincount(g, r["y"] * lp, n), np.nan)
    order = [m for m in (*CLOCK, *BEFORE) if m in set(head["mark"])]
    print(f"\nscored {len(head):,} race-reads of {r['race'].nunique():,} races on {head['day'].nunique()} days "
          f"({head['day'].min()} to {head['day'].max()})")
    print("\n1. KL to the BSP book, by mark\n" + head.groupby("mark")[["kl_" + a for a in names]].mean().loc[order]
          .rename(columns=lambda c: c[3:]).assign(reads=head.groupby("mark").size()).round(5).to_string())
    print("\n2. mean |log error| against the BSP, by mark\n" + r.groupby("mark")[["e_" + a for a in names]].mean().loc[order]
          .rename(columns=lambda c: c[2:]).round(4).to_string())
    m = head[head["mark"].isin(MORNING)]
    late = head[~head["mark"].isin(MORNING)]
    print("\n3. paired differences in KL (negative is better), 90% day bootstrap")
    for a, b in (("A1", "A0"), ("A2", "A0"), ("A2t", "A2"), ("B1", "A2"), ("B2", "B1"), ("B3", "B2"), ("B3", "A2"),
                 ("B3_nr", "B3"), ("A2_win", "A2"), ("A2_mix", "A2")):
        for tag, x in (("05:16-09:00", m), ("  from 22 Nov", m[m["day"] >= SERVED_FROM]), ("  later marks", late)):
            print(f"   {a} less {b:3s} {tag:13s} {ci(x.assign(z=x['kl_' + a] - x['kl_' + b]), 'z')}")
    x = r[r["mark"].isin(MORNING)]
    print("   PRIMARY, |log error|: B3 less A2 05:16-09:00 " + ci(x.assign(z=x["e_B3"] - x["e_A2"]), "z"))
    wk = pd.to_datetime(m["day"]).dt.strftime("%G-W%V")
    print("\n   by week, B3 less A2 (KL, 05:16-09:00)\n" + (m["kl_B3"] - m["kl_A2"]).groupby(wk).agg(["mean", "size"]).round(5).T.to_string())
    print("\n4. the winner's log likelihood a race (mnats) against A2, by target and arm, 05:16-09:00")
    for a in ("market mid", "ours", "A0", "A1", "B3", "B3_nr", "A2_win", "A2_mix"):
        z = m[m["one"]]
        print(f"   {a:11s} {ci(z.assign(z=1000 * (z['ll_' + a] - z['ll_A2'])), 'z')}")
    band = pd.cut(x["bsp"], [1, 3, 5, 8, 13, 21, 51, 1001])
    for nm, k in (("BSP band", band), ("code", x["code"]), ("spread", pd.cut(x["spr"], [-1, .05, .1, .25, .5, 2]))):
        t = x.groupby(k, observed=True)[["e_" + a for a in ("market mid", "ours", "A0", "A2", "B3", "B3_nr")]].mean()
        print(f"\n5. mean |log error| 05:16-09:00 by {nm}\n" + t.rename(columns=lambda c: c[2:]).assign(n=x.groupby(k, observed=True).size()).round(4).to_string())
    print("\n6. expected CLV against what it came to (05:16-09:00, back >= ours, back <= 200, every read a row; after the "
          "non-runners' cuts; a delayed-key book price is not a fill)")
    q = s.assign(**{"p_" + a: full[a] for a in names})[keep & s["mark"].isin(MORNING).to_numpy()]
    q = q[(q["back"] >= q["ours"]) & (q["back"] <= 200)]
    real = np.maximum(1.01, q["back"] * q["cut"]) / q["bsp"] - 1
    tab = {}
    for a in ("A0", "A2", "B3", "B3_nr"):
        e = pd.cut(q["back"] * q["p_" + a] - 1, [-1, -.1, 0, .03, .05, .08, .12, .2, 9])
        tab[a], tab["n_" + a] = real.groupby(e, observed=True).mean(), real.groupby(e, observed=True).size()
    print(pd.DataFrame(tab).round(4).to_string())
    print("\n7. one best-level bet a horse at its first read over a 3% bar (to win GBP400, GBP15-200, the size offered), "
          "GBP a day of CLV x stake, descriptive")
    q["ord"] = q["mark"].map({c: i for i, c in enumerate(CLOCK)})
    q["stake"] = np.minimum(np.clip(400 / (q["back"] - 1), 15, 200), q["size"])
    days = sorted(m["day"].unique())
    G = {}
    for a in ("A0", "A2", "B1", "B3", "B3_nr"):
        k = q[(q["back"] * q["p_" + a] - 1 >= 0.03) & (q["stake"] >= 2)].sort_values(["day", "ord"]).drop_duplicates(["race", "sel"])
        v = k["stake"] * (np.maximum(1.01, k["back"] * k["cut"]) / k["bsp"] - 1)
        G[a] = v.groupby(k["day"]).sum().reindex(days, fill_value=0.0)
        print(f"   {a:6s} bets {len(k):5d} stake {k['stake'].sum():9,.0f} CLV {v.sum() / max(k['stake'].sum(), 1):+.2%} GBP a day {G[a].mean():+.2f}")
    for a, b in (("A2", "A0"), ("B3", "A2"), ("B3_nr", "B3")):
        print(f"   {a} less {b} GBP a day {ci(pd.DataFrame({'day': days, 'z': (G[a] - G[b]).to_numpy()}), 'z')}")


def benter_table(p: pd.DataFrame):
    """Benter's own table at each mark: pseudo R2 of the public, ours and both on the winner, and the weights."""
    print("\n8. Benter's table by time to the off (all days, no walk-forward: 2 weights a mark; day-clustered se)")
    out = []
    order = [m for m in (*CLOCK, *BEFORE) if m in set(p["mark"])]
    for mk in order:
        for since in ("", SERVED_FROM):
            w = p[p["mark"].eq(mk) & p["ran"] & p["one"] & p["day"].ge(since)]
            if w["rr"].nunique() < 150:
                continue
            g = pd.factorize(w["rr"])[0]
            n = g.max() + 1
            day = pd.factorize(w.drop_duplicates("rr")["day"])[0]
            y, q = w["y"].to_numpy(float), w["q"].to_numpy(float)
            L0 = -np.log(np.bincount(g)).sum()
            row = {"mark": mk, "from": since or "all", "races": n, "median mto": w["mto"].median()}
            for nm, c in (("mid", ["lmid"]), ("ours", ["lf"]), ("both", ["lmid", "lf"])):
                X = w[c].to_numpy(float)
                b, H, S, _ = fit(X, y, w["rr"])
                row["R2 " + nm] = 1 - float((y * lsm(X @ b, g, n)).sum()) / L0
                if nm == "both":
                    S = pd.DataFrame(S).groupby(day).sum().to_numpy()
                    se = np.sqrt(np.diag(np.linalg.inv(H) @ S.T @ S @ np.linalg.inv(H)))
                    row.update({"w mid": b[0], "se mid": se[0], "w ours": b[1], "se ours": se[1]})
                    bq = fit(X, q, w["rr"])[0]
                    row.update({"to BSP: mid": bq[0], "to BSP: ours": bq[1]})
            lb = np.log(q)[:, None]
            row["R2 BSP"] = 1 - float((y * lsm(lb[:, 0], g, n)).sum()) / L0
            row["dR2 ours"] = row["R2 both"] - row["R2 mid"]
            out.append(row)
    print(pd.DataFrame(out).round(4).to_string(index=False))


def main():
    tic = time.time()
    os.makedirs(OUT, exist_ok=True)
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    parts = []
    with ProcessPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 2) - 1))) as ex:
        for d, f, note in ex.map(day_panel, days):
            print(f"-- {d}: {0 if f is None else len(f):,} rows; {note}", flush=True)
            if f is not None:
                parts.append(f)
    if not parts:
        raise SystemExit("no data found")
    raw = pd.concat(parts, ignore_index=True)
    assert raw["day"].max() < "2026-12-22"
    raw.to_csv(f"{OUT}/panel.csv.gz", index=False)
    p = features(raw)
    print(f"rows {len(raw):,} -> {len(p):,}; races {p['race'].nunique():,}; days {p['day'].nunique()}; later non-runners "
          f"{(~p['ran']).mean():.1%} of rows; no lay {(~p['lay'].gt(1)).mean():.1%}; {(time.time() - tic) / 60:.0f} min")
    for f in (benter_table, lambda x: report(walk(x))):
        try:
            f(p)
        except Exception:  # noqa: BLE001 -- the panel is saved; the other part still prints
            print(traceback.format_exc())
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

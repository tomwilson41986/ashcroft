"""The sequence layer: our price corrected by the horse's last runs, each with what our own price got wrong on it and on
the rivals it met since (24 Dec 2026; seqlab's seq_gb and seq_net, made to the rules of the 03:00 run).

Not wired to the predictions. It would stand in the place of model/miss_memory.py (whose shift is one of its inputs), on
the same price: ``price`` is ALWAYS our price before this layer and before the memory, or it would cancel itself.

    H = History(past, coef)              every earlier run, with our price on it where we made one
    X = columns(rows, H)                 the columns below, for one card or for a whole history at once (the same code)
    m = fit(rows, H)                     trees (seeds 1 and 2) and, where torch is installed, a small attention net
    apply(today, H, m)                   seq_shift (race-centred, log share) and price_seq, the race's book kept

``facts`` makes both frames from race_results' columns (or the card made to match them).

THE CLOCK. At 03:00 UTC on day d the results table ends on day d - 2: every run, result and miss is read from d - 2 back
(LAG), a run over MAX_AGE days old is not read, and the running rates obey the same cut. In columns R(un) = race_results'
row of that earlier race, P = our price stored on the day (predictions/<day>.csv; the out-of-sample folds before that),
C = this morning's card.

A MISS is log(our price / BSP) less its race's mean: above zero, the market had the horse shorter than we did.

19 columns a run, r1_ (the latest) to r5_, missing where there is no such run:
  y      R    log share of the BSP book, race-centred             yn     R    the same share + log n
  nfp    R    2 x (share of the field beaten) - 1, -0.7 unplaced  fin    R    finished (a place is recorded)
  lbsc   R    pounds beaten, race-centred, cut at 20, / 8         n      R    log field - 2.2
  trip   R    log furlongs - 2.3                                  going  R    -2 firm to 3 heavy, / 2
  cls    R    (class - 4) / 2, missing in Ireland                 miss   P,R  our miss on that run, cut at 3
  ago    R,C  log days since / 3 - 1                              gap    R    log days from the run before it / 3 - 1
  track  R,C  the same course as today                            dtrip  R,C  its trip less today's, logs
  dgoing R,C  its going less today's, / 2                         code   R,C  the same code as today
  dcls   R,C  its class less today's, / 2
  riv    P,R  the misses of the horses it met there on THEIR runs since, 2.718^(-days/120) each, summed / (weight + 3), x 4
  rivn   P,R  log(1 + that weight) / 2
16 of today: u, un (our log share, race-centred and + log n; P), n, trip, going, cls, hcap, mdn, five code flags (C: the race type is
the one model/card_enrich.py writes on the card in the table's words), and dsl, held, none (days since the latest run READ, how
many of the last 12 are held, no run held; R,C).
mem      P,R,C  the miss memory's shift with its served coefficients at the same cut (sign turned to a log share). It is
         miss_memory.apply's own number given the runs to d - 2 (tests/test_seq_layer.py).

Nothing here was dropped for want of the 03:00 data. Two things differ from the results the layer learns from: n is the
field declared on the card (later non-runners in it), and the going is the card's.

A HOLE in our prices (no price of ours from 28 March to 30 September 2026) blanks the misses, never the results: ``hole``
= (days before the race that it ends, its length) blanks them in every column. ``dealt`` draws such holes for training.

READ on the served recipe's folds (gate_fxhm, 141,867 runners, 28 Dec 2024 to 27 Mar 2026, each fold fitted on the rows before it,
no jockey in those files; development folds, not registered; the memory's three numbers were themselves fitted on four of the five).
Error, then race cross-entropy to the BSP book x1000:
  the price 0.3643 67.69; with the memory 0.3537 65.01; the control (trees and net on CONTROL alone, averaged as the layer's are)
  0.3501 65.12; the trees here 0.3483 64.08; the net 0.3479 64.08; their mean 0.3466 63.62 (on the half and half with the composite
  member, 0.3547: 0.3456, 0.3426, 0.3405, 0.3405, 0.3391). The mean is 0.0034 (0.0032 to 0.0037) under the control, and 0.0033 after
  each one's own walk-forward price curve: half of what it gains on the memory is the sequence, half a redrawn price.
  The share of a race's pairs put in the BSP's order: price 0.8737, memory 0.8769, control 0.8770, the mean 0.8786.
  A year it was never read on (the older price, fitted inside it, 75,072 runners, June to December 2024): 0.0032 (0.0028 to 0.0035)
  under the control, 0.0029 under the memory. Without today's going, or without the older price anywhere, the trees gain the same.
  A hole of 187 days ending 30, 60, 90 days before costs the mean 0.0050, 0.0021, 0.0012; fitted with dealt holes it reads 0.3509,
  0.3483, 0.3475 in the three (plain 0.3516, 0.3488, 0.3479) and 0.3471 with none. So holes=True is the form to keep while a hole is
  inside MAX_AGE (to 3 January 2028), and holes=False after it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import miss_memory as mm

LAG, BACK, LONG, MAX_AGE, TAU, K = 2, 5, 12, mm.MAX_AGE, mm.TAU, 3.0
COEF_FILE = Path(__file__).resolve().parent.parent / "data/models/miss_memory.json"
RUN = ["y", "yn", "nfp", "fin", "lbsc", "n", "trip", "going", "cls", "miss", "ago", "gap", "track", "dtrip", "dgoing", "code", "dcls", "riv", "rivn"]
CARD = ["u", "un", "n", "trip", "going", "cls", "hcap", "mdn", "dsl", "held", "none", "flat", "aw", "hurdle", "chase", "nhflat"]
NAMES = CARD + ["mem"] + [f"r{t + 1}_{c}" for t in range(BACK) for c in RUN]
CONTROL = CARD + ["mem"]
NEED = mm.NEED + ["kind", "going", "cls"]
PAST = NEED + ["bsp", "placing", "lbsc"]
GB = dict(objective="huber", alpha=0.5, learning_rate=0.04, num_leaves=31, min_child_samples=300, feature_fraction=0.5,
          bagging_fraction=0.8, bagging_freq=1, max_bin=127, verbosity=-1)
ROUNDS, SEEDS, WARM = 250, (1, 2), 90
#: how many days before a training race its dealt hole ends, its length, and the share of races given one
HOLE_ENDS, HOLE_DAYS, HOLE_SHARE = (0, 120), 187, 0.5
B = 100_000


def facts(df: pd.DataFrame, price, bsp=None) -> pd.DataFrame:
    """The input contract from rows in the results table's columns; with ``bsp`` the past's (placing and pounds beaten too)."""
    col = lambda c: df.get(c, pd.Series("", index=df.index)).fillna("").astype(str)  # noqa: E731
    out = mm._facts(df, price, bsp).assign(kind=col("race_type"), going=col("going_description"),
                                           cls=pd.to_numeric(col("race_class").str.extract(r"(\d)")[0], errors="coerce"))
    if bsp is None:
        return out
    from model.form_windows import run_measures
    lbsc = run_measures(df.reset_index(drop=True))["lbsc"]
    return out.assign(placing=pd.to_numeric(df["placing_numerical"], errors="coerce"), lbsc=lbsc)


def _going(s: pd.Series) -> np.ndarray:
    g = s.fillna("").astype(str).str.lower()
    has = lambda x: g.str.contains(x)  # noqa: E731
    return np.select([has("heavy"), has("soft") & has("good"), has("soft|yield|slow"), has("firm") & has("good"), has("firm|fast")], [3., 1., 2., -1., -2.], 0.)


def _cen(x, g, G):
    """x less its race's mean over the values known."""
    ok = np.isfinite(x)
    return x - (np.bincount(g, np.where(ok, x, 0.), G) / np.maximum(np.bincount(g, ok, G), 1))[g]


def log_share(price, g, G=None):
    """-log(price) less its race's log-sum over the prices known; NaN where unknown."""
    u = -np.log(np.where(np.asarray(price, float) > 0, price, np.nan))
    return softmax(u, g, G)


def softmax(u, g, G=None):
    G = int(np.max(g)) + 1 if G is None else G
    v = np.where(np.isfinite(u), u, -np.inf)
    m = np.full(G, -np.inf)
    np.maximum.at(m, g, v)
    m[~np.isfinite(m)] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.log(np.bincount(g, np.exp(v - m[g]), G))
        return np.where(np.isfinite(u), u - m[g] - s[g], np.nan)


class _Rows:
    """The facts of some rows as arrays: a card's or a history's."""

    def __init__(self, x: pd.DataFrame):
        self.day = (pd.to_datetime(x["date"]) - pd.Timestamp("2020-01-01")).dt.days.to_numpy(np.int64)
        self.g = pd.factorize(x["date"].astype(str) + "|" + x["race"].astype(str))[0]
        self.G = int(self.g.max()) + 1 if len(x) else 0
        self.n = np.bincount(self.g, minlength=self.G)
        self.lpn = np.log(self.n[self.g].astype(float))
        self.key = x["horse"].map(mm.horse_key).to_numpy()
        self.track, self.jky = x["track"].map(mm._track_key).to_numpy(), x["jockey"].map(mm.name_key).to_numpy()
        d = pd.to_numeric(x["dist"], errors="coerce").to_numpy(float)
        self.trip = np.log(np.where(d > 0, d, np.nan))
        self.going, self.cls = _going(x["going"]), pd.to_numeric(x["cls"], errors="coerce").to_numpy(float)
        k = x["kind"].fillna("").astype(str).str.lower()
        self.hcap = (k.str.contains("handicap|nursery") & ~k.str.contains("non-handicap")).to_numpy(float)
        self.mdn = k.str.contains("maiden|novice|juvenile|beginner|bumper").to_numpy(float)
        self.disc = mm.discipline(x["race_type"], x["code"])
        self.price = pd.to_numeric(x["price"], errors="coerce").to_numpy(float)
        self.price = np.where(self.price > 1, self.price, np.nan)
        self.u = log_share(self.price, self.g, self.G)


class History:
    """Every earlier run that has a BSP, with our price on it where there is one. Rows in any order; read-only."""

    def __init__(self, past: pd.DataFrame, coef: dict | None = None):
        miss = [c for c in PAST if c not in past.columns]
        if miss:
            raise ValueError(f"missing columns {miss}")
        self.coef = dict(coef) if coef is not None else json.loads(COEF_FILE.read_text())["coef"]
        x = past[PAST].copy()
        x["date"] = pd.to_datetime(x["date"]).dt.strftime("%Y-%m-%d")
        x["bsp"] = pd.to_numeric(x["bsp"], errors="coerce")
        x["_h"] = x["horse"].map(mm.horse_key)
        x = x[(x["bsp"] > 1) & (x["_h"] != "")].drop_duplicates(["date", "race", "_h"], keep="last")
        x = x[x.groupby(["date", "race"])["_h"].transform("size") > 1].sort_values(["date", "race", "_h"], kind="stable")
        self.index, x = x.index, x.reset_index(drop=True)
        r = self.r = _Rows(x)
        g, G, n = r.g, r.G, len(x)
        y = log_share(x["bsp"], g, G)
        known = np.isfinite(r.price)
        known &= np.bincount(g, known, G)[g] > 1
        self.y, self.known = y, known
        self.miss = _cen(np.where(known, np.log(np.where(known, r.price, 1.) / x["bsp"].to_numpy()), np.nan), g, G)
        pos, N = pd.to_numeric(x["placing"], errors="coerce").to_numpy(float), r.n[g].astype(float)
        fin = pos > 0
        self.runs = np.column_stack([
            _cen(y, g, G), y + r.lpn, 2 * np.where(fin, np.clip(1 - (pos - 1) / np.maximum(N - 1, 1), 0, 1), 0.15) - 1, fin,
            np.clip(pd.to_numeric(x["lbsc"], errors="coerce").to_numpy(float), -20, 20) / 8, r.lpn - 2.2, r.trip - 2.3, r.going / 2,
            (r.cls - 4) / 2, np.clip(self.miss, -3, 3)])
        self.horses, r.h = np.unique(r.key, return_inverse=True)
        self.tracks, r.t = np.unique(r.track, return_inverse=True)
        self.riders, r.j = np.unique(r.jky, return_inverse=True)
        self.r0 = np.r_[0, np.cumsum(r.n)]                                     # rows lie race by race
        self.o = np.lexsort((r.day, r.h))
        self.keys = (r.h * B + r.day)[self.o]
        self.pos = np.empty(n, np.int64)
        self.pos[self.o] = np.arange(n)
        self.t0 = int(r.day.max()) if n else 0
        self.dec = np.exp((r.day - self.t0) / TAU) * known
        sums = lambda v, o: np.r_[0., np.cumsum(v[o])]  # noqa: E731
        z = np.where(known, np.clip(self.miss, -3, 3), 0.)
        self.c1, self.c0 = sums(z * self.dec, self.o), sums(self.dec, self.o)
        # the memory's adjusted miss (its own sign), solved over the days before each race as miss_memory solves it
        self.adj = np.zeros(n)
        if known.any():
            book = mm._Book(x[known].reset_index(drop=True))
            raw, sh, b = -self.miss[known], np.zeros(int(known.sum())), np.array(list(self.coef.values()), float)
            mean = lambda s: (np.bincount(book.race, s) / book.nr)[book.race]  # noqa: E731
            for _ in range(mm.PASSES - 1):
                sh = book.terms(raw + mean(sh), np.ones(len(raw)), tuple(self.coef)) @ b
            self.adj[known] = raw + mean(sh)
        self.m1 = sums(self.adj * self.dec, self.o)
        self.jo = np.lexsort((r.day, r.j))
        self.jkeys, self.j1, self.j0 = (r.j * B + r.day)[self.jo], sums(self.adj * self.dec, self.jo), sums(self.dec, self.jo)
        self.kn = self.o[known[self.o]]                                        # the priced runs, by horse and day
        self.kkeys = (r.h * B + r.day)[self.kn]

    # ------------------------------------------------------------------ reading it from some rows
    def _place(self, x: pd.DataFrame) -> _Rows:
        q = _Rows(x)
        for a, names, key in (("h", self.horses, q.key), ("t", self.tracks, q.track), ("j", self.riders, q.jky)):
            i = np.minimum(np.searchsorted(names, key), max(len(names) - 1, 0)) if len(names) else np.zeros(len(key), int)
            setattr(q, a, np.where((names[i] == key) & (key != ""), i, -1) if len(names) else np.full(len(key), -1))
        return q

    def _span(self, keys, who, day, a, hole):
        """(from, to, hole from, hole to): positions in ``keys`` of who's runs from position a up to the clock's cut."""
        k = who.astype(np.int64) * B + day
        a = np.searchsorted(keys, who.astype(np.int64) * B) if a is None else a
        b = np.maximum(np.searchsorted(keys, k - self.lag + 1), a)
        if hole is None:
            return a, b, a, a
        e, m = hole
        lo, hi = (np.where(e >= 0, np.searchsorted(keys, k - e - s), a) for s in (m, 0))
        return a, b, np.clip(lo, a, b), np.clip(hi, a, b)

    def _since(self, q, i, j, hole, c1, who=None):
        """For pairs (row i, its earlier run j): the decayed sum over j's rivals' runs after j, of c1's values and of 1."""
        r, m = self.r, self.r.n[self.r.g[j]]
        off = np.repeat(np.arange(len(j)), m)
        z = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + self.r0[r.g[j]][off]
        ok = r.h[z] != q.h[i][off]
        if who is not None:
            ok &= who[z]
        off, z = off[ok], z[ok]
        k = i[off]
        a, b, lo, hi = self._span(self.keys, r.h[z], q.day[k], self.pos[z] + 1, None if hole is None else (hole[0][k], hole[1]))
        e = np.exp(-(q.day[i] - self.t0) / TAU)
        return (np.bincount(off, c[b] - c[a] - c[hi] + c[lo], len(j)) * e for c in (c1, self.c0))

    def _memory(self, q, hole):
        """miss_memory's shift (its sign, not centred) for the rows of q, from the runs the clock allows."""
        n, terms, r, have = len(q.h), {}, self.r, q.h >= 0
        start = np.searchsorted(self.kkeys, q.h.astype(np.int64) * B + q.day - MAX_AGE)
        end = np.maximum(np.searchsorted(self.kkeys, q.h.astype(np.int64) * B + q.day - self.lag + 1), start)
        cnt = np.where(have, end - start, 0)
        i = np.repeat(np.arange(n), cnt)
        first = np.cumsum(cnt) - cnt
        j = self.kn[np.repeat(end, cnt) - 1 - (np.arange(cnt.sum()) - np.repeat(first, cnt))] if cnt.sum() else np.zeros(0, int)
        age = q.day[i] - r.day[j]
        keep = np.ones(len(i), bool) if hole is None else ~((hole[0][i] >= 0) & (age > hole[0][i]) & (age <= hole[0][i] + hole[1]))
        c = np.r_[0, np.cumsum(keep)]
        ago = (c[1:] - 1 - c[first[i]])[keep] if len(i) else np.zeros(0, int)
        i, j, age = i[keep], j[keep], age[keep]
        gap = np.abs(q.trip[i] - r.trip[j])
        w = np.exp(-age / TAU - np.where(np.isfinite(gap), gap, 0.)) * mm.LAM ** ago * mm._code_weight(q.disc[i], r.disc[j])
        for t in self.coef:
            if t == "own":
                terms[t] = np.bincount(i, w * self.adj[j], n) / (np.bincount(i, w, n) + mm.K_OWN)
            elif t == "riv":
                s1, s0 = np.zeros(n), np.zeros(n)
                for a in range(mm.BACK):
                    p = ago == a
                    x1, x0 = self._since(q, i[p], j[p], hole, self.m1, self.known)
                    s1[i[p]] += w[p] * x1
                    s0[i[p]] += w[p] * x0
                terms[t] = s1 / (s0 + mm.K_RIV)
            elif t == "jky":
                a, b, lo, hi = self._span(self.jkeys, np.maximum(q.j, 0), q.day, None, hole)
                e = np.exp(-(q.day - self.t0) / TAU)
                s1, s0 = ((c[b] - c[a] - c[hi] + c[lo]) * e for c in (self.j1, self.j0))
                terms[t] = np.where(q.j >= 0, s1 / (s0 + mm.K_CONN), 0.)
            else:
                raise ValueError(f"no such term: {t}")
        return sum(float(b) * terms[t] for t, b in self.coef.items())

    def read(self, rows: pd.DataFrame, lag: int = LAG, hole=None, long: int = BACK):
        """(rows' facts, per-run values [n, long, 19], runs held [n, long], the memory's shift). ``rows`` need NEED."""
        self.lag, r = lag, self.r
        q = self._place(rows)
        n = len(q.h)
        if hole is not None:
            hole = (np.broadcast_to(np.asarray(hole[0], np.int64), (n,)), int(hole[1]))
        start = np.searchsorted(self.keys, q.h.astype(np.int64) * B + q.day - MAX_AGE)
        end = np.where(q.h >= 0, np.searchsorted(self.keys, q.h.astype(np.int64) * B + q.day - lag + 1), start)
        idx = end[:, None] - 1 - np.arange(LONG + 1)[None]
        have = idx >= start[:, None]
        q.held, q.dsl = np.minimum(np.maximum(end - start, 0), LONG), np.zeros(n)
        J = self.o[np.where(have, idx, 0)] if len(self.o) else np.zeros((n, LONG + 1), int)
        out = np.full((n, long, len(RUN)), np.nan)
        for t in range(long):
            i = np.flatnonzero(have[:, t])
            j, ago = J[i, t], q.day[i] - r.day[J[i, t]]
            if t == 0:
                q.dsl[i] = ago
            v = np.empty((len(i), len(RUN)))
            v[:, :10] = self.runs[j]
            if hole is not None:
                v[(hole[0][i] >= 0) & (ago > hole[0][i]) & (ago <= hole[0][i] + hole[1]), 9] = np.nan
            v[:, 10] = np.log1p(ago) / 3 - 1
            v[:, 11] = np.log1p(np.where(have[i, t + 1], r.day[j] - r.day[J[i, t + 1]], 0)) / 3 - 1
            v[:, 12], v[:, 13], v[:, 14] = r.t[j] == q.t[i], r.trip[j] - q.trip[i], (r.going[j] - q.going[i]) / 2
            v[:, 15], v[:, 16] = r.disc[j] == q.disc[i], (r.cls[j] - q.cls[i]) / 2
            if t < BACK:
                s1, s0 = self._since(q, i, j, hole, self.c1)
                v[:, 17], v[:, 18] = 4 * s1 / (s0 + K), np.log1p(np.maximum(s0, 0.)) / 2
            else:
                v[:, 17:] = 0.
            out[i, t] = v
        q.J, q.have = J[:, :long], have[:, :long]
        return q, out, q.have, _cen(self._memory(q, hole), q.g, q.G) if n else np.zeros(0)


def _card(q) -> np.ndarray:
    return np.column_stack([_cen(q.u, q.g, q.G), q.u + q.lpn, q.lpn - 2.2, q.trip - 2.3, q.going / 2, (q.cls - 4) / 2, q.hcap, q.mdn,
                            np.log1p(q.dsl) / 3 - 1, q.held / LONG, q.held == 0] + [q.disc == k for k in range(5)])


def columns(rows: pd.DataFrame, H: History, lag: int = LAG, hole=None) -> pd.DataFrame:
    """The 112 columns of ``rows`` (NAMES), float32, in their order and index. A horse with no run held has no run columns."""
    q, v, _, mem = H.read(rows, lag, hole)
    return pd.DataFrame(np.column_stack([_card(q), -mem, v.reshape(len(rows), -1)]).astype(np.float32), index=rows.index, columns=NAMES)


def tokens(rows: pd.DataFrame, H: History, lag: int = LAG, hole=None) -> dict:
    """The net's inputs: x [n, 12, 34] the last twelve runs, newest first (RUN with the unknown at 0, then: trip and going change
    without their sign, the same handicap status, the latest run, handicap, maiden, won, five codes, and flags for beaten
    margin, class and miss unknown), v the runs held, c the card."""
    q, a, v, _ = H.read(rows, lag, hole, LONG)
    r, J = H.r, q.J
    more = np.stack([np.abs(a[..., 13]), np.abs(a[..., 14]), r.hcap[J] == q.hcap[:, None], np.arange(LONG)[None] == np.zeros((len(J), 1)), r.hcap[J], r.mdn[J],
                     a[..., 2] >= 1 - 1e-9] + [r.disc[J] == k for k in range(5)] + [np.isnan(a[..., c]) for c in (4, 8, 9)], -1)
    x = np.nan_to_num(np.concatenate([a, more], -1)) * v[..., None]
    return {"x": x.astype(np.float32), "v": v, "c": np.nan_to_num(_card(q)).astype(np.float32), "g": q.g, "u": q.u}


def bare(T: dict, mem) -> dict:
    """The control net's inputs: the same card with the memory's shift beside it, and no runs."""
    n = len(mem)
    return {**T, "x": np.zeros((n, 1, T["x"].shape[2]), np.float32), "v": np.zeros((n, 1), bool), "c": np.column_stack([T["c"], mem]).astype(np.float32)}


def dealt(rows: pd.DataFrame, seed: int = 1224):
    """A hole a race for training rows: half the races none, the others HOLE_DAYS long, ending 0 to 120 days before."""
    g = pd.factorize(rows["date"].astype(str) + "|" + rows["race"].astype(str))[0]
    rng, G = np.random.default_rng(seed), int(g.max()) + 1
    return np.where(rng.random(G) < HOLE_SHARE, rng.integers(HOLE_ENDS[0], HOLE_ENDS[1] + 1, G), -1)[g], HOLE_DAYS


# ---------------------------------------------------------------------------------------------- the two learners
def fit_trees(X, target, seeds=SEEDS, threads: int = 1) -> list:
    """Small trees on the race-centred miss (a log share: y - u), one booster a seed; their mean is the correction."""
    import lightgbm as lgb
    ok = np.isfinite(target)
    d = lgb.Dataset(np.asarray(X, np.float32)[ok], np.asarray(target)[ok], params={"max_bin": GB["max_bin"], "verbosity": -1}, free_raw_data=False)
    return [lgb.train({**GB, "seed": s, "num_threads": threads}, d, ROUNDS) for s in seeds]


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))          # torch's approximate="tanh"


def forward(W: dict, T: dict) -> np.ndarray:
    """The net's correction (a log share, before the race's softmax) from its stored weights: numpy only."""
    lin = lambda k, x: x @ W[k + ".weight"].T + W[k + ".bias"]  # noqa: E731
    x, v, c, g = T["x"], T["v"], T["c"], T["g"]
    b, H = len(c), W["nul"].shape[-1]
    c = _gelu(lin("c.0", c))
    e = np.concatenate([np.broadcast_to(W["nul"], (b, 1, H)), lin("i.2", _gelu(lin("i.0", x)))], 1)
    a = (lin("q", c).reshape(b, 1, 4, 8) * lin("k", e).reshape(b, -1, 4, 8)).sum(-1) / 2.83
    a = np.where(np.concatenate([np.ones((b, 1), bool), v], 1)[..., None], a, -1e9)
    a = np.exp(a - a.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    p = (a[..., None] * lin("v", e).reshape(b, -1, 4, 12)).sum(1).reshape(b, 48)
    z = _gelu(lin("m.0", np.concatenate([c, p], 1)))
    G = int(g.max()) + 1
    mu = np.column_stack([np.bincount(g, k, G) for k in z.T]) / np.bincount(g, minlength=G)[:, None]
    return lin("o.2", _gelu(lin("o.0", np.concatenate([z, mu[g]], 1))))[:, 0]


def torch_net(runs: int, card: int, H: int = 48):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            act = lambda: nn.GELU(approximate="tanh")  # noqa: E731
            s.i, s.c = nn.Sequential(nn.Linear(runs, H), act(), nn.Linear(H, H)), nn.Sequential(nn.Linear(card, H), act())
            s.q, s.k, s.v, s.nul, s.dr = nn.Linear(H, 32), nn.Linear(H, 32), nn.Linear(H, 48), nn.Parameter(torch.zeros(1, 1, H)), nn.Dropout(.1)
            s.m, s.o = nn.Sequential(nn.Linear(H + 48, H), act()), nn.Sequential(nn.Linear(2 * H, H), act(), nn.Linear(H, 1))
            nn.init.zeros_(s.o[-1].weight)
            nn.init.zeros_(s.o[-1].bias)

        def forward(s, x, v, c, seg, k):
            b, c = len(c), s.c(c)
            e = torch.cat([s.nul.expand(b, 1, H), s.i(x)], 1)
            a = (s.q(c).view(b, 1, 4, 8) * s.k(e).view(b, -1, 4, 8)).sum(-1) / 2.83
            a = a.masked_fill(~torch.cat([torch.ones(b, 1, dtype=torch.bool), v], 1)[..., None], -1e9).softmax(1)
            z = s.m(s.dr(torch.cat([c, (a[..., None] * s.v(e).view(b, -1, 4, 12)).sum(1).reshape(b, 48)], -1)))
            mu = torch.zeros(k, H).index_add_(0, seg, z) / torch.zeros(k).index_add_(0, seg, torch.ones(b))[:, None]
            return s.o(torch.cat([z, mu[seg]], -1))[:, 0]
    return Net()


def fit_net(T: dict, y, keep, seed: int = 1, epochs: int = 4, lr: float = 2e-3, batch: int = 256) -> dict:
    """The attention net on whole races, started from our price; its weights as numpy arrays. ``y`` the BSP's log share,
    ``keep`` the rows to learn from (whole races; rows of T lie race by race)."""
    import torch
    torch.set_num_threads(1)
    g, n = T["g"], np.bincount(T["g"])
    if (np.diff(g) < 0).any():
        raise ValueError("rows must lie race by race")
    r0, x, v, c = np.r_[0, np.cumsum(n)], *(torch.from_numpy(T[k]) for k in "xvc")
    ok = np.asarray(keep) & np.isfinite(T["u"]) & np.isfinite(y)
    R = np.flatnonzero(np.bincount(g, ok) == n)
    u, y = torch.from_numpy(np.nan_to_num(T["u"])).float(), torch.from_numpy(np.nan_to_num(np.asarray(y, float))).float()
    torch.manual_seed(seed)
    rng, net, steps = np.random.default_rng(seed), torch_net(x.shape[2], c.shape[1]), epochs * -(-len(R) // batch)
    op = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(op, lr, total_steps=steps, pct_start=.15)
    net.train()
    for _ in range(epochs):
        p = rng.permutation(R)
        for a in range(0, len(p), batch):
            z = p[a:a + batch]
            m, k = n[z], len(z)
            rows = torch.from_numpy(np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + np.repeat(r0[z], m))
            seg = torch.from_numpy(np.repeat(np.arange(k), m))
            s = net(x[rows], v[rows], c[rows], seg, k) + u[rows]
            top = torch.full((k,), -1e9).scatter_reduce(0, seg, s, "amax").detach()
            s = s - top[seg] - torch.log(torch.zeros(k).index_add_(0, seg, torch.exp(s - top[seg])))[seg]
            loss = 3 * torch.nn.functional.smooth_l1_loss(s, y[rows], beta=.3) + 6 * (y[rows].exp() * (y[rows] - s)).sum() / k
            op.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            op.step()
            sch.step()
    return {k: w.detach().numpy().copy() for k, w in net.state_dict().items()}


def fit(rows: pd.DataFrame, H: History, keep=None, net: bool = True, holes: bool = True, control: bool = False, seeds=SEEDS, threads: int = 1) -> dict:
    """The layer fitted on ``rows`` (NEED and bsp; our price on every one learnt from), leaving out the first WARM days. With
    ``control`` also the same learners on the card and the memory's shift alone: m["control"], trees on the columns CONTROL, and
    m["control_nets"], nets on ``bare``, so that the layer less its control is the sequence and nothing else."""
    rows = rows.assign(_i=np.arange(len(rows))).sort_values(["date", "race"], kind="stable")
    keep = np.ones(len(rows), bool) if keep is None else np.asarray(keep, bool)[rows["_i"]]
    q = _Rows(rows)
    keep = keep & (q.day >= q.day.min() + WARM)
    y = log_share(rows["bsp"], q.g, q.G)
    hole = dealt(rows) if holes else None
    X = columns(rows, H, hole=hole)
    t = _cen(y - q.u, q.g, q.G)[keep]
    m = {"trees": fit_trees(X[keep], t, seeds, threads), "nets": [], "holes": holes}
    if control:
        m["control"] = fit_trees(X.loc[keep, CONTROL], t, seeds, threads)
    if net:
        T = tokens(rows, H, hole=hole)
        m["nets"] = [fit_net(T, y, keep, s) for s in seeds]
        if control:
            m["control_nets"] = [fit_net(bare(T, X["mem"]), y, keep, s) for s in seeds]
    return m


def shift(rows: pd.DataFrame, H: History, m: dict, lag: int = LAG, hole=None) -> np.ndarray:
    """The correction to our log share: the trees' mean, averaged with the nets' mean where there are nets."""
    q = _Rows(rows)
    X = columns(rows, H, lag, hole).to_numpy()
    s = _cen(np.mean([b.predict(X, num_threads=1) for b in m["trees"]], 0), q.g, q.G)
    if m["nets"]:
        T = tokens(rows, H, lag, hole)
        s = (s + _cen(np.mean([forward(W, T) for W in m["nets"]], 0), q.g, q.G)) / 2
    return s


def apply(today: pd.DataFrame, H: History, m: dict, lag: int = LAG) -> pd.DataFrame:
    """``today`` (NEED; one day or more, whole cards) with seq_shift and price_seq. The race's book is kept; a race with a price
    missing keeps its prices; a horse never seen before is corrected on the card alone."""
    miss = [c for c in NEED if c not in today.columns]
    if miss:
        raise ValueError(f"missing columns {miss}")
    q = _Rows(today)
    whole = np.bincount(q.g, np.isfinite(q.price), q.G)[q.g] == q.n[q.g]
    s = np.where(whole, shift(today, H, m, lag), 0.)
    book = lambda p: np.bincount(q.g, 1 / p, q.G)[q.g]  # noqa: E731
    px = np.where(whole, q.price, 2.)
    p = px * np.exp(-s)
    p *= book(p) / book(px)
    return today.assign(seq_shift=s, price_seq=np.where(whole, np.maximum(p, 1.01), pd.to_numeric(today["price"], errors="coerce")))


def save(m: dict, folder) -> None:
    """layer.json, one text file a booster and one npz a net."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    for k, b in enumerate(m["trees"]):
        b.save_model(str(d / f"trees_{k}.txt"))
    for k, w in enumerate(m["nets"]):
        np.savez(d / f"net_{k}.npz", **w)
    (d / "layer.json").write_text(json.dumps({"trees": len(m["trees"]), "nets": len(m["nets"]), "holes": bool(m.get("holes")), "names": NAMES}, indent=1))


def load(folder) -> dict:
    import lightgbm as lgb
    d = Path(folder)
    k = json.loads((d / "layer.json").read_text())
    if k["names"] != NAMES:
        raise ValueError("the layer was fitted on other columns")
    nets = [dict(np.load(d / f"net_{i}.npz")) for i in range(k["nets"])]
    return {"trees": [lgb.Booster(model_file=str(d / f"trees_{i}.txt")) for i in range(k["trees"])], "nets": nets, "holes": k["holes"]}

"""Neural nets on the lab's matrix, on 4 processors (torch, CPU). Shared by research/lab/exp/net_*.py.

Inputs, one float16 matrix for all the folds. Every cut, quantile and scale is read from fold 0's training rows, which end before the first
scored day, so no later fold's test rows are in them:
    g      each feature as a normal score of its training rank (ties at their middle rank, NaN at 0)
    z      each feature less its race's mean, over the race's spread shrunk to the usual one by K runners, held to +-6 (NaN at 0); features that
           do not vary inside a race have none
    flags  not known, for features missing in 2-98% of training rows, one a distinct pattern, the first MAX_FLAGS
    race   log runners and the code; the trip is the feature dist_furlongs. Category codes (*_cat) are no numbers: only net_embed reads them.
Loss, one setting, not searched: L1 on the race-centred log share + KL_W x the race's KL from the BSP book.
Length: the one-cycle's epochs are chosen on the last 91 days of fold 0's training rows (rising, stopped when longer is no better); then every
fold and seed is fitted on ALL its training rows at that length. Test rows choose nothing: their error is printed after each seed to be read.
Blocks are left out with run_net(groups_out=...).
Clock: seeds outside, folds inside; a fit that would pass LAB_MINUTES (220) from the start is not begun, and the text says what was fitted.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.special import ndtri
from torch import nn

T0 = time.time()
THREADS = int(os.environ.get("LAB_THREADS", 4))
MINUTES = float(os.environ.get("LAB_MINUTES", 220))
K, MAX_FLAGS, KNOTS, SAMPLE, CLIP = 8.0, 256, 1000, 100_000, 6.0
KL_W, VAL_DAYS, HOLDOUT = 2.0, 91, "2026-03-28"
torch.set_num_threads(THREADS)


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


class Inputs:
    """The rows of the folds with a BSP, in race order. Everything below is by position in `rows`."""

    def __init__(self, lab, cats=False, groups_out=()):
        m, folds = lab.meta, lab.folds()
        rows = np.unique(np.concatenate([np.concatenate([tr, te]) for _, tr, te in folds]))
        day, y = m["race_date"].astype(str).str[:10].to_numpy()[rows], np.asarray(lab.y)[rows]
        assert day.max() < HOLDOUT, "a row of the locked holdout or later"
        keep = np.isfinite(y)
        say(f"{len(rows):,} rows in the folds, {(~keep).sum():,} without a BSP left out")
        rows, day, y = rows[keep], day[keep], y[keep]
        race = m["race"].to_numpy()[rows]
        s = np.flatnonzero(np.r_[True, race[1:] != race[:-1]])
        assert len(s) == len(np.unique(race)), "races must be contiguous"
        self.rows, self.day, self.start, self.size, self.N = rows, day, s, np.diff(np.r_[s, len(rows)]), len(lab.y)
        self.y = torch.from_numpy((y - np.repeat(np.log(np.add.reduceat(np.exp(y), s)), self.size)).astype(np.float32))
        at = np.full(self.N, -1)
        at[rows] = np.arange(len(rows))
        self.folds = [(k, at[tr][at[tr] >= 0], at[te][at[te] >= 0]) for k, tr, te in folds]
        fit = self.folds[0][1]
        assert day[fit].max() < min(day[te].min() for _, _, te in self.folds), "fold 0's training rows must end before every test row"
        self.names = lab.names_of(groups_out=groups_out) if groups_out else list(lab.names)
        self._numbers(lab, fit)
        self.cats, self.levels = self._codes(lab, fit) if cats else (None, {})

    def _one(self, lab, name, fit, isfit):
        x = np.asarray(lab.col(name))[self.rows].astype(np.float64)
        ok, s, n = np.isfinite(x), self.start, self.size
        v = x[fit]
        v = np.sort(v[np.isfinite(v)])
        v = v[::max(len(v) // SAMPLE, 1)]
        u, first, c = np.unique(v, return_index=True, return_counts=True)
        if len(v) < 1000 or len(u) < 2:
            return None
        p = (first + c / 2) / len(v)
        k = np.unique(np.searchsorted(p, np.linspace(p[0], p[-1], KNOTS)).clip(0, len(p) - 1))
        g = np.where(ok, np.interp(np.where(ok, x, 0), u[k], ndtri(p[k])), 0).astype(np.float16)
        lo, hi = np.quantile(v, [.001, .999])
        if lo == hi:
            lo, hi = u[0], u[-1]
        w, held = np.where(ok, np.clip(np.where(ok, x, 0), lo, hi), 0), np.add.reduceat(ok.astype(float), s)
        d = np.where(ok, w - np.repeat(np.add.reduceat(w, s) / np.maximum(held, 1), n), 0)
        ss = np.add.reduceat(d * d, s)
        s2 = ss[isfit].sum() / max((held[isfit] - 1).clip(0).sum(), 1)
        z = (None if s2 <= 1e-6 * np.var(v) else
             np.clip(d / np.repeat(np.sqrt((ss + K * s2) / (held + K)), n), -CLIP, CLIP).astype(np.float16))
        miss = 1 - ok[fit].mean()
        return g, z, (~ok, miss) if .02 < miss < .98 else None

    def _numbers(self, lab, fit):
        names = [c for c in self.names if not c.endswith("_cat")]
        isfit = np.zeros(len(self.rows), bool)
        isfit[fit] = True
        isfit = isfit[self.start]
        D = np.empty((len(self.rows), 2 * len(names) + MAX_FLAGS + 8), np.float16)
        self.cols, flags, seen = [], [], set()                                        # cols: (kind, feature) of each column of D

        def add(kind, name, a):
            D[:, len(self.cols)] = a
            self.cols.append((kind, name))
        with ThreadPoolExecutor(THREADS) as ex:
            for i in range(0, len(names), 32):
                for name, got in zip(names[i:i + 32], ex.map(lambda c: self._one(lab, c, fit, isfit), names[i:i + 32])):
                    if got is None:
                        continue
                    add("g", name, got[0])
                    if got[1] is not None:
                        add("z", name, got[1])
                    if got[2] is not None and len(flags) < MAX_FLAGS:
                        there = np.packbits(got[2][0][fit]).tobytes()                 # compared on the training rows alone
                        if there not in seen:
                            seen.add(there)
                            flags.append((name, np.packbits(got[2][0]), got[2][1]))
        for name, bits, miss in flags:
            add("flag", name, (np.unpackbits(bits, count=len(self.rows)) - miss) / np.sqrt(miss * (1 - miss)))
        ln = np.repeat(np.log(self.size), self.size)
        add("race", "log_runners", (ln - ln[fit].mean()) / max(ln[fit].std(), 1e-6))
        code = lab.meta["code"].astype(str).to_numpy()[self.rows]
        for c in ("flat", "aw", "hurdle", "chase", "nhflat"):
            add("race", c, code == c)
        self.P = len(self.cols)
        self.D = torch.from_numpy(D)[:, :self.P]
        kinds = [k for k, _ in self.cols]
        say(f"inputs: {len(names):,} features to {self.P:,} columns", {k: kinds.count(k) for k in ("g", "z", "flag", "race")},
            f"{D.nbytes / 2**30:.1f} GB; the trip " + ("held" if "dist_furlongs" in names else "NOT held (no dist_furlongs)"))

    def _codes(self, lab, fit):
        """Each *_cat column as 1.. for levels with 50 training rows, 0 for the rest."""
        out, levels = [], {}
        for c in (c for c in self.names if c.endswith("_cat")):
            x = np.asarray(lab.col(c))[self.rows]
            v, n = np.unique(x[fit][np.isfinite(x[fit])], return_counts=True)
            v = v[(n >= 50) & (v >= 0)]
            if len(v) > 1:
                i = np.searchsorted(v, x).clip(0, len(v) - 1)
                out.append(np.where(v[i] == x, i + 1, 0))
                levels[c] = len(v) + 1
        return (torch.from_numpy(np.stack(out, 1).astype(np.int64)) if out else None), levels

    def races(self, pos):
        """The races wholly in `pos`; a race cut by the fold is refused."""
        inn = np.zeros(len(self.rows), bool)
        inn[pos] = True
        n = np.add.reduceat(inn.astype(int), self.start)
        assert ((n == 0) | (n == self.size)).all(), "a race is cut by the split"
        return np.flatnonzero(n)

    def batch(self, rr):
        n = self.size[rr]
        i = torch.from_numpy(np.repeat(self.start[rr] - np.cumsum(n) + n, n) + np.arange(n.sum()))
        r = torch.from_numpy(np.repeat(np.arange(len(rr)), n))
        return i, r, torch.from_numpy(n.astype(np.float32)), self.D[i].float(), None if self.cats is None else self.cats[i]


def log_share(u, r, B):
    top = torch.full((B,), -torch.inf).scatter_reduce(0, r, u.detach(), "amax")
    v = u - top[r]
    return v - torch.zeros(B).index_add(0, r, v.exp()).log()[r]


def mean_in(x, r, n):
    n = n if x.dim() == 1 else n[:, None]
    return torch.zeros((len(n), *x.shape[1:])).index_add(0, r, x) / n


class Block(nn.Module):
    def __init__(self, w, drop, wide=1):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(w * wide), nn.Linear(w * wide, w), nn.GELU(), nn.Dropout(drop), nn.Linear(w, w), nn.Dropout(drop))

    def forward(self, h, more=None):
        return h + self.f(h if more is None else torch.cat([h, *more], 1))


class Net(nn.Module):
    """A residual MLP on a runner's own columns. sets: rounds in which it reads the mean and the maximum of its race's runners (DeepSets).
    levels: {code: size} embedded. wide: a straight line over every column beside it; first: (columns, weights) the line it starts from."""

    def __init__(self, P, w=384, depth=2, drop=.3, feat=.1, sets=0, levels=None, emb_drop=.4, wide=False, first=None):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(n, min(16, 2 + n // 4), padding_idx=0) for n in (levels or {}).values())
        for e in self.emb:
            nn.init.normal_(e.weight, std=.1)
            e.weight.data[0] = 0
        self.inp = nn.Linear(P + sum(e.embedding_dim for e in self.emb), w)
        self.blocks = nn.ModuleList(Block(w, drop) for _ in range(depth))
        self.rounds = nn.ModuleList(Block(w, drop, 3) for _ in range(sets))
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 1))
        nn.init.zeros_(self.out[1].weight)
        self.wide = nn.Linear(P, 1, bias=False) if wide else None
        if wide:
            nn.init.zeros_(self.wide.weight)
        self.first = None
        if first is not None:
            self.cols, self.first = torch.as_tensor(first[0]), nn.Parameter(torch.as_tensor(first[1], dtype=torch.float32))
        self.feat, self.emb_drop = feat, emb_drop

    def forward(self, x, r, n, c=None):
        line = 0 if self.first is None else x[:, self.cols] @ self.first
        if self.training and self.feat:                                               # whole columns, a draw a batch
            x = x * ((torch.rand(x.shape[1]) >= self.feat) / (1 - self.feat))
        if self.wide is not None:
            line = line + self.wide(x)[:, 0]
        if len(self.emb):
            e = [f(c[:, j]) for j, f in enumerate(self.emb)]
            if self.training:                                                         # a runner's whole code, as if not known
                e = [v * (torch.rand(len(v), 1) >= self.emb_drop) for v in e]
            x = torch.cat([x, *e], 1)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        for b in self.rounds:
            top = torch.full((len(n), h.shape[1]), -torch.inf).scatter_reduce(0, r[:, None].expand_as(h), h, "amax")
            h = b(h, (mean_in(h, r, n)[r], top[r]))
        return line + self.out(h)[:, 0]


def loss_of(lp, y, r, n):
    d = lp - y
    return (d - mean_in(d, r, n)[r]).abs().mean() + KL_W * -(y.exp() * d).sum() / len(n)


def fit(I, pos, make, epochs, seed, lr=1e-3, wd=.05, batch=256):
    """make(I, pos) builds the net; pos the training rows. One cycle of `epochs` over whole races."""
    torch.manual_seed(seed)
    rng, races, net = np.random.default_rng(seed), I.races(pos), make(I, pos)
    flat = [p for k, p in net.named_parameters() if p.dim() < 2 or k == "first"]
    held = {id(p) for p in flat}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in held], "weight_decay": wd},
                             {"params": flat, "weight_decay": 0.}], lr=lr, fused=True)
    steps = -(-len(races) // batch)
    cycle = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps, pct_start=.2)
    net.train()
    for _ in range(epochs):
        for rr in np.array_split(rng.permutation(races), steps):
            i, r, n, x, c = I.batch(np.sort(rr))
            loss = loss_of(log_share(net(x, r, n, c), r, len(n)), I.y[i], r, n)
            opt.zero_grad()
            loss.backward()
            opt.step()
            cycle.step()
    return net.eval()


@torch.no_grad()
def forecast(I, net, pos):
    """The log share of every row of `pos` (sorted), by whole races."""
    out = np.full(len(I.rows), np.nan)
    for rr in np.array_split(races := I.races(pos), len(races) // 512 + 1):
        i, r, n, x, c = I.batch(rr)
        out[i.numpy()] = log_share(net(x, r, n, c), r, len(n)).numpy()
    return out[pos]


def error(I, lp, pos):
    return float(np.nanmean(np.abs(lp - I.y.numpy()[pos])))


def choose_length(I, make, lengths):
    """The epochs of the cycle on the last VAL_DAYS of fold 0's training rows, and the seconds a row an epoch."""
    pos = I.folds[0][1]
    cut = str(np.datetime64(I.day[pos].max()) - VAL_DAYS)
    a, b, best, sec = pos[I.day[pos] <= cut], pos[I.day[pos] > cut], (np.inf, lengths[0]), None
    for e in lengths:
        one_pass = (sec or 0) * e * sum(len(tr) for _, tr, _ in I.folds)
        if sec and (time.time() - T0 + one_pass + sec * e * len(a)) / 60 > MINUTES:
            say(f"length {e}: not tried, one pass over the folds would take {one_pass / 60:.0f} min")
            break
        t = time.time()
        net = fit(I, a, make, e, 0)
        sec, err = (time.time() - t) / e / len(a), error(I, forecast(I, net, b), b)
        say(f"length {e} epochs: error {err:.4f} on {len(b):,} rows after {cut}, fitted on {len(a):,} ({time.time() - t:.0f}s)")
        if err >= best[0]:
            break
        best = (err, e)
    return best[1], sec


def run_net(lab, tag, make, lengths=(5, 10, 20), seeds=5, against=("gate_fxhm", "cx2"), inputs=None, groups_out=()):
    """groups_out: blocks the net is not shown, e.g. ("composite", "class_move"), so that a result can be split."""
    I = inputs or Inputs(lab, groups_out=groups_out)
    epochs, sec = choose_length(I, make, lengths)
    say(f"{tag}: {epochs} epochs; {sum(p.numel() for p in make(I, I.folds[0][1]).parameters()):,} weights")
    total, done, late = {k: 0. for k, _, _ in I.folds}, {k: 0 for k, _, _ in I.folds}, False
    for seed in range(seeds):
        for k, tr, te in I.folds:
            if (time.time() - T0 + sec * epochs * len(tr)) / 60 > MINUTES:
                late = True
                break
            t = time.time()
            total[k] = total[k] + forecast(I, fit(I, tr, make, epochs, seed + 1), te)
            done[k], sec = done[k] + 1, (time.time() - t) / epochs / len(tr)
        say(f"seeds 1-{seed + 1}: error by fold", {k: round(error(I, total[k] / done[k], te), 4) for k, _, te in I.folds if done[k]})
        if late:
            say(f"{tag}: the clock stopped the fits")
            break
    say(f"{tag}: nets averaged by fold {done}" + ("" if all(done.values()) else " - NOT ALL FOLDS, the reading is on those fitted"))
    u = np.full(I.N, np.nan)
    for k, _, te in I.folds:
        if done[k]:
            u[I.rows[te]] = total[k] / done[k]
    if not any(done.values()):
        return say(f"{tag}: no fold was fitted, nothing to report")
    return lab.report(tag, u, rows=np.flatnonzero(np.isfinite(u)), against=against)


def line_on(I, pos, group):
    """Least squares of the race-centred log share on the g and z columns of `group`'s features, race-centred: the line a net starts from."""
    cols = [j for j, (kind, name) in enumerate(I.cols) if kind in "gz" and name in group]
    if not cols:
        return None
    A, b = np.zeros((len(cols),) * 2), np.zeros(len(cols))
    for rr in np.array_split(races := I.races(pos), len(races) // 512 + 1):
        i, r, n, x, _ = I.batch(rr)
        x, y = x[:, cols], I.y[i]
        x, y = (x - mean_in(x, r, n)[r]).double().numpy(), (y - mean_in(y, r, n)[r]).double().numpy()
        A, b = A + x.T @ x, b + x.T @ y
    return cols, np.linalg.solve(A + 1e-3 * len(pos) * np.eye(len(cols)), b)

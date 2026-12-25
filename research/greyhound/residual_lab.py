"""The residual lab (the owner, 24 Dec 2026: "keep working on ideas and improvements"; ledger
greyhound-overnight-lab-1224): many changes to the live residual's recipe, each an arm named by its knobs, on one load
of the feature matrix.

An arm is knobs joined by ``+`` (``KNOBS``), e.g. ``cur``, ``lr02``, ``pit+hl730``. Everything not named is the live
recipe's (research/greyhound/sp_offset.py): a race softmax on the winner that starts from the BSP's log chance, the
card-safe features, the last tenth of the fit days for early stopping, the mean of the seeds. A job fits a few arms
before one fold and saves each arm's race-centred residual on the early-stopping days and the test days; the reading is
a second step on those files.

The screen reads test days to 31 May 2026 only. A fold that reaches past it is refused unless ``--holdout`` is given,
which the ledger allows once, for the frozen combination.

    python -m research.greyhound.residual_lab --arms cur,lr02 --fold 2024-01-01:2024-12-31 --seeds 1-8 --out out/arms
    python -m research.greyhound.residual_lab --read arms --out out/study
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_batch as rb
from research.greyhound import sp_offset as so

log = logging.getLogger(__name__)

TAG = "greyhound-overnight-lab-1224"
LAY_SHARE = 0.10                                       # the live rule lays the lowest tenth
SCREEN_TO = "2026-05-31"                               # the last test day the search may read
SCREEN_FOLDS = tuple(so.FOLDS)
SEEDS = tuple(range(1, 9))
STAGE_W = (1.0, 0.5, 0.25)                             # the finishing order's stages: first, second, third
KEEP = rb.KEEP_COLS + ("field",)

#: knob -> what it changes. ``params``: LightGBM; ``weight``: half-life in days of a fit race's weight; ``window``: fit
#: days kept; ``top``: features kept, by gain inside the fit days; ``rel``: that many top features also read against the
#: race; ``target``: win (default), order, nfp; ``model``: trees (default) or ridge; ``full``: refit on every fit day
KNOBS: dict[str, dict] = {
    "cur": {},
    "pit": {"pit": True},
    "lr02": {"params": {"learning_rate": 0.02}, "rounds": 4000, "early": 250},
    "l7": {"params": {"num_leaves": 7}},
    "l31": {"params": {"num_leaves": 31}},
    "l4": {"params": {"num_leaves": 4}, "rounds": 3000},
    "ff03": {"params": {"feature_fraction": 0.3}},
    "ff01": {"params": {"feature_fraction": 0.1}},
    "reg": {"params": {"lambda_l2": 100.0, "min_child_samples": 5000}},
    "mc500": {"params": {"min_child_samples": 500}},
    "extra": {"params": {"extra_trees": True}},
    "bin255": {"params": {"max_bin": 255}},
    "hl365": {"weight": 365.0},
    "hl730": {"weight": 730.0},
    "win3": {"window": 1096},
    "win2": {"window": 731},
    "top40": {"top": 40},
    "top80": {"top": 80},
    "top160": {"top": 160},
    "rel": {"rel": 80},
    "order": {"target": "order"},
    "nfp": {"target": "nfp"},
    "ridge": {"model": "ridge"},
    "full": {"full": True},
    "net": {"model": "net"},                           # a small network beside the BSP, on the ridge's own inputs
    # the same, wider and held harder, scored by the running mean of its weights: net's loss jumps from epoch to epoch
    "netx": {"model": "net", "net": {"hidden": 128, "decay": 0.05, "epochs": 16, "ema": 0.998}},
    # the seeds stopped together, where the loss of their MEAN is least on the early-stopping days: a single fit stops
    # when its own noise outgrows what it learns, a mean of six carries less noise and can learn for longer
    "ens": {"ens": 800},
    "ens7": {"ens": 1200, "params": {"num_leaves": 7}},
    "aa": {"seed_add": 6},                             # the live recipe on other seeds: the noise floor
    # which features may meet in one tree: none (additive), or only those of one block with the race's context
    "gam": {"constrain": "gam", "params": {"num_leaves": 4, "learning_rate": 0.03}, "rounds": 4000, "early": 250},
    "fam": {"constrain": "fam"},
    # columns made in a job of their own (research/greyhound/night_columns.py, seq_backfill.py)
    "fp": {"cols": ("fp",)}, "rr": {"cols": ("rr",)}, "te": {"cols": ("te",)}, "sf": {"cols": ("sf",)}, "rn": {"cols": ("rn",)},
    "rnraw": {"cols": ("rn",), "model": "column", "column": "rn_win"},   # the sequence network's own residual, no fit here
}
#: what a family's features may always meet: the race's own shape (those the matrix holds)
CONTEXT = ("trap", "field", "distance_m", "runs_before", "days_since", "grade_num")


def parse_arm(arm: str) -> dict:
    """An arm's merged knobs; two knobs that set the same thing differently are refused."""
    out: dict = {"params": {}}
    for k in arm.split("+"):
        if k not in KNOBS:
            raise SystemExit(f"unknown knob {k!r} in arm {arm!r}: {sorted(KNOBS)}")
        for a, v in KNOBS[k].items():
            if a == "cols":
                out["cols"] = out.get("cols", ()) + v
                continue
            into, items = (out["params"], v.items()) if a == "params" else (out, [(a, v)])
            for kk, vv in items:
                if kk in into and into[kk] != vv:
                    raise SystemExit(f"arm {arm!r} sets {kk} twice")
                into[kk] = vv
    if out.get("model"):
        lost = [x for x in ("target", "rounds", "ens", "constrain", *(["full"] if out["model"] == "column" else []))
                if out.get(x)] + sorted(out["params"])
        if lost:
            raise SystemExit(f"arm {arm!r}: the {out['model']} has no {lost}")
    if out.get("constrain") and (out.get("rel") or out.get("top")):
        raise SystemExit(f"arm {arm!r}: a constraint names the matrix's own columns, all of them")
    if out.get("ens") and (out.get("target") == "nfp" or out.get("rounds")):
        raise SystemExit(f"arm {arm!r}: ens stops on the winner's loss, at its own rounds")
    return out


def check_fold(lo: str, hi: str, holdout: bool) -> None:
    if lo > hi:
        raise SystemExit(f"fold {lo}:{hi} ends before it starts")
    if hi > SCREEN_TO and not holdout:
        raise SystemExit(f"fold {lo}:{hi} reads past {SCREEN_TO}: the holdout is read once, with --holdout")


# --------------------------------------------------------------------------------------------------------------------
# Objectives
# --------------------------------------------------------------------------------------------------------------------

def groups(race: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    race = np.asarray(race)
    st = np.r_[0, np.flatnonzero(race[1:] != race[:-1]) + 1]
    return st, np.diff(np.r_[st, len(race)])


def softmax(z, st, n) -> np.ndarray:
    e = np.exp(z - np.repeat(np.maximum.reduceat(z, st), n))
    return e / np.repeat(np.add.reduceat(e, st), n)


def win_nll(z, won, st, n) -> np.ndarray:
    """Each race's -log chance of its winner (a dead heat shares the loss)."""
    y = won / np.repeat(np.maximum(np.add.reduceat(won, st), 1), n)
    return -np.add.reduceat(y * np.log(np.clip(softmax(z, st, n), 1e-12, 1.0)), st)


def stages(position, st, n) -> list[tuple[np.ndarray, np.ndarray]]:
    """The finishing order as choices: for stage k, (who is still running, who fills place k), only in races where
    places 1 to k each hold exactly one dog. Runners of other races are out of the stage."""
    pos = np.asarray(position, float)
    out, ok, left = [], np.ones(len(st), bool), np.ones(len(pos), bool)
    for k in range(1, len(STAGE_W) + 1):
        y = pos == k
        ok = ok & (np.add.reduceat(y.astype(float), st) == 1) & (n > k)
        live = left & np.repeat(ok, n)
        out.append((live, (y & live).astype(float)))
        left = left & ~y
    return out


def _masked_softmax(z, live, st, n) -> np.ndarray:
    return np.where(live, softmax(np.where(live, z, -1e9), st, n), 0.0)


def fit_lams(base, position, st, n) -> list[float]:
    """Each stage's exponent on the BSP (1 for the win), by likelihood on the fit days: later places are more open than
    the win price says, and a residual started from the raw price would spend itself on that."""
    from scipy.optimize import minimize_scalar
    lams = []
    for k, (live, y) in enumerate(stages(position, st, n)):
        if k == 0 or not live.any():
            lams.append(1.0)
            continue
        f = lambda a: -np.log(np.clip(_masked_softmax(a * base, live, st, n)[y > 0], 1e-12, 1)).mean()
        lams.append(float(minimize_scalar(f, bounds=(0.2, 1.5), method="bounded").x))
    return lams


def objective(target: str, base, won, position, race, w=None, lams=None):
    """LightGBM's gradient and hessian. The score is the BSP's log chance plus the trees; ``w``: a weight a runner,
    the same within a race."""
    st, n = groups(race)
    w = np.ones(len(base)) if w is None else np.asarray(w, float)
    y = won / np.repeat(np.maximum(np.add.reduceat(won, st), 1), n)
    has = np.repeat(np.add.reduceat(won, st) > 0, n)
    later = stages(position, st, n)[1:] if target == "order" else []

    def fobj(score, data):
        p = softmax(score, st, n)
        g, h = np.where(has, p - y, 0.0), np.where(has, p * (1 - p), 0.0)
        for (live, yk), lam, wk in zip(later, (lams or [])[1:], STAGE_W[1:]):
            q = _masked_softmax(score + (lam - 1.0) * base, live, st, n)
            g += wk * np.where(live, q - yk, 0.0)
            h += wk * np.where(live, q * (1 - q), 0.0)
        return g * w, np.maximum(h * w, 1e-6)
    return fobj


def win_eval(won, race):
    st, n = groups(race)

    def feval(score, data):
        return "win_nll", float(win_nll(score, won, st, n).mean()), False
    return feval


# --------------------------------------------------------------------------------------------------------------------
# The finishing position against the BSP
# --------------------------------------------------------------------------------------------------------------------

def centre(v, st, n) -> np.ndarray:
    v = np.asarray(v, float)
    return v - np.repeat(np.add.reduceat(v, st) / n, n)


def finish(position, st, n) -> np.ndarray:
    """0.5 for the winner to -0.5 for the last home, centred on the race; NaN in a race with a place missing."""
    pos = np.asarray(position, float)
    ok = np.repeat((np.add.reduceat(np.isfinite(pos).astype(float), st) == n) & (n > 1), n)
    size = np.repeat(n, n).astype(float)
    y = np.where(ok, 0.5 - (np.where(ok, pos, 1.0) - 1) / np.maximum(size - 1, 1), 0.0)
    return np.where(ok, centre(y, st, n), np.nan)


def finish_design(base, st, n) -> np.ndarray:
    """What the BSP says of the finish: a cubic in the race-centred log chance, and its slope by field size."""
    x = centre(base, st, n)
    size = np.repeat(n, n).astype(float) - 6.0
    return np.column_stack([centre(c, st, n) for c in (x, x ** 2, x ** 3, x * size)])


# --------------------------------------------------------------------------------------------------------------------
# The two models
# --------------------------------------------------------------------------------------------------------------------

def day_weights(day, last: str, half_life: float | None) -> np.ndarray | None:
    if not half_life:
        return None
    age = (pd.Timestamp(last) - pd.to_datetime(pd.Series(day))).dt.days.to_numpy(float)
    w = 0.5 ** (age / half_life)
    return w / w.mean()


def fit_trees(X, base, won, pos, race, w, Xe, base_e, won_e, pos_e, race_e, k: dict, seeds, rounds_each=None):
    """One fit a seed (Dataset built once an arm). ``rounds_each``: fixed rounds and no early stop."""
    import lightgbm as lgb
    params = dict(so.PARAMS, **k["params"], metric="None", feature_pre_filter=False)
    target = k.get("target", "win")
    st, n = groups(race)
    if target == "nfp":
        ste, ne = groups(race_e)
        y, ye = finish(pos, st, n), finish(pos_e, ste, ne)
        D, De = finish_design(base, st, n), finish_design(base_e, ste, ne)
        ok, oke = np.isfinite(y), np.isfinite(ye)
        beta = np.linalg.lstsq(D[ok], y[ok], rcond=None)[0]
        r, re = np.where(ok, y - D @ beta, 0.0), np.where(oke, ye - De @ beta, 0.0)
        wt = np.where(ok, 1.0 if w is None else w, 0.0)
        dtr = lgb.Dataset(X, r, weight=wt, free_raw_data=False, params=params)
        des = lgb.Dataset(Xe, re, weight=oke.astype(float), reference=dtr)
        params.update(objective="regression", metric="l2")
        feval = None
    else:
        dtr = lgb.Dataset(X, won, init_score=base, free_raw_data=False, params=params)
        des = lgb.Dataset(Xe, won_e, init_score=base_e, reference=dtr)
        lams = fit_lams(base, pos, st, n) if target == "order" else None
        params["objective"] = objective(target, base, won, pos, race, w, lams)
        feval = win_eval(won_e, race_e)
    out = []
    for i, s in enumerate(seeds):
        p = dict(params, seed=int(s))
        if rounds_each is not None:
            out.append(lgb.train(p, dtr, int(rounds_each[i])))
        elif k.get("ens"):
            out.append(lgb.train(p, dtr, int(k["ens"])))
        else:
            out.append(lgb.train(p, dtr, k.get("rounds", so.ROUNDS), valid_sets=[des], feval=feval,
                                 callbacks=[lgb.early_stopping(k.get("early", so.EARLY), verbose=False)]))
    if k.get("ens") and rounds_each is None:
        best, curve = common_round(out, Xe, base_e, won_e, race_e, int(k["ens"]))
        log.info("common round %d of %d: %s", best, k["ens"], curve[:: max(1, len(curve) // 8)])
        for b in out:
            b.best_iteration = best
    return out


def common_round(models, Xe, base_e, won_e, race_e, last: int, step: int = 20) -> tuple[int, list]:
    """The round at which the models' mean loses least on the early-stopping days, and the curve."""
    st, n = groups(race_e)
    f, curve = np.zeros(len(base_e)), []
    for a in range(0, last, step):
        f += np.mean([b.predict(Xe, raw_score=True, start_iteration=a, num_iteration=step) for b in models], axis=0)
        curve.append([a + step, round(float(win_nll(base_e + f, won_e, st, n).mean()), 7)])
    return min(curve, key=lambda t: t[1])[0], curve


def ridge_matrix(X, st, n, sd=None) -> tuple[np.ndarray, np.ndarray]:
    """Each feature less its race's mean over the runners that have it (a missing one is the race's mean: 0), over the
    fit days' spread, held to 4 spreads."""
    Z = np.empty(X.shape, np.float32)
    new = np.empty(X.shape[1], np.float32) if sd is None else sd
    for j in range(X.shape[1]):
        v = X[:, j].astype(np.float64)
        ok = np.isfinite(v)
        v = np.where(ok, v, 0.0)
        mean = np.add.reduceat(v, st) / np.maximum(np.add.reduceat(ok.astype(float), st), 1)
        v = np.where(ok, v - np.repeat(mean, n), 0.0)
        if sd is None:
            new[j] = max(float(v.std()), 1e-9)
        Z[:, j] = np.clip(v / new[j], -4, 4)
    return Z, new


RIDGE_GRID = (10.0, 3.0, 1.0, 0.3, 0.1, 0.03)


def fit_ridge(X, base, won, race, w, Xe, base_e, won_e, race_e, grid=RIDGE_GRID, last: bool = False):
    """A conditional logit on the race-centred features with the BSP's log chance as its offset; the penalty by the
    early-stopping days' loss, or with ``last`` the grid's last one. Returns (coefficients, spreads, the grid's losses)."""
    from scipy.optimize import minimize
    st, n = groups(race)
    ste, ne = groups(race_e)
    Z, sd = ridge_matrix(X, st, n)
    Ze, _ = ridge_matrix(Xe, ste, ne, sd)
    y = won / np.repeat(np.maximum(np.add.reduceat(won, st), 1), n)
    has = np.repeat(np.add.reduceat(won, st) > 0, n)
    wt = np.ones(len(base)) if w is None else w
    races = len(st)
    beta, best, tried = np.zeros(X.shape[1]), None, []
    for lam in grid:
        def f(b):
            p = softmax(base + Z @ b.astype(np.float32), st, n)
            loss = -(wt * y * np.log(np.clip(p, 1e-12, 1)))[has].sum() / races + 0.5 * lam * b @ b
            g = Z.T @ (np.where(has, p - y, 0.0) * wt).astype(np.float32) / races + lam * b
            return loss, g.astype(float)
        beta = minimize(f, beta, jac=True, method="L-BFGS-B", options={"maxiter": 60}).x
        es = float(win_nll(base_e + Ze @ beta.astype(np.float32), won_e, ste, ne).mean())
        tried.append([lam, round(es, 6)])
        if best is None or last or es < best[0]:
            best = (es, beta.copy())
    return best[1], sd, tried


NET = {"hidden": 64, "drop_in": 0.2, "drop": 0.5, "lr": 3e-4, "decay": 1e-2, "epochs": 12, "races": 512, "ema": 0.0}


def fit_net(X, base, won, race, w, Xe, base_e, won_e, race_e, seeds, fixed: int | None = None,
            conf: dict | None = None):
    """A linear term plus one hidden layer on the race-centred features, added to the BSP's log chance inside the
    race's softmax; it starts at the BSP itself. One epoch count for all the seeds: where the loss of their mean is
    least on the early-stopping days, or ``fixed``. Returns (a scorer of a matrix, the epochs, the curve)."""
    import torch
    from torch import nn
    C = {**NET, **(conf or {})}
    st, n = groups(race)
    ste, ne = groups(race_e)
    Z, sd = ridge_matrix(X, st, n)
    Ze = None if fixed else ridge_matrix(Xe, ste, ne, sd)[0]
    has = np.add.reduceat(won, st) == 1                # one winner: a dead heat or a void teaches nothing here
    wr = np.ones(len(st), np.float32) if w is None else w[st].astype(np.float32)
    width = int(n.max())
    at = np.minimum(np.arange(width), n[:, None] - 1) + st[:, None]          # each race's rows, padded with its last
    real = np.arange(width) < n[:, None]
    win = np.where(real, won[at], 0).argmax(1)
    use = np.flatnonzero(has)
    base32 = np.asarray(base, np.float32)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(Z.shape[1], 1, bias=False)
            self.body = nn.Sequential(nn.Dropout(C["drop_in"]), nn.Linear(Z.shape[1], C["hidden"]), nn.SiLU(),
                                      nn.Dropout(C["drop"]), nn.Linear(C["hidden"], 1, bias=False))
            nn.init.zeros_(self.lin.weight)
            nn.init.zeros_(self.body[-1].weight)

        def forward(self, z):
            return (self.lin(z) + self.body(z)).squeeze(-1)

    def score(net, M):
        net.eval()
        with torch.no_grad():
            return np.concatenate([net(torch.from_numpy(M[a:a + 65536])).numpy() for a in range(0, len(M), 65536)])
    epochs = int(fixed or C["epochs"])
    f_e, nets = np.zeros((epochs, 0 if Ze is None else len(Ze))), []
    for seed in seeds:
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        net = Net()
        opt = torch.optim.AdamW(net.parameters(), lr=C["lr"], weight_decay=C["decay"])
        states, ema = [], {k: v.clone() for k, v in net.state_dict().items()} if C["ema"] else None
        for e in range(epochs):
            net.train()
            order = rng.permutation(use)
            for a in range(0, len(order), C["races"]):
                r = order[a:a + C["races"]]
                ix, ok = at[r], torch.from_numpy(real[r])
                z = net(torch.from_numpy(Z[ix.ravel()])).view(ix.shape) + torch.from_numpy(base32[ix])
                lp = torch.log_softmax(z.masked_fill(~ok, -1e9), 1)
                pick = lp[torch.arange(len(r)), torch.from_numpy(win[r])]
                loss = -(pick * torch.from_numpy(wr[r])).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if ema is not None:
                    for k, v in net.state_dict().items():
                        ema[k].lerp_(v, 1 - C["ema"])
            raw = {k: v.clone() for k, v in net.state_dict().items()} if ema is not None else None
            if ema is not None and (Ze is not None or e == epochs - 1):
                net.load_state_dict(ema)
            if Ze is not None:
                f_e[e] += score(net, Ze) / len(seeds)
                states.append({k: v.clone() for k, v in net.state_dict().items()})
            if raw is not None and e < epochs - 1:
                net.load_state_dict(raw)
        nets.append((net, states))
    best, curve = epochs, []
    if Ze is not None:
        curve = [round(float(win_nll(base_e + f, won_e, ste, ne).mean()), 6) for f in f_e]
        best = int(np.argmin(curve)) + 1
        for net, states in nets:
            net.load_state_dict(states[best - 1])

    def use_on(x, r):
        M = ridge_matrix(x, *groups(r), sd)[0]
        return np.mean([score(net, M) for net, _ in nets], axis=0)
    use_on.sd, use_on.nets = sd, [net for net, _ in nets]        # to store them (blend_forward.py)
    return use_on, best, curve


# --------------------------------------------------------------------------------------------------------------------
# One arm before one fold
# --------------------------------------------------------------------------------------------------------------------

def split(day: np.ndarray, lo: str, hi: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """sp_offset.run_fold's rows: fit, early stopping (the last tenth of the days before the fold), test."""
    before = day < lo
    days = np.unique(day[before])
    cut = days[int(len(days) * 0.9)]
    return (np.flatnonzero(before & (day < cut)), np.flatnonzero(before & (day >= cut)),
            np.flatnonzero((day >= lo) & (day <= hi)), str(cut))


def constraint(kind: str, names: list[str], families: list[str] | None) -> list[list[int]]:
    """LightGBM's interaction constraint over the matrix's columns: every column alone (``gam``), or each family with
    the race's context (``fam``). Every column is in a group: one in none could not be used at all."""
    if kind == "gam":
        return [[j] for j in range(len(names))]
    if families is None or len(families) != len(names):
        raise ValueError("fam needs a family for every feature")
    ctx = [j for j, c in enumerate(names) if c in CONTEXT]
    return [sorted(set(ctx) | {j for j, f in enumerate(families) if f == g}) for g in sorted(set(families))]


def rel_columns(X, race) -> np.ndarray:
    """Each column read against the race: less the mean of the other runners, and less the best of them."""
    st, n = groups(race)
    size = np.repeat(n, n)
    first = np.zeros(len(X), bool)
    first[st] = True
    out = np.empty((len(X), 2 * X.shape[1]), np.float32)
    for j in range(X.shape[1]):
        v = X[:, j].astype(np.float64)
        ok = np.isfinite(v)
        c = np.repeat(np.add.reduceat(ok.astype(float), st), n) - ok
        s = np.repeat(np.add.reduceat(np.where(ok, v, 0.0), st), n) - np.where(ok, v, 0.0)
        hi = np.where(ok, v, -np.inf)
        top = np.repeat(np.maximum.reduceat(hi, st), n)
        is_top = ok & (hi == top)
        ties = np.repeat(np.add.reduceat(is_top.astype(float), st), n)
        second = np.repeat(np.maximum.reduceat(np.where(is_top, -np.inf, hi), st), n)
        best = np.where(is_top & (ties == 1), second, top)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, 2 * j] = np.where(ok & (c > 0) & (size > 1), v - s / c, np.nan)
            out[:, 2 * j + 1] = np.where(ok & np.isfinite(best), v - best, np.nan)
    return out


def run_arm(arm: str, A: np.ndarray, names: list[str], m: pd.DataFrame, lo: str, hi: str, seeds,
            ranked: dict | None = None, families: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """(rows scored, their race-centred residual, notes): the early-stopping rows then the test rows. ``ranked``: a
    store of the feature ranking by feature count, shared by the arms of a job."""
    t0 = time.monotonic()
    k = parse_arm(arm)
    seeds = tuple(int(s) + k.get("seed_add", 0) for s in seeds)
    if k.get("constrain"):
        k["params"] = dict(k["params"], interaction_constraints=constraint(k["constrain"], names, families))
    day = m.day.to_numpy()
    tr, es, te, cut = split(day, lo, hi)
    if k.get("window"):
        first = (pd.Timestamp(lo) - pd.Timedelta(days=int(k["window"]))).strftime("%Y-%m-%d")
        tr = tr[day[tr] >= first]
    race = pd.factorize(m.race_id)[0]
    if (np.diff(race) < 0).any():
        raise ValueError("rows are not grouped by race")
    won, pos = m.won.to_numpy(float), m.position.to_numpy(float)
    base = np.log(np.clip(m.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    ranked = {} if ranked is None else ranked
    notes: dict = {"arm": arm, "test": [lo, hi], "es_from": cut, "fit_rows": int(len(tr)), "features": len(names)}
    cols = np.arange(A.shape[1])
    if k.get("top") or k.get("rel"):
        rank = (tuple(names), k.get("window"))          # the ranking's own features and days
        if rank not in ranked:                          # unweighted; three seeds of the live recipe, inside the fit days
            q = {"params": {}}
            ms = fit_trees(A[tr], base[tr], won[tr], pos[tr], race[tr], None, A[es], base[es], won[es], pos[es],
                           race[es], q, (101, 102, 103))
            ranked[rank] = np.argsort(-np.sum([b.feature_importance("gain") for b in ms], axis=0), kind="stable")
        order = ranked[rank]
        if k.get("top"):
            cols = np.sort(order[:k["top"]])
        notes["ranked"] = [names[i] for i in order[:40]]
    rel = order[:k["rel"]] if k.get("rel") else None

    def X(rows):
        x = A[rows] if len(cols) == A.shape[1] else A[np.ix_(rows, cols)]
        return x if rel is None else np.hstack([x, rel_columns(A[np.ix_(rows, rel)], race[rows])])
    w = day_weights(day[tr], cut, k.get("weight"))
    rows = np.r_[es, te]
    Xe, Xt = X(es), X(te)
    Xtr = X(tr)
    if k.get("model") == "ridge":
        b, sd, tried = fit_ridge(Xtr, base[tr], won[tr], race[tr], w, Xe, base[es], won[es], race[es])
        f = [ridge_matrix(x, *groups(race[r]), sd)[0] @ b.astype(np.float32) for x, r in ((Xe, es), (Xt, te))]
        notes["penalty"] = tried
        if k.get("full"):                               # every fit day, at the penalty the early stop chose
            lam = min(tried, key=lambda t: t[1])[0]
            al = np.r_[tr, es]
            del Xtr
            gc.collect()
            b, sd, _ = fit_ridge(X(al), base[al], won[al], race[al], day_weights(day[al], str(day[al].max()),
                                 k.get("weight")), Xe, base[es], won[es], race[es],
                                 tuple(g for g in RIDGE_GRID if g >= lam)[-2:], last=True)
            f[1] = ridge_matrix(Xt, *groups(race[te]), sd)[0] @ b.astype(np.float32)
    elif k.get("model") == "column":                    # walk-forward when it was made; a runner it lacks is the BSP
        j = names.index(k["column"])
        f = [np.nan_to_num(A[r, j].astype(float)) for r in (es, te)]
    elif k.get("model") == "net":
        use, best, curve = fit_net(Xtr, base[tr], won[tr], race[tr], w, Xe, base[es], won[es], race[es], seeds,
                                   conf=k.get("net"))
        notes.update({"epochs": best, "curve": curve})
        f = [use(Xe, race[es]), use(Xt, race[te])]
        if k.get("full"):
            al = np.r_[tr, es]
            del Xtr, use
            gc.collect()
            use, _, _ = fit_net(X(al), base[al], won[al], race[al], day_weights(day[al], str(day[al].max()),
                                k.get("weight")), None, None, None, race[es], seeds, best, k.get("net"))
            f[1] = use(Xt, race[te])
    else:
        ms = fit_trees(Xtr, base[tr], won[tr], pos[tr], race[tr], w, Xe, base[es], won[es], pos[es], race[es], k, seeds)
        rounds = [int(b.best_iteration or 0) for b in ms]
        pred = lambda mods, x: np.mean([b.predict(x, raw_score=True, num_iteration=b.best_iteration or None)
                                        for b in mods], axis=0)
        f = [pred(ms, Xe), pred(ms, Xt)]
        notes["rounds"] = rounds
        if len(cols) == len(names) and rel is None:
            g = np.sum([b.feature_importance("gain") for b in ms], axis=0)
            notes["gain"] = {names[i]: round(float(g[i] / g.sum()), 5) for i in np.argsort(-g)[:60]} if g.sum() else {}
        if k.get("full"):                               # greyhound-refit-recipe-1217: every fit day, rounds x 1.1
            del Xtr, ms
            gc.collect()
            al = np.r_[tr, es]
            wa = day_weights(day[al], str(day[al].max()), k.get("weight"))
            each = [max(1, int(r * 1.1 + 0.5)) for r in rounds]
            ms = fit_trees(X(al), base[al], won[al], pos[al], race[al], wa, Xe, base[es], won[es], pos[es], race[es],
                           k, seeds, each)
            f[1] = np.mean([b.predict(Xt, raw_score=True) for b in ms], axis=0)
    s = np.r_[centre(f[0], *groups(race[es])), centre(f[1], *groups(race[te]))]
    notes["minutes"] = round((time.monotonic() - t0) / 60, 1)
    return rows, s, notes


def load(want_pit: bool, extra: Path | None = None, want: tuple[str, ...] = ()):
    """(matrix, names, each name's source, each name's family, rows, notes). Sources: ``engine`` (the live features),
    ``pit`` (the served tables), or a made block's prefix (``extra``: a folder of columns_*.parquet)."""
    from greyhound import fastloop as fl
    from research.greyhound import pit_confirm as pc
    from sources.common import Store
    store = Store()
    df, meta = fl.load_cache(store)
    feats = rb.base_features(df, meta)
    df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    keep, dropped = so.study_rows(df, True)
    d = df[keep].copy()
    del df
    gc.collect()
    notes = {"cache": {k: meta.get(k) for k in ("hash", "last_day")}, "touched_races_left_out": dropped,
             "rows": int(len(d)), "engine_features": len(feats)}
    fam = {c: str(f) for f, cs in fl.families(feats, meta, {}).items() for c in cs}
    source = {c: "engine" for c in feats}
    if want_pit:
        tables = pc.arm_tables("pit24")
        stale = fl._stale_tables([f"pit_{t}" for t in tables])
        if stale:
            raise SystemExit(f"no reading: tables built by other engine code than the cache: {stale}")
        cols, pn = rb.attach_pit(d, tables, meta, store)
        out = [c for c in cols if c in set(pc.DROP_COLUMNS)]
        cols = [c for c in cols if c not in set(pc.DROP_COLUMNS)]
        notes["pit"] = {"columns": len(cols), "failed_card_check_left_out": out, "tables": pn["tables"],
                        "sum": float(np.nansum([d[c].astype(float).sum() for c in cols]))}
        source.update({c: "pit" for c in cols})
        fam.update({c: "pit_" + c.split("_")[0] for c in cols})
    for b in want:
        found = sorted(extra.rglob(f"columns_{b}.parquet")) if extra else []
        if len(found) != 1:
            raise SystemExit(f"no data found: {len(found)} files columns_{b}.parquet under {extra}")
        cols, share = attach_block(d, pd.read_parquet(found[0]), b)
        notes.setdefault("blocks", {})[b] = share
        source.update({c: b for c in cols})
        fam.update({c: b for c in cols})
    names = list(source)
    m = d[[c for c in KEEP if c in d.columns]].reset_index(drop=True)
    A = np.empty((len(d), len(names)), np.float32)
    for j, c in enumerate(names):
        A[:, j] = d[c].to_numpy(np.float32, na_value=np.nan)
    del d
    gc.collect()
    return A, names, [source[c] for c in names], [fam.get(c, "other") for c in names], m, notes


def attach_block(d: pd.DataFrame, t: pd.DataFrame, prefix: str) -> tuple[list[str], dict]:
    """A made block joined on race and dog, in place; its columns and the share of rows each fills."""
    key = ["race_id", "dog_id"]
    cols = [c for c in t.columns if c not in key]
    bad = [c for c in cols if not c.startswith(prefix + "_") or c in d.columns]
    if bad or not cols:
        raise SystemExit(f"block {prefix}: columns not its own {bad}")
    if t.duplicated(key).any():
        raise SystemExit(f"block {prefix}: a race and dog twice")
    j = d[key].merge(t, on=key, how="left")
    if len(j) != len(d) or not np.array_equal(j.race_id.to_numpy(), d.race_id.to_numpy()):
        raise ValueError(f"block {prefix}: the join changed the rows")
    for c in cols:
        d[c] = j[c].to_numpy(np.float32)
    return cols, {c: round(float(np.isfinite(d[c].to_numpy(float)).mean()), 4) for c in cols}


def own_columns(k: dict, source: list[str]) -> np.ndarray:
    """The matrix's columns an arm reads: the live features, the tables if asked, the blocks it names."""
    take = {"engine", *(["pit"] if k.get("pit") else []), *k.get("cols", ())}
    return np.array([j for j, s in enumerate(source) if s in take])


def fit(arms: list[str], fold: tuple[str, str], seeds, out: Path, holdout: bool, extra: Path | None = None) -> int:
    check_fold(*fold, holdout)
    parsed = {a: parse_arm(a) for a in arms}
    want = tuple(dict.fromkeys(b for k in parsed.values() for b in k.get("cols", ())))
    A, names, source, fam, m, notes = load(any(k.get("pit") for k in parsed.values()), extra, want)
    out.mkdir(parents=True, exist_ok=True)
    notes.update({"seeds": [int(s) for s in seeds], "arms": []})
    ranked: dict = {}
    keep, stem = None, f"{fold[0]}__{'_'.join(arms).replace('+', '-')}"[:120]
    for a in arms:
        own = own_columns(parsed[a], source)
        M = A if len(own) == A.shape[1] else (A[:, :len(own)] if np.array_equal(own, np.arange(len(own))) else A[:, own])
        rows, s, an = run_arm(a, M, [names[j] for j in own], m, *fold, seeds, ranked, [fam[j] for j in own])
        del M
        log.info("%s %s: %s", a, fold[0], {k: v for k, v in an.items() if k not in ("gain", "ranked")})
        if keep is None:
            keep = m.iloc[rows].reset_index(drop=True).assign(
                fold=fold[0], part=np.where(m.day.to_numpy()[rows] < fold[0], "es", "test"))
        keep[f"s:{a}"] = s.astype(np.float32)
        notes["arms"].append(an)
        keep.to_parquet(out / f"runners_{stem}.parquet", index=False)      # after each arm: a lost job keeps its arms
        (out / f"notes_{stem}.json").write_text(json.dumps(notes, indent=1, default=str))
        gc.collect()
    return 0


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def read_files(folder: Path) -> pd.DataFrame:
    """Every arm's residual on the same runners, from the fit jobs' files."""
    key = ["fold", "part", "race_id", "dog_id"]
    folds: dict[str, pd.DataFrame] = {}
    for p in sorted(folder.rglob("runners_*.parquet")):
        d = pd.read_parquet(p)
        f = str(d.fold.iloc[0])
        if f not in folds:
            folds[f] = d
            continue
        have = folds[f]
        if not have[key].reset_index(drop=True).equals(d[key].reset_index(drop=True)):
            raise SystemExit(f"no reading: {p.name} holds other rows than the fold's first file")
        for c in d.columns:
            if c.startswith("s:"):
                if c in have and not np.allclose(have[c], d[c], atol=1e-4):
                    raise SystemExit(f"no reading: {c} was fitted twice with different results")
                have[c] = d[c]
    if not folds:
        raise SystemExit("no data found: no fitted files")
    return pd.concat([folds[f] for f in sorted(folds)], ignore_index=True)


def fit_slopes(S: np.ndarray, base, won, st, n) -> np.ndarray:
    """The slopes of the residuals in ``S`` (columns) on top of the BSP, by the winner's likelihood."""
    from scipy.optimize import minimize
    y = won / np.repeat(np.maximum(np.add.reduceat(won, st), 1), n)
    has = np.repeat(np.add.reduceat(won, st) > 0, n)
    sd = np.maximum(S.std(0), 1e-12)
    Z = S / sd

    def f(b):
        p = softmax(base + Z @ b, st, n)
        return -(y * np.log(np.clip(p, 1e-12, 1))).sum() / len(st), Z.T @ np.where(has, p - y, 0.0) / len(st)
    return minimize(f, np.zeros(S.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-8}).x / sd


def interval(v, day, n_boot=10_000, seed=0) -> list[float]:
    g = pd.DataFrame({"v": np.asarray(v, float), "d": np.asarray(day)}).groupby("d").v.agg(["sum", "count"])
    b = rb.day_bootstrap(g["sum"].to_numpy()[:, None], g["count"].to_numpy(float)[:, None], n_boot, seed)[:, 0]
    return [round(float(np.quantile(b, q)), 6) for q in (0.05, 0.95)]


def combos(arms: list[str], extra: str = "") -> dict[str, tuple[list[str], bool]]:
    """What is read: every arm that is on the win scale as it stands, and every named stack (``a&b``) or off-scale arm
    with slopes fitted on the early-stopping days (an off-scale arm beside its own base)."""
    out: dict[str, tuple[list[str], bool]] = {}
    for a in arms:
        if parse_arm(a).get("target") == "nfp":
            out[f"cur&{a}" if "pit" not in a.split("+") else f"pit&{a}"] = (
                ["pit" if "pit" in a.split("+") else "cur", a], True)
        else:
            out[a] = ([a], False)
    for x in filter(None, extra.split(",")):
        out[x] = (x.split("&"), True)
    return {k: v for k, v in out.items() if all(a in arms for x in v[0] for a in members(x))}


def members(x: str) -> list[str]:
    """The arms of one stacked member: an arm, or ``(a*b)``, the plain mean of arms too alike to have a slope each."""
    return x.strip("()").split("*")


def win_lays(es: pd.DataFrame, test: pd.DataFrame, se: np.ndarray, st: np.ndarray) -> pd.DataFrame:
    """The live rule's win lays by these residuals: the test runners at or under the lowest ``LAY_SHARE`` of the
    early-stopping days' race-centred residuals."""
    c = lambda x, r: r - pd.Series(r).groupby(x.race_id.to_numpy()).transform("mean").to_numpy()               # noqa: E731
    return test[(c(test, st) <= np.quantile(c(es, se), LAY_SHARE)) & (test.bsp > 1).to_numpy()]


def lay_return(picked: pd.DataFrame) -> dict:
    """Laid at the BSP, each risking 1, netted by race, the account's commission off a race's gain (the code of
    residual_batch.lay_readings, the win market)."""
    from greyhound.costs import COMMISSION
    from research.greyhound import residual_strategies as rs
    from research.greyhound.sp_harness import read
    if not len(picked):
        return {"bets": 0, "note": "no data found"}
    risk, gross = rs.hold("lay", picked.bsp, picked.won, np.ones(len(picked)))
    r = read(rs.per_race(picked.day, picked.race_id, risk, gross, COMMISSION), 1)
    return {k: r.get(k) for k in ("bets", "days", "roi_%", "roi_90%", "t")}


def reading(d: pd.DataFrame, stacks: str = "", against: str = "cur", n_boot: int = 10_000, lays: bool = False) -> dict:
    """Each combination's gain a race over the BSP and over ``against``, by fold and pooled, on the winner's log-loss;
    and beside it the squared error of the race-centred normalised finish, on slopes from the early-stopping days."""
    fitted_arms = [c[2:] for c in d.columns if c.startswith("s:")]
    lost = {a: sorted(d.fold[d[f"s:{a}"].isna()].unique().tolist()) for a in fitted_arms}
    lost = {a: v for a, v in lost.items() if v}
    arms = [a for a in fitted_arms if a not in lost]
    unknown = sorted({a for x in stacks.split(",") if x for y in x.split("&") for a in members(y)} - set(arms))
    if unknown:
        raise SystemExit(f"no reading: a stack names arms that are not fitted on every fold: {unknown}")
    todo = combos(arms, stacks)
    if against not in todo:  # an arm, or a stack named in ``stacks``
        raise SystemExit(f"no reading: {against} is not fitted on every fold, or is a stack that is not named")
    parts, slopes, picked = [], {}, {}
    for f, x in d.groupby("fold", sort=True):
        es, te = x[x.part == "es"], x[x.part == "test"]
        ge, gt = (groups(pd.factorize(v.race_id)[0]) for v in (es, te))
        be, bt = (np.log(np.clip(v.bsp_p_norm.to_numpy(float), 1e-9, 1)) for v in (es, te))
        we, wt = es.won.to_numpy(float), te.won.to_numpy(float)
        ye, yt = finish(es.position, *ge), finish(te.position, *gt)
        De, Dt = finish_design(be, *ge), finish_design(bt, *gt)
        oke, okt = np.isfinite(ye), np.isfinite(yt)

        def sq(Me, Mt):
            b = np.linalg.lstsq(Me[oke], ye[oke], rcond=None)[0]
            return np.add.reduceat(np.where(okt, (np.where(okt, yt, 0) - Mt @ b) ** 2, 0.0), gt[0])
        row = {"day": te.day.to_numpy()[gt[0]], "fold": f, "bsp": win_nll(bt, wt, *gt), "f:bsp": sq(De, Dt)}
        for name, (cs, fitted) in todo.items():
            Se, St = (np.column_stack([v[[f"s:{a}" for a in members(c)]].to_numpy(float).mean(1) for c in cs])
                      for v in (es, te))
            b = fit_slopes(Se, be, we, *ge) if fitted else np.ones(1)
            slopes.setdefault(name, {})[f] = [round(float(v), 3) for v in b]
            row[name] = win_nll(bt + St @ b, wt, *gt)
            row[f"f:{name}"] = sq(np.column_stack([De, Se]), np.column_stack([Dt, St]))
            if lays:
                picked.setdefault(name, []).append(win_lays(es, te, Se @ b, St @ b))
        parts.append(pd.DataFrame(row))
    r = pd.concat(parts, ignore_index=True)
    others = [a for a in todo if a != against]
    test = d[d.part == "test"]
    sds = {a: float(test[f"s:{a}"].std()) for a in arms}
    whole = set(r.fold) == {f[0] for f in SCREEN_FOLDS} or len(set(r.fold)) == 1 and min(r.day) > SCREEN_TO
    z = t_values(r, others, against, n_boot)
    out = {"tag": TAG, "against": against, "arms_missing_folds": lost, "every_fold": bool(whole),
           "max_t_90%": z["line"], "residual_sd": {a: round(v, 4) for a, v in sds.items()}, "races": int(len(r)), "days": int(r.day.nunique()),
           "from": str(r.day.min()), "to": str(r.day.max()), "arms": {}}
    for name in todo:
        gain = r[against] - r[name]
        by = gain.groupby(r.fold).mean()
        lo = interval(gain, r.day, n_boot)
        out["arms"][name] = {
            "over_bsp": round(float((r.bsp - r[name]).mean()), 6), "over_bsp_90%": interval(r.bsp - r[name], r.day, n_boot),
            "gain": round(float(gain.mean()), 6), "90%": lo, "by_fold": {k: round(float(v), 6) for k, v in by.items()},
            "finish_gain_e6": round(1e6 * float((r[f"f:{against}"] - r[f"f:{name}"]).mean()), 2),
            "finish_90%_e6": [round(1e6 * v, 2) for v in interval((r[f"f:{against}"] - r[f"f:{name}"]) * 1.0, r.day, n_boot)],
            "slopes": slopes[name], "t": z["t"].get(name), "race_sd": round(float(gain.std()), 4),
            "forward": bool(whole and lo[0] > 0 and (by > 0).sum() * 3 >= 2 * len(by)),
            "strong": bool(whole and name in z["t"] and z["t"][name] > z["line"])}
        if lays:
            out["arms"][name]["lays"] = lay_return(pd.concat(picked[name], ignore_index=True))
    return out


def t_values(r: pd.DataFrame, arms: list[str], against: str, n_boot: int) -> dict:
    """Each arm's gain over its bootstrap error, and the line the best of this many useless arms stays under nine
    times in ten (the largest of all on the same draws of the days). Only this table's arms are in it: the ledger's
    count is larger, so the line is the least a gain must clear."""
    if not arms:
        return {"t": {}, "line": None}
    g = pd.DataFrame({a: r[against] - r[a] for a in arms}).groupby(r.day.to_numpy())
    num, den = g.sum().to_numpy(), np.repeat(g.size().to_numpy(float)[:, None], len(arms), 1)
    b, est = rb.day_bootstrap(num, den, n_boot, 0), num.sum(0) / den.sum(0)
    se = np.maximum(b.std(0), 1e-15)
    return {"t": {a: round(float(v), 2) for a, v in zip(arms, est / se)},
            "line": round(float(np.quantile(((b - est) / se).max(1), 0.90)), 2)}


def markdown(res: dict) -> str:
    md = [f"## The residual lab ({res['tag']})", "",
          f"{res['races']:,} races on {res['days']} days, {res['from']} to {res['to']}. The winner's log-loss gain a race "
          f"over the BSP and over `{res['against']}`, 90% by day (above 0 is better); the finish: the drop in squared "
          "error a race on the race-centred normalised finishing position, in millionths.", "",
          "| Arm | Over the BSP | Over the base | 90% | By fold | t | Finish | 90% | Forward | Strong |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a, x in sorted(res["arms"].items(), key=lambda t: -t[1]["gain"]):
        md.append(f"| {a} | {x['over_bsp']} | {x['gain']} | {x['90%']} | {list(x['by_fold'].values())} | {x['t']} | "
                  f"{x['finish_gain_e6']} | {x['finish_90%_e6']} | {x['forward']} | {x['strong']} |")
    md += ["", f"Strong: t over {res['max_t_90%']}, the line the best of these arms would stay under nine times in ten if "
           f"none had anything. Arms missing a fold, not read: {res['arms_missing_folds'] or 'none'}."]
    if any("lays" in x for x in res["arms"].values()):
        md += ["", f"Win lays at the BSP on the lowest {LAY_SHARE:.0%} of residuals (cut on the early-stopping days), risking "
               "1 each, commission off:", "", "| Arm | Lays | Return, % | 90% | t |", "|---|---|---|---|---|"]
        md += [f"| {a} | {v['bets']} | {v.get('roi_%')} | {v.get('roi_90%')} | {v.get('t')} |"
               for a, v in ((a, x["lays"]) for a, x in res["arms"].items())]
    return "\n".join(md)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", default="", help="arms, comma-separated; knobs joined by +")
    ap.add_argument("--fold", default="", help="<from>:<to>, the test days")
    ap.add_argument("--seeds", default="1-8")
    ap.add_argument("--holdout", action="store_true", help="read past the screen (the ledger allows it once)")
    ap.add_argument("--read", default="", help="the folder of the fit jobs' files")
    ap.add_argument("--stacks", default="", help="stacks to read, comma-separated: cur&ridge")
    ap.add_argument("--against", default="cur")
    ap.add_argument("--lays", action="store_true", help="the win lays at the BSP each combination would have placed")
    ap.add_argument("--columns", default="", help="a folder of columns_<block>.parquet")
    ap.add_argument("--out", default="out/residual_lab")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.read:
        res = reading(read_files(Path(a.read)), a.stacks, a.against, lays=a.lays)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(res, indent=1))
        (out / "report.md").write_text(markdown(res))
        print(markdown(res))
        return 0
    lo, hi = a.fold.split(":")
    s0, s1 = (int(v) for v in a.seeds.split("-"))
    return fit([x for x in a.arms.split(",") if x], (lo, hi), tuple(range(s0, s1 + 1)), out, a.holdout,
               Path(a.columns) if a.columns else None)


if __name__ == "__main__":
    raise SystemExit(main())

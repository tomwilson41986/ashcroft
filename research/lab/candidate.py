"""The candidate (24 Dec 2026): research/lab/candidate.json says what it is, this file fits it, joins it, freezes it and reads it.

A candidate is
    members     trees (research/lab/race_trees.fit), each: name; loss race, rel, hub or ce; out, the blocks it is not shown; extras, columns by name
                (EXTRAS, or "module:function" with rt.fit's extra= contract); rate, rounds, bins, seeds (their mean), params; prices, the tag its
                out-of-sample fold prices are under (a file of a lab run, or a base of core.BASES); twin, the same for the twin
    pool        "pos" (weights by price, none below zero: research/lab/pool.py), "free", "flat" or "equal"
    layer, last what goes on the pooled price, in this order: "memory" (the miss memory, a miss two days old), a hook of HOOKS or
                "module:function", or null. A hook is f(lab, rows, u, learn, score) -> the log share on rows[score]: rows the lab's row
                numbers, whole races; u our log share on them; learn, score masks over rows. It learns from `learn` only
    runs        the lab runs whose artifacts hold the prices, a later one over an earlier
    coef        the memory's coefficients (none: data/models/miss_memory.json's, which freeze() writes in)
    half_years  control, winner and ce at the short recipe: what folds_2024.py fits
    frozen, numbers, tag    written by freeze(): the pool's and the curve's weights, for the candidate and its twin
The twin is the candidate without composite, class_move and the seven blocks (build.NEWER), everything else the same.

    python -m research.lab.candidate            read it on the folds, walked forward (needs a lab's meta; prices from LAB_PRICES or GitHub)
    python -m research.lab.candidate --freeze    fit its weights on the five folds, write them into candidate.json, print the ledger's line

New days are "fold 5" to every step: what is learned for them is learned on folds 0 to 4 and nothing else.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.lab import linear as ln, pool, race_trees as rt, score
from research.lab.build import NEWER
from research.lab.core import BASES, HOLDOUT, KEY, LIVE_FROM, ROOT, open_lab, out_dir, say

FILE, LEDGER = ROOT / "research/lab/candidate.json", ROOT / "reports/research_ledger.jsonl"
LOSS = {"race": {}, "hub": {"kl": None}, "rel": {"loss": rt.RelLoss}, "ce": {"absolute": 0.0}}
EXTRAS = {"ridge": "research.lab.race_trees:ridge_columns", "sum": "research.lab.cells:sum_columns", "misses": "research.lab.candidate:miss_columns"}
HOOKS = {"seq": "research.lab.candidate:seq_layer", "seq_full": "research.lab.candidate:seq_full", "ridge": "research.lab.candidate:last_ridge"}
NEW, STOP = 5, 315.0                    # the label of days off the folds; the clock: 15 minutes are kept, so a fit stops at 300
EVERY = dict(loss="race", out=[], extras=[], rate=rt.RATE, rounds=rt.ROUNDS, bins=rt.BINS, seeds=[42], params={})


# --- the file
def load(path=None) -> dict:
    c = json.loads(Path(path or FILE).read_text())
    c["members"] = [{**EVERY, **m} for m in c["members"]]
    c["half_years"] = {k: {**EVERY, **m, "name": k} for k, m in c.get("half_years", {}).items()}
    for m in [*c["members"], *c["half_years"].values()]:
        if m["loss"] not in LOSS or not m["seeds"] or m["rounds"] < 1:
            raise ValueError(f"{m['name']}: a loss of {', '.join(LOSS)}, a seed and rounds, please: {m}")
    if len({m["name"] for m in c["members"]}) != len(c["members"]) or c["pool"] not in (*pool.FORMS, "equal"):
        raise ValueError("a member's name twice, or no such pool")
    return c


def sha(path=None) -> str:
    return hashlib.sha256(Path(path or FILE).read_bytes()).hexdigest()


def frozen(path=None, ledger=None) -> dict:
    """The candidate, if it is frozen, registered, its text the one the ledger holds, and not read yet. Else nothing is opened."""
    c, h = load(path), sha(path)
    if c.get("frozen") is not True:
        raise PermissionError("candidate.json is not frozen: the live days stay shut")
    lines = [json.loads(x) for x in Path(ledger or LEDGER).read_text().splitlines() if x.strip()]
    mine = [d for d in lines if d.get("tag") == c["tag"]]
    held = [d["candidate_sha256"] for d in mine if d.get("candidate_sha256")]
    if not any(d.get("kind") == "preregistration" for d in mine):
        raise PermissionError(f"the ledger has no registration of {c['tag']}: the live days stay shut")
    if not held or held[-1] != h:
        raise PermissionError(f"the ledger's candidate_sha256 for {c['tag']} is {held[-1] if held else 'not there'}, the file's is {h}: the live days stay shut")
    if any(d.get("kind") == "result" for d in mine):
        raise PermissionError(f"{c['tag']} has its result in the ledger: the live days are read once")
    return c


def twin(m: dict) -> dict:
    return {**m, "name": f"twin_{m['name']}", "out": sorted({*m["out"], *NEWER}), "prices": m["twin"]}


def same(a, b) -> bool:
    return all(a.get(k) == b.get(k) for k in (*EVERY, "kl") if k != "out") and set(a["out"]) == set(b["out"])


def sides(c) -> dict:
    """{"candidate": members, "twin": members}: a member that never saw the new blocks is its own twin, fitted once."""
    return {"candidate": c["members"], "twin": [m if same(m, twin(m)) and m["prices"] == m["twin"] else twin(m) for m in c["members"]]}


# --- a member
def shown(lab, side):
    """The lab as a side's layers may read it: the twin's know nothing of the new blocks either."""
    return view(lab, names=lab.names_of(groups_out=NEWER)) if side == "twin" else lab


def _call(name, short):
    mod, fn = short.get(name, name).split(":")
    try:
        return getattr(importlib.import_module(mod), fn)
    except ImportError as e:
        raise ImportError(f"{name!r} is {mod}:{fn}, which is not here: {e}") from e


def _extra(names):
    fs = [_call(n, EXTRAS) for n in names]
    return (lambda lab, k, rows, n: {c: x for f in fs for c, x in f(lab, k, rows, n).items()}) if fs else None


def view(lab, **over):
    """The same lab with some of its attributes replaced (the matrix is shared, nothing is written to it)."""
    v = copy.copy(lab)
    vars(v).update(over)
    return v


def fit_member(lab, m, tr, te, k="new", blind=False, minutes=STOP) -> np.ndarray:
    """One member fitted on the rows tr, its log share on the rows te (whole races): rt.fit on a lab whose only fold is this one and whose
    features are the member's, so that an extra column cannot hold what the member is not shown. The rounds and the rate are the member's; a
    clock can only cut them short, and says so. blind: the results of te are taken away first, so nothing printed by a fit reads them, and a fit the
    clock cuts is an error: days that are read once are not read on half a booster."""
    d = lab.meta["race_date"].to_numpy(object)                  # numpy has no smallest of a fixed-width text array
    gap = (pd.Timestamp(d[te].min()) - pd.Timestamp(d[tr].max())).days
    if gap < 30:
        raise ValueError(f"{gap} days between the training rows and the scored ones, 30 at least")
    y = lab.y.copy()
    if blind:
        y[te] = np.nan
    v = view(lab, names=lab.names_of(groups_out=m["out"]), _folds=[(k, np.asarray(tr), np.asarray(te))], y=y)
    say(f"{m['name']}: {json.dumps({q: m[q] for q in (*EVERY, 'kl') if q in m})}, {d[tr].min()} to {d[tr].max()}, prices {d[te].min()} to {d[te].max()}")
    us = []
    for seed in m["seeds"]:
        kw = LOSS[m["loss"]] | ({"kl": float(m["kl"])} if "kl" in m else {})
        us.append(ln.logshare(rt.fit(v, m["name"], **kw, extra=_extra(m["extras"]), folds=(k,), params={**m["params"], "seed": seed}, rate=m["rate"],
                                     rounds=m["rounds"], bins=m["bins"], minutes=minutes, report=False, stretch=False, whole=blind)[0][1], lab.race[te]))
    return ln.logshare(np.mean(us, 0), lab.race[te])


# --- pieces of other experiments as an extra or a hook (imported when asked for; misses and seq read the database: "# needs: db" in the experiment)
def miss_columns(lab, k, rows, n_train) -> dict:
    """research/lab/misses.py's columns. They rest on wf_history's prices; days it did not price (the live ones) are priced here by its own recipe, fitted
    on these training rows, so that the misses of two days before are known there as they were in training."""
    from research.lab import misses
    hist, te = lab.history(), rows[n_train:]
    if np.isnan(hist[te]).mean() > .5:
        v = view(lab, _folds=[(k, rows[:n_train], te)])
        hist[te] = lab.race_softmax(rt.fit(v, "wf_history", folds=(k,), params={"min_child_samples": 300}, rate=0.08, rounds=1500, report=False, stretch=False)[0][1], te)
    if "_people" not in lab._bases:
        lab._bases["_people"] = lab.people()
    return {c: x[rows] for c, x in misses.columns(misses.memory(lab.meta, lab._bases["_people"]), hist).items()}


def seq_full(lab, rows, u, learn, score_) -> np.ndarray:
    """seq_layer with its two nets, as it passed on the recorded books (seq-layer-live-1224): the fit needs torch, the price does not."""
    return seq_layer(lab, rows, u, learn, score_, net=True)


def seq_layer(lab, rows, u, learn, score_, net=False) -> np.ndarray:
    """model/seq_layer.py's trees (two seeds, no net) in the memory's place: taught by the races of `learn`, reading results and our misses two days old."""
    from model import seq_layer as sl
    from research.lab import core
    if "_runs" not in lab._bases:
        cols = ["race_type", "race_code", "race_class", "surface_type", "going_description", "dist_furlongs", "jockey_name", "trainer", "placing_numerical",
                "total_dst_bt", "official_rating", "number_of_runners", "bfsp"]
        r = core._db_rows(cols, str(pd.Timestamp("2023-01-01") - pd.Timedelta(days=sl.MAX_AGE))[:10], lab.live).drop_duplicates(KEY, keep="last").reset_index(drop=True)
        lab._bases["_runs"] = sl.facts(r, np.nan, pd.to_numeric(r["bfsp"], errors="coerce")), pd.MultiIndex.from_frame(r[KEY])
    past, key = lab._bases["_runs"]
    at = pd.Series(np.arange(len(past)), index=key).reindex(pd.MultiIndex.from_frame(lab.meta.iloc[rows][KEY].astype(str))).to_numpy(float)
    if np.isnan(at).any():
        raise ValueError(f"{int(np.isnan(at).sum())} runners of the lab are not in race_results")
    at = at.astype(int)
    p = np.full(len(past), np.nan)
    p[at] = np.exp(-u)
    past = past.assign(price=p)
    H = sl.History(past)
    m = sl.fit(past.iloc[at[learn]], H, net=net, threads=os.cpu_count() or 1)
    return u[score_] + sl.shift(past.iloc[at[score_]], H, m)


def last_ridge(lab, rows, u, learn, score_) -> np.ndarray:
    """last_ridge.py's arm of that name with its settings: the price's curve by cell, then the ridge by cell of every feature on what it leaves."""
    from research.lab import cells
    if "_Z" not in lab._bases or lab._bases["_Z"][2] != lab.names or not np.array_equal(lab._bases["_Z"][0], rows):
        a = np.flatnonzero((lab.meta["race_date"] < "2024-11-28").to_numpy() & (lab.race % 4 == 0))    # a column's centre and spread: no scored fold in it
        a = np.setdiff1d(a, rows)
        d = ln.frame(lab, a, rows)
        lab._bases["_Z"] = rows, np.column_stack([d.Z[d.n_tr:], cells.birth_columns(lab, rows, a)]), lab.names
    Z = lab._bases["_Z"][1]
    s, race, ly, cell = pool.starts(lab.race[rows]), lab.race[rows], lab.y[rows], cells.cells(lab)[rows]
    p, y, z = pool.centre(u, s), pool.centre(ly, s), pool.position(u)
    C = pool.centre(np.column_stack([u, u * z, u * z * z]), s)
    C = (C / C.std(0)).astype(np.float32)
    tr, te = np.flatnonzero(learn), np.flatnonzero(score_)
    i, b, cut = np.r_[tr, te], np.r_[np.zeros(len(tr), int), np.full(len(te), -1)], pool.starts(race[tr])
    c = p[i] + cells.cross(C[i], y[i] - p[i], cell[i], b, 50.0 / len(tr), 2000.0, near=-1)[1]
    k, n = int(cut[int(len(cut) * 2 / 3)]), len(tr)
    lam, pull = cells.choose(Z[tr], y[tr] - c[:n], cell[tr], race[tr], ly[tr], np.arange(k), np.arange(k, n), (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0), (3e3, 1e4, 3e4, 1e5), start=c[:n])
    return c[n:] + cells.cross(Z[i], y[i] - c, cell[i], b, lam, pull, near=-1)[1][n:]


# --- price files: the artifact lab-<job> holds <job>.csv, the job <tag>, <tag>_f<fold> or <tag>_<part>; a column a member
def save(lab, name, rows, prices: dict) -> pd.DataFrame:
    o = lab.meta.iloc[rows][KEY].astype(str).assign(**{c: np.exp(-u) for c, u in prices.items()})
    o.to_csv(out_dir() / f"{name}.csv", index=False)
    say(f"{name}.csv: {len(rows):,} runners, {', '.join(prices)}")
    return o


def files(tag, runs=()) -> dict:
    """{artifact name: [its price files of this tag]}, from LAB_PRICES/**/<artifact>/ (fetch_lab.sh's folders), else GitHub's runs in order."""
    is_art = re.compile(rf"lab-{tag}(_[a-z][0-9]?)?")
    read = lambda b: pd.read_csv(b, dtype={k: str for k in KEY})  # noqa: E731
    got: dict = {}
    if folder := os.environ.get("LAB_PRICES"):
        for d in sorted(p for p in Path(folder).rglob("lab-*") if p.is_dir() and is_art.fullmatch(p.name)):
            got[d.name] = [read(f) for f in sorted(d.rglob(f"{d.name[4:]}.csv"))]
    if got:
        return got
    from research.strat100 import data_a as da
    for run in runs:
        for name, z in reversed(da._artifact_zips(int(run), f"lab-{tag}", {})):       # GitHub lists the newest first: of a job run twice, that one
            if is_art.fullmatch(name):
                got[name] = [read(io.BytesIO(z.read(n))) for n in z.namelist() if os.path.basename(n) == f"{name[4:]}.csv"]
    return got


def place(lab, frames, col="predicted_bfsp") -> np.ndarray:
    """Prices by runner as a log share over the lab's rows, NaN where there is none; the later file over the earlier, a runner there twice its last row."""
    o = pd.concat([f[KEY + [col]] for f in frames if col in f], ignore_index=True).drop_duplicates(KEY, keep="last")
    idx = pd.MultiIndex.from_frame(lab.meta[KEY].astype(str))
    p = pd.Series(o[col].to_numpy(float), index=pd.MultiIndex.from_frame(o[KEY])).reindex(idx).to_numpy()
    p = np.where(idx.duplicated(keep="last"), np.nan, p)
    return lab.race_softmax(np.where(p > 1, -np.log(np.where(p > 1, p, 2.0)), np.nan))


def price(lab, tag, runs=()) -> np.ndarray:
    """An out-of-sample price by its tag; kept with the lab's bases, so that lab.report(against=(tag,)) knows it too."""
    if tag in BASES or tag in lab._bases:
        return lab.base(tag)
    frames = [f for fs in files(tag, runs).values() for f in fs]
    if not frames:
        raise FileNotFoundError(f"no data found: no prices of {tag} in LAB_PRICES or in runs {list(runs)}")
    u = place(lab, frames)
    say(f"   prices of {tag}: {np.isfinite(u).sum():,} runners, {np.isfinite(u[lab.fold >= 0]).sum():,} of the {int((lab.fold >= 0).sum()):,} scored")
    lab._bases[tag] = u
    return u.copy()


def wait(tag, name, minutes=300.0) -> list:
    """The price file of this run's other job <tag>_<name>, once that job has ended."""
    end, run = ln.T0 + 60 * minutes, os.environ.get("GITHUB_RUN_ID")
    while True:
        try:
            got = files(tag, [run] if run else [])
        except Exception as e:  # noqa: BLE001 - GitHub refuses now and then: ask again
            got, _ = {}, say(f"   {type(e).__name__}: {e}")
        if f := got.get(f"lab-{tag}_{name}"):
            return f
        if f == [] or not run or time.time() > end:
            raise RuntimeError(f"no data found: lab-{tag}_{name} {'ended without a price file' if f == [] else 'is not there'}")
        time.sleep(60)


# --- the chain on top of the members
def whole(lab, mask, prices) -> np.ndarray:
    """The rows of mask whose whole race is priced by everyone."""
    ok = mask & np.logical_and.reduce([np.isfinite(u) for u in prices]) & np.isfinite(lab.y)
    rows = np.flatnonzero(ok & (np.bincount(lab.race, ~ok, lab.R) == 0)[lab.race])
    say(f"   {len(rows):,} of {int(mask.sum()):,} runners in whole races with every price")
    return rows


def layers(lab, c, rows, u, fold) -> np.ndarray:
    m, old = lab.meta.iloc[rows], fold < NEW
    for name in filter(None, (c.get("layer"), c.get("last"))):
        v = u.copy()
        if name == "memory":
            v[old] = pool.Memory(m[old], lag=2, coef=c.get("coef")).on(u[old]) if old.any() else 0
            if not old.all():
                v[~old] = pool.Memory(m, lag=2, coef=c.get("coef")).on(u)[~old]
        else:
            f = _call(name, HOOKS)
            for k in np.unique(fold)[1:]:
                v[fold == k] = f(lab, rows, u, fold < k, fold == k)
        u = pool.soft(v, pool.starts(lab.race[rows]))
    return u


def _refit(held, fits, L, race, fold, out):
    """The stored weights on the new days in place of the refit's (which should be the same numbers)."""
    n = fold == NEW
    say(f"   the weights stored and the same fit made again differ by {np.abs(np.asarray(held) - fits[NEW].w).max():.1e} at most; the stored ones are used")
    fits[NEW].w = np.asarray(held, float)
    out[n] = fits[NEW].predict(L[n], pool.starts(race[n]))


def walk(lab, c, rows, L, fold, held=None) -> dict:
    """The members (rows x members) joined, layered and curve matched, each fold by what the folds before it taught; the rows labelled NEW by folds
    0 to 4, with the stored numbers {"pool", "curve"} where given. {"raw", "layered", "curve", "w": {...}}"""
    race, lb, s = lab.race[rows], np.log(lab.meta["bfsp"].to_numpy(float)[rows]), pool.starts(lab.race[rows])
    L, w = np.asarray(L, float).reshape(len(rows), -1), {}
    if c["pool"] == "equal" or L.shape[1] == 1:
        raw = pool.soft(L.mean(1), s)
    else:
        raw, fits = pool.pool_smooth(L, lb, race, fold, c["pool"])
        if held:
            _refit(held["pool"], fits, L, race, fold, raw)
        w["pool"] = {k: f.w for k, f in fits.items()}
    u = layers(lab, c, rows, raw, fold)
    v, fits = pool.pool_smooth(u, lb, race, fold, "free")
    if held:
        _refit(held["curve"], fits, u[:, None], race, fold, v)
    return {"raw": raw, "layered": u, "curve": v, "w": w | {"curve": {k: f.w for k, f in fits.items()}}}


def pooled(lab, c, u: dict | None = None, show=True) -> dict:
    """The candidate on the scored folds, walked forward, read on folds 1 to 4 against the gate with the memory, the best pool of what was held
    before the night (cx2, rx16) and its own members at equal weights: all with the same layers and the same freedom to redraw the curve."""
    u = u or {m["name"]: price(lab, m["prices"], c["runs"]) for m in c["members"]}
    B = {n: lab.base(n) for n in ("gate_fxhm", "cx2", "fxhm_rx16_stn")}
    rows = whole(lab, lab.fold >= 0, [*u.values(), *B.values()])
    fold, at = lab.fold[rows], lambda *x: np.column_stack([a[rows] for a in x])
    mem = {**c, "layer": "memory", "last": None}
    got = {"candidate": walk(lab, c, rows, at(*u.values()), fold), "gate": walk(lab, mem, rows, at(B["gate_fxhm"]), fold),
           "pool (cx2, rx16)": walk(lab, {**mem, "pool": "pos"}, rows, at(B["cx2"], B["fxhm_rx16_stn"]), fold)}
    if c["pool"] != "equal" and len(u) > 1:
        got["equal weights"] = walk(lab, {**c, "pool": "equal"}, rows, at(*u.values()), fold)
    late = fold > 0
    R = score.Races(lab, rows[late])
    arms = {f"{n}, {k}": R.soft(g[k][late]) for n, g in got.items() for k in ("layered", "curve")}
    control = {f"candidate, {k}": f"{n}, {k}" for n in ("equal weights", "pool (cx2, rx16)", "gate") if n in got for k in ("layered", "curve")}
    say(f"The candidate on folds 1 to 4, {len(R.rows):,} runners in {R.G:,} races; pool {c['pool']}, layer {c.get('layer')}, last {c.get('last')}")
    out = pool.read(R, arms, control, base="gate, curve", say=say) if show else {}
    for n in [n for n in got if n != "candidate"]:
        d = R.paired(R.stats(arms["candidate, curve"]), R.stats(arms[f"{n}, curve"]))
        say(f"  candidate less {n}, layered and curve matched: {words(d)}: {'PASS' if passes(d) else 'no pass'}")
    for k, w in got["candidate"]["w"].get("pool", {}).items():
        if c["pool"] in ("pos", "free"):
            say(f"  fold {k}, weights near 77, 15 and 2.9: " + "; ".join(f"{n} {x[0]:.2f} {x[1]:.2f} {x[2]:.2f}" for n, x in zip(u, w.reshape(-1, 3) @ pool.bernstein(np.array([-1.5, 0, 1.5])).T)))
    save(lab, "candidate", rows, {"predicted_bfsp": got["candidate"]["layered"]})
    return {"rows": rows, "got": got, "read": out}


def passes(d, bar=0.0007) -> bool:
    """The night's bar: the error at least 0.0007 lower, resolved; cross-entropy, Brier skill and concordance not resolved worse."""
    return bool(d["error"][0] <= -bar and d["error"][2] < 0 and d["ce"][1] <= 0 and d["brier_skill"][2] >= 0 and d["concordance"][2] >= 0)


def words(d) -> str:
    return f"error {pool._iv(d['error'])}  CE {pool._iv(d['ce'], '+.2f')}  Brier skill {pool._iv(d['brier_skill'])}  concordance {pool._iv(d['concordance'])}"


def duel(lab, c, a, b) -> dict:
    """Prices a less prices b (tags), each alone with the memory and its curve matched, folds 1 to 4."""
    u, one = [price(lab, t, c["runs"]) for t in (a, b)], {**c, "pool": "equal", "layer": "memory", "last": None}
    rows = whole(lab, lab.fold >= 0, u)
    late = lab.fold[rows] > 0
    R = score.Races(lab, rows[late])
    say(f"{a} less {b}, each with the memory and its curve matched, folds 1 to 4, {len(R.rows):,} runners")
    return pool.read(R, {t: R.soft(walk(lab, one, rows, x[rows], lab.fold[rows])["curve"][late]) for t, x in zip((a, b), u)}, {a: b}, say=say)[a]["less"]


def freeze(lab, path=None) -> str:
    """The pool's and the curve's weights fitted on all five folds, for the candidate and its twin, written into the file; the ledger's line."""
    path = Path(path or FILE)
    c, raw = load(path), json.loads(path.read_text())
    raw["numbers"] = {}
    if c.get("layer") == "memory" and not c.get("coef"):                    # in the frozen text too, not in a file beside it
        raw["coef"] = json.loads((ROOT / "data/models/miss_memory.json").read_text())["coef"]
    for side, ms in sides(c).items():
        u = [price(lab, m["prices"], c["runs"]) for m in ms]
        rows = whole(lab, lab.fold >= 0, u)
        L, race, lb, fold = np.column_stack([x[rows] for x in u]), lab.race[rows], np.log(lab.meta["bfsp"].to_numpy(float)[rows]), lab.fold[rows]
        s, g = pool.starts(race), walk(shown(lab, side), c, rows, L, fold)
        raw["numbers"][side] = {"from": [m["prices"] for m in ms], "runners": len(rows), "first": lab.meta["race_date"].iloc[rows[0]], "last": lab.meta["race_date"].iloc[rows[-1]],
                                **({"pool": [float(x) for x in pool.Pool(c["pool"]).fit(L, lb, s).w]} if "pool" in g["w"] else {}),
                                "curve": [float(x) for x in pool.Pool("free").fit(g["layered"], lb, s).w]}
    raw["frozen"] = True
    path.write_text(json.dumps(raw, indent=1) + "\n")
    line = json.dumps({"when": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}", "kind": "freeze", "tag": raw["tag"], "sport": "horse_racing", "candidate_sha256": sha(path),
                       "note": "research/lab/candidate.json as committed with this line; live_once.py runs on this text only, once."})
    say("The ledger's line (append it to reports/research_ledger.jsonl in the commit that holds the file):\n" + line)
    return line


# --- new days
def on_new(lab, c, members, new, u_new: dict, held=None) -> tuple:
    """walk() over the folds and the rows `new` (a mask) together. u_new {member: log share over the lab's rows, on the new days}. (rows, fold, walk)"""
    u = []
    for m in members:
        x = price(lab, m["prices"], c["runs"])
        u.append(np.where(new, u_new[m["name"]], np.where(lab.fold >= 0, x, np.nan)))
    rows = whole(lab, new | (lab.fold >= 0), u)
    fold = np.where(new[rows], NEW, lab.fold[rows])
    return rows, fold, walk(lab, c, rows, np.column_stack([x[rows] for x in u]), fold, held)


def common(*got, of=lambda fold: fold == NEW):
    """The rows every (rows, fold, walk) holds among those folds, and each one's place in them."""
    keep = got[0][0][of(got[0][1])]
    for rows, fold, _ in got[1:]:
        keep = np.intersect1d(keep, rows[of(fold)])
    return keep, [np.searchsorted(rows, keep) for rows, _, _ in got]


def money(lab, sides_: dict) -> dict:
    """The owner's staking (score.Money, scripts/clv_betfair.py's: 3% bar, to win GBP250, the morning average price closed at the BSP) on the new days:
    the closing model of each month is fitted on the months before it, the folds' with each side's own prices there. {side: (rows, fold, log share)}"""
    from model import race_book as rb
    out, bets = {}, {}
    both = np.intersect1d(*[r for r, _, _ in sides_.values()])
    fold = next(f[np.searchsorted(r, both)] for r, f, _ in sides_.values())
    R = score.Races(lab, both)
    d = score.Money(R).d
    first = int(R.g[fold == NEW].min())
    if not (R.g[fold == NEW] >= first).all() or (R.g[fold != NEW] >= first).any():
        raise ValueError("the new days are not the last ones")
    got = score._all_bets(d, R.G, {n: R.soft(u[np.searchsorted(r, both)]) for n, (r, _, u) in sides_.items()})
    if any(b is None for b in got.values()):
        say("Money: no data found (too few whole races with a Betfair morning price)")
        return out
    new = d[d["g"] >= first].assign(predicted_bfsp=2.0)
    w = rb.whole_races(new, field=new.groupby("race").size())
    if w.empty:
        say("Money: no data found (no whole race of the new days has a Betfair morning price)")
        return out
    M = score.Money(score.Races(lab, both[fold == NEW]))
    say(f"Money on {w['race'].nunique():,} whole races of {w['race_date'].nunique()} new days with a morning price, {w['race_date'].min()} to {w['race_date'].max()}")
    for n, b in got.items():
        bets[n] = {"days": w["race_date"].nunique(), **{k: b[k][first:] for k in ("bets", "staked", "clv", "result")}}
        out[n], text = M.line(n, bets[n])
        say(text)
    a, b = bets
    z = out["less"] = M.less(bets[a], bets[b])
    say(f"  {a} less {b}: GBP a day {score._iv(z['a_day'], '+.2f')} as staked, {score._iv(z['a_day_equal_stakes'], '+.2f')} at {b}'s turnover")
    return out


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args(argv)
    lab = open_lab()
    if lab.live or (lab.meta["race_date"] >= HOLDOUT).any():
        raise SystemExit(f"the candidate is read and frozen with the days from {LIVE_FROM} shut: unset LAB_LIVE")
    pooled(lab, load())
    if a.freeze:
        freeze(lab)


if __name__ == "__main__":
    main()

"""The US research harness: a batch of feature blocks read against M0 through the monthly folds, with placebos, a Holm
correction across the batch, a power helper, and the reproduction of M0 that must come first.

US model review of 7 Dec 2026 (reports/us_model_review_1207.md section 4 "Validation", "Hold-out", "Benter test";
section 8 PR C). Registered as us-harness-1208 in reports/research_ledger.jsonl before any run.

THE REPRODUCTION (--reproduce) comes before anything else reads through the harness. It refits M0 on the S3 targets
and must give the ledger's figures to 4 places, or the run exits 1:

    pooled MAE of log chance against the BSP          0.7235   (us-bsp-model-1202 result, run 46848320847)
    the same weighted by the BSP chance p_norm         0.5671   (us-scorecard-1204 result, run 47327060550)

M0's original scheme was NOT monthly. us/model.py fitted it by year through au.model.walk_forward: for each test year
Y in 2018-2026, LightGBM (au.model.PARAMS, 400 rounds) on every runner dated before 1 Jan Y, the logit of the
race-normalised BSP chance as the target, au/features.py's Betfair-only history (built by us.leakcheck.build with
its options off, which is au's own build), never refitted inside Y, no purge. The stored file it wrote held
1,467,612 scored runners dated 2018-01-01 to 2026-11-30 (us-scorecard-1204 result). So the reproduction:

  1. reads the targets and keeps meeting dates up to REPRODUCE_LAST_DAY (2026-11-30), the original's last day: the
     targets have grown since, and a new track spelling would move au/features.py's integer track codes;
  2. checks what it kept against the lockbox (us/folds.py lockbox_guard);
  3. builds the features and fits with au.model.walk_forward itself, years 2018-2026, 400 rounds: the original code
     path, not a copy of it. us/folds.yearly_folds is checked to select the same fit and test rows as walk_forward;
  4. scores both figures as us/score.py does (us.score.gate for the pooled figure; sum p_norm x error / sum p_norm
     over the same rows for the weighted one).

The new monthly folds are ADDITIONAL (--monthly 2026-01:2026-11): M0 refitted month by month with the 1-day purge
on the same rows, scored beside the yearly prices on the rows both price. Descriptive: it does not enter the pass.

THE BATCH (``run_batch``; the CLI's --batch reads a registered batch only). Each block is a set of columns beside
M0's features. For every block, through the same monthly folds:

  - the M-model read: M0 + block against M0, scored on the error against the BSP (the owner's rule of 18 Nov 2026
    for a change to the price model): the race's p_norm-weighted mean |log p - log p_norm|, paired by race, block
    minus M0; one-sided p = the share of 1,000 whole-race resample means at or above zero (us.benter.boot_p);
  - the Benter read: a conditional logit of the winner, stage A log p_price, stage B log p_price + the block's
    columns (linear), fitted on each fold's fit window and scored on its test month (us.benter.fit and
    winner_logloss by import); per race d_ll = stage B minus stage A winner log loss; the same one-sided p; the
    out-of-sample likelihood ratio and the delta pseudo-R2 against a uniform field reported. p_price is the BSP
    chance unless the batch names a decision-price column (review section 4: "beside the decision price");
  - two placebos, each read both ways: NOISE, the block's width of standard normal columns fixed by the runner
    (model/blocks/placebo.py by import), and SHUFFLED-DATE, the block's own real values moved whole-race to another
    race of the same field size, seeded: the values are real and the link to the horse and the day is broken.

Holm across the batch: every real block's two reads (2 x blocks hypotheses) in one family at FAMILY_ALPHA one-sided
(us.benter.HOLM_SECOND: 0.05, the level a 90% interval clear of zero tests). A read passes when Holm rejects it
(the Benter read also needs an out-of-sample likelihood ratio above zero). The batch is VOID if any placebo passes
either read at the family's first Holm bar, FAMILY_ALPHA / m (m = the real hypotheses): a placebo that clears the
bar a real block must clear first means the harness is finding noise, and no verdict of that batch stands. A
block's pass is a better forecast or a column beside the price, not a trading rule: any rule built on one still
needs us/gate.py's deflated Sharpe >= 0.95 with every US trial counted.

THE POWER HELPER (--power): from the se of a prior read's delta log loss (its JSON: the 90% interval and the scored
races), the races needed to see a target effect at a one-sided level and power.

    python -m us.block_batch --reproduce --out out/                                  # S3 in, exit 1 unless 4 dp
    python -m us.block_batch --reproduce --monthly 2026-01:2026-11 --out out/        # plus the monthly folds
    python -m us.block_batch --power reports/us_ml2026/us-ml-benter-1205_read_run47337798316.json --effect 0.0005
    python -m us.block_batch --batch spec.json --read-tag <registered tag> --out out/   # a registered batch, once

Read-only: nothing is written to S3 and nothing reaches Betfair.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from us import folds as F
from us.benter import BOOT_N, BOOT_SEED, HOLM_SECOND

log = logging.getLogger(__name__)

KEYS = ["market_id", "selection_id"]
#: M0's original read (ledger us-bsp-model-1202 result, run 46848320847): the pooled MAE of log chance vs the BSP
EXPECTED_MAE = 0.7235
#: the same weighted by the BSP chance (ledger us-scorecard-1204 result, run 47327060550, primary m0)
EXPECTED_MAE_W = 0.5671
#: the original's scored runners and last day (us-scorecard-1204 result: 1,467,612 runners, 2018-01-01 to 2026-11-30)
EXPECTED_RUNNERS = 1467612
REPRODUCE_LAST_DAY = "2026-11-30"
REPRODUCE_YEARS = (2018, 2026)
REPRODUCE_ROUNDS = 400
#: the Holm family level, one-sided: us/benter.py's (the level a 90% interval clear of zero tests)
FAMILY_ALPHA = HOLM_SECOND
#: the power a planned read is sized for
POWER = 0.8
#: the interval a prior read reports (au.model._race_boot's 5th to 95th percentile)
CI_LEVEL = 0.9
SHUFFLE_SEED = 7


# ------------------------------------------------------------------------------------------------------------ fitting

def fit_folds(d: pd.DataFrame, feats: list[str], folds: list[F.Fold], rounds: int, tune: bool = False,
              max_rounds: int = 2000, patience: int = 50, date_col: str = F.DATE_COL) -> pd.DataFrame:
    """LightGBM (au.model.PARAMS, the logit of p_norm as target, au/model.py's) fitted on each fold's fit window and
    pricing its test month, each chance normalised within its market. With ``tune`` the round count is the median
    best iteration of early stopping over the fold's inner folds (never its test month); else ``rounds``."""
    import lightgbm as lgb

    from au.model import PARAMS, _logit, _norm_within
    d = d[d["p_norm"].notna()]
    out = []
    for f in folds:
        tr, te = d[f.fit_mask(d[date_col])], d[f.test_mask(d[date_col])].copy()
        if tr.empty or te.empty:
            log.info("fold %s skipped: %d fit rows, %d test rows", f.name, len(tr), len(te))
            continue
        n = rounds
        if tune and f.inner:
            best = []
            for i in f.inner:
                itr, iva = d[i.fit_mask(d[date_col])], d[i.test_mask(d[date_col])]
                if itr.empty or iva.empty:
                    continue
                b = lgb.train(PARAMS, lgb.Dataset(itr[feats].astype("float32"), _logit(itr["p_norm"].to_numpy())),
                              num_boost_round=max_rounds,
                              valid_sets=[lgb.Dataset(iva[feats].astype("float32"), _logit(iva["p_norm"].to_numpy()))],
                              callbacks=[lgb.early_stopping(patience, verbose=False)])
                best.append(int(b.best_iteration or max_rounds))
            n = int(np.median(best)) if best else rounds
        booster = lgb.train(PARAMS, lgb.Dataset(tr[feats].astype("float32"), _logit(tr["p_norm"].to_numpy())),
                            num_boost_round=n)
        raw = 1.0 / (1.0 + np.exp(-booster.predict(te[feats].astype("float32"))))
        te["p_model"] = _norm_within(te["market_id"], raw)
        te["fold"], te["rounds"] = f.name, n
        out.append(te)
    if not out:
        raise ValueError("no fold had rows to fit and to price")
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------------------------------------- placebos

def noise_placebo(d: pd.DataFrame, width: int, prefix: str = "pbn") -> tuple[pd.DataFrame, list[str]]:
    """``width`` columns of standard normal noise fixed by the runner: model/blocks/placebo.py's build (by import),
    keyed on the market as the race and the horse's name, ten columns a call; a block wider than ten takes further
    calls with the call number added to the key. Returns the frame with the columns and their names."""
    from model.blocks import placebo
    if width < 1:
        raise ValueError("a placebo needs at least one column")
    base = pd.DataFrame({"raceid": d["market_id"].astype(str), "horse_name": d["horse"].astype(str)
                         if "horse" in d else d["selection_id"].astype(str)}, index=d.index)
    cols, parts = [], []
    k = 0
    while len(cols) < width:
        key = base.assign(horse_name=base["horse_name"] + (f"|{k}" if k else ""))
        got = placebo.build(key)[placebo.FEATURES]
        take = min(placebo.N_COLS, width - len(cols))
        names = [f"{prefix}_{len(cols) + j + 1}" for j in range(take)]
        parts.append(got.iloc[:, :take].set_axis(names, axis=1))
        cols += names
        k += 1
    out = d.drop(columns=[c for c in cols if c in d]).join(pd.concat(parts, axis=1))
    return out, cols


def shuffled_date_placebo(d: pd.DataFrame, cols: list[str], seed: int = SHUFFLE_SEED, prefix: str = "pbs",
                          date_col: str = F.DATE_COL) -> tuple[pd.DataFrame, list[str], dict]:
    """The block's real values moved whole-race to another race of the same field size (a seeded permutation of the
    races in each field-size cell; the k-th runner by selection id takes the k-th runner's values). The values and
    their spread within a race are real; their link to the horse and the day is broken."""
    races = d.groupby("market_id").agg(field=("selection_id", "size"), day=(date_col, "first")).reset_index()
    rng = np.random.default_rng(seed)
    donor = {}
    for _, g in races.groupby("field", sort=True):
        ids = g["market_id"].to_numpy()
        donor.update(zip(ids, ids[rng.permutation(len(ids))]))
    ordered = d.sort_values(KEYS)
    rank = ordered.groupby("market_id").cumcount()
    src = ordered[KEYS + cols].assign(_k=rank.to_numpy())
    dst = ordered[KEYS].assign(_k=rank.to_numpy(), _donor=ordered["market_id"].map(donor).to_numpy())
    moved = dst.merge(src.rename(columns={"market_id": "_donor", "selection_id": "_ds"}), on=["_donor", "_k"],
                      how="left")
    names = [f"{prefix}_{c}" for c in cols]
    vals = moved.set_index(KEYS)[cols].set_axis(names, axis=1)
    out = d.drop(columns=[c for c in names if c in d]).merge(vals.reset_index(), on=KEYS, how="left")
    day = races.set_index("market_id")["day"]
    same = (day.reindex(list(donor)).to_numpy() == day.reindex(list(donor.values())).to_numpy())
    rep = {"races": len(races), "seed": seed,
           "races_given_their_own_values": int(sum(a == b for a, b in donor.items())),
           "races_given_values_from_the_same_day": int(same.sum())}
    return out, names, rep


# -------------------------------------------------------------------------------------------------------------- reads

def race_error(priced: pd.DataFrame, col: str = "p_model") -> pd.DataFrame:
    """One row a race: sum over its runners of p_norm x |log p - log p_norm| (the p_norm-weighted error; in a whole
    race the weights sum to one)."""
    e = priced["p_norm"] * np.abs(np.log(priced[col]) - np.log(priced["p_norm"]))
    return e.groupby(priced["market_id"]).sum().rename("werr").reset_index()


def m_read(base: pd.DataFrame, new: pd.DataFrame) -> dict:
    """M0 + block against M0 on the races both price: per-race weighted error, new minus base."""
    from au.model import _race_boot
    from us.benter import boot_p
    a, b = race_error(base), race_error(new)
    s = a.merge(b, on="market_id", suffixes=("_base", "_new"))
    s["d"] = s["werr_new"] - s["werr_base"]
    if s.empty:
        return {"races": 0, "p_one_sided": 1.0, "verdict_input": "no data found: no race priced by both"}
    lo, hi = _race_boot(s, "d", n=BOOT_N, seed=BOOT_SEED)
    return {"outcome": "error against the BSP: p_norm-weighted |log p - log p_norm| a race",
            "races": len(s), "base": round(float(s["werr_base"].mean()), 6),
            "new": round(float(s["werr_new"].mean()), 6), "diff": round(float(s["d"].mean()), 6),
            "ci90": [round(lo, 6), round(hi, 6)], "p_one_sided": round(boot_p(s, "d"), 4)}


def _benter_races(d: pd.DataFrame, cols: list[str], price_col: str) -> pd.DataFrame:
    """Races a conditional logit can use: every runner with the price and every column, settled, one winner."""
    held = d[[price_col] + cols].notna().all(axis=1) & (d[price_col] > 0)
    ok = held.groupby(d["market_id"]).transform("all")
    settled = d["won"].isin([0, 1]).groupby(d["market_id"]).transform("all")
    one = (d["won"] == 1).astype(int).groupby(d["market_id"]).transform("sum") == 1
    r = d[ok & settled & one].copy()
    r[price_col] = r[price_col] / r.groupby("market_id")[price_col].transform("sum")
    return r


def benter_read(d: pd.DataFrame, cols: list[str], folds: list[F.Fold], price_col: str = "p_norm",
                date_col: str = F.DATE_COL) -> dict:
    """Stage A log p_price, stage B log p_price + ``cols`` (linear), fitted on each fold's fit window, scored on its
    test month (us.benter.fit and winner_logloss by import). Per race d_ll = B - A."""
    from au.model import _race_boot
    from us import benter
    r = _benter_races(d, cols, price_col)
    wl = (price_col, *cols)
    per, coefs = [], {}
    for f in folds:
        tr, te = r[f.fit_mask(r[date_col])], r[f.test_mask(r[date_col])]
        if tr.empty or te.empty:
            continue
        a = benter.fit(tr, [price_col], wl)
        b = benter.fit(tr, [price_col, *cols], wl, cols)
        la = benter.winner_logloss(te, [price_col], a["coef"], wl)
        lb = benter.winner_logloss(te, [price_col, *cols], b["coef"], wl, cols)
        s = la.merge(lb, on="market_id", suffixes=("_a", "_b"))
        s["ll0"] = np.log(te.groupby("market_id").size()).reindex(s["market_id"]).to_numpy()
        s["fold"] = f.name
        per.append(s)
        coefs = {"fold": f.name, "beta": round(b["coef"][0], 4),
                 "coef": {c: round(v, 4) for c, v in zip([price_col, *cols], b["coef"])},
                 "se": {c: round(v, 4) for c, v in zip([price_col, *cols], b["se"])}}
    if not per:
        return {"races": 0, "p_one_sided": 1.0, "lr_out_of_sample": 0.0,
                "verdict_input": "no data found: no fold with races to fit and to score"}
    s = pd.concat(per, ignore_index=True)
    s["d_ll"] = s["ll_b"] - s["ll_a"]
    lo, hi = _race_boot(s, "d_ll", n=BOOT_N, seed=BOOT_SEED)
    return {"outcome": "the winner: conditional logit log loss a race beside the price", "price": price_col,
            "races": len(s), "delta_logloss_per_race": round(float(s["d_ll"].mean()), 6),
            "ci90": [round(lo, 6), round(hi, 6)], "p_one_sided": round(benter.boot_p(s, "d_ll"), 4),
            "lr_out_of_sample": round(-2.0 * float(s["d_ll"].sum()), 3),
            "delta_pseudo_r2": round(float(-s["d_ll"].sum() / s["ll0"].sum()), 6),
            "last_fold_stage_b": coefs}


# ---------------------------------------------------------------------------------------------- correction and void

def holm(pvals: dict[str, float], alpha: float = FAMILY_ALPHA) -> dict[str, dict]:
    """Holm's step-down over one family: sorted p_(1) <= ... <= p_(m), reject while p_(i) <= alpha / (m - i + 1),
    stop at the first that fails. Returns each hypothesis's p, its step's bar, the adjusted p and the decision."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out, going, run_max = {}, True, 0.0
    for i, (name, p) in enumerate(items):
        bar = alpha / (m - i)
        run_max = max(run_max, min(1.0, (m - i) * p))
        going = going and p <= bar
        out[name] = {"p": p, "bar": bar, "p_holm": round(run_max, 6), "reject": bool(going)}
    return out


def verdicts(real: dict[str, dict], placebos: dict[str, dict], alpha: float = FAMILY_ALPHA) -> dict:
    """The batch's decisions. ``real`` and ``placebos`` map a block name to its {"m": m_read, "benter": benter_read}.
    Holm over every real read; a Benter read also needs lr_out_of_sample > 0. A placebo passes a read when its p is
    at or under alpha / m (the family's first bar; for Benter with lr_out_of_sample > 0); any placebo pass voids the
    batch."""
    p = {f"{b}:{k}": float(r[k]["p_one_sided"]) for b, r in real.items() for k in ("m", "benter")}
    h = holm(p, alpha) if p else {}
    m = len(p)
    first_bar = alpha / m if m else alpha
    passes = {}
    for key, v in h.items():
        b, k = key.split(":")
        ok = v["reject"] and (k != "benter" or real[b]["benter"].get("lr_out_of_sample", 0) > 0)
        passes[key] = {**v, "pass": bool(ok)}
    placebo_pass = {}
    for b, r in placebos.items():
        for k in ("m", "benter"):
            pp = float(r[k]["p_one_sided"])
            ok = pp <= first_bar and (k != "benter" or r[k].get("lr_out_of_sample", 0) > 0)
            placebo_pass[f"{b}:{k}"] = {"p": pp, "bar": first_bar, "pass": bool(ok)}
    void = any(v["pass"] for v in placebo_pass.values())
    return {"family": {"alpha_one_sided": alpha, "hypotheses": m, "method": "Holm step-down"},
            "reads": passes, "placebos": placebo_pass, "void": void,
            "reads_passed": [] if void else sorted(k for k, v in passes.items() if v["pass"]),
            "verdict": "void: a placebo passed" if void else
            ("pass on at least one read" if any(v["pass"] for v in passes.values()) else "no read passes")}


def run_batch(d: pd.DataFrame, base_feats: list[str], blocks: dict[str, list[str]], folds: list[F.Fold],
              rounds: int, lockbox_start: str = F.LOCKBOX_START, price_col: str = "p_norm", seed: int = SHUFFLE_SEED,
              alpha: float = FAMILY_ALPHA, fitter=None) -> dict:
    """Every block and its two placebos through the folds, read both ways, then ``verdicts``. ``d`` holds M0's
    features, the blocks' columns, p_norm, won, horse and the keys; it is lockbox-guarded first. ``fitter`` (for
    tests) replaces fit_folds with the same signature."""
    guard = F.lockbox_guard(d, lockbox_start)
    fit = fitter or fit_folds
    for f in folds:
        if pd.Timestamp(f.test_to) >= pd.Timestamp(lockbox_start):
            raise F.LockboxError(f"fold {f.name} tests to {f.test_to}, on or after the lockbox start {lockbox_start}")
    base = fit(d, base_feats, folds, rounds)
    real, plac, info = {}, {}, {}
    for name, cols in blocks.items():
        if not cols or not set(cols) <= set(d.columns):
            raise ValueError(f"block {name!r}: columns missing from the table: {sorted(set(cols) - set(d.columns))}")
        if set(cols) & set(base_feats):
            raise ValueError(f"block {name!r} repeats M0's own features")
        real[name] = {"m": m_read(base, fit(d, base_feats + cols, folds, rounds)),
                      "benter": benter_read(d, cols, folds, price_col)}
        dn, ncols = noise_placebo(d, len(cols), prefix=f"pbn_{name}")
        plac[f"{name}~noise"] = {"m": m_read(base, fit(dn, base_feats + ncols, folds, rounds)),
                                 "benter": benter_read(dn, ncols, folds, price_col)}
        ds, scols, info[name] = shuffled_date_placebo(d, cols, seed, prefix=f"pbs_{name}")
        plac[f"{name}~shuffled_date"] = {"m": m_read(base, fit(ds, base_feats + scols, folds, rounds)),
                                         "benter": benter_read(ds, scols, folds, price_col)}
    return {"lockbox": guard, "folds": F.describe(folds), "blocks": {k: list(v) for k, v in blocks.items()},
            "price": price_col, "real": real, "placebos": plac, "shuffle": info,
            "decision": verdicts(real, plac, alpha)}


# -------------------------------------------------------------------------------------------------------------- power

def se_from_read(rep: dict) -> dict:
    """The se of a prior read's per-race mean delta log loss and the races it was read on. Takes a read JSON as the
    us/ml2026.py and us/form_read.py reads write it ({"read": {"ci90": [lo, hi], "score_fold": {"races": n}}}), a
    bare read ({"ci90", "score_fold"}), or {"se": s, "races": n}. The se from a 90% interval is its width over
    2 x z(0.95)."""
    from scipy.stats import norm
    r = rep.get("read", rep) if isinstance(rep.get("read", rep), dict) else rep
    if "se" in r and "races" in r:
        return {"se": float(r["se"]), "races": int(r["races"]), "from": "se as given"}
    ci, races = r.get("ci90"), (r.get("score_fold") or {}).get("races")
    if not ci or not races:
        raise ValueError("the read carries no ci90 with score_fold.races, nor se with races")
    z = float(norm.ppf(1 - (1 - CI_LEVEL) / 2))
    return {"se": (float(ci[1]) - float(ci[0])) / (2 * z), "races": int(races),
            "from": f"90% interval {ci} on {races} scored races", "delta": r.get("delta_logloss_per_race")}


def n_needed(se: float, races: int, effect: float, alpha: float = FAMILY_ALPHA, power: float = POWER,
             tests: int = 1) -> int:
    """Races needed for a one-sided test at ``alpha`` / ``tests`` (Bonferroni, Holm's first bar) to see a true
    per-race effect of ``effect`` with ``power``, the se scaling as 1 / sqrt(races) from (se, races)."""
    from scipy.stats import norm
    if se <= 0 or races <= 0 or effect == 0:
        raise ValueError("se and races must be positive and the effect not zero")
    z = float(norm.ppf(1 - alpha / max(int(tests), 1)) + norm.ppf(power))
    return int(np.ceil(races * (z * se / abs(effect)) ** 2))


def power_from_read(path: str, effect: float, alpha: float = FAMILY_ALPHA, power: float = POWER,
                    tests: int = 1) -> dict:
    src = se_from_read(json.loads(Path(path).read_text()))
    return {"read": str(path), **src, "effect_per_race": effect, "alpha_one_sided": alpha, "tests": tests,
            "power": power, "races_needed": n_needed(src["se"], src["races"], effect, alpha, power, tests)}


# ------------------------------------------------------------------------------------------------------- reproduction

def same_rows_as_walk_forward(d: pd.DataFrame, years) -> dict:
    """us/folds.yearly_folds against au.model.walk_forward's own split (d['date'].dt.year < Y to fit, == Y to test):
    True for a year when both pick the same rows."""
    out = {}
    year = d["date"].dt.year
    for f in F.yearly_folds(years):
        y = int(f.name)
        out[y] = bool((f.fit_mask(d["meeting_date"]).to_numpy() == (year < y).to_numpy()).all()
                      and (f.test_mask(d["meeting_date"]).to_numpy() == (year == y).to_numpy()).all())
    return out


def reproduction_scores(priced: pd.DataFrame, col: str = "p_model") -> dict:
    """The two figures as us/score.py computes them: the pooled MAE of log chance (us.score.gate) and the same
    weighted by p_norm, over the rows with both chances above zero."""
    from us import score
    oos = priced.rename(columns={col: score.MODEL}) if col != score.MODEL else priced
    g = score.gate(oos, expect=EXPECTED_MAE)
    r = oos[(oos[score.MODEL] > 0) & (oos["p_norm"] > 0)]
    err = np.abs(np.log(r[score.MODEL]) - np.log(r["p_norm"]))
    w = float((r["p_norm"] * err).sum() / r["p_norm"].sum())
    return {"gate": g, "mae_log_pooled": g["mae_log_pooled"], "mae_log_weighted": round(w, 6),
            "runners": g["rows_scored"], "races": int(r["market_id"].nunique()),
            "dates": [str(r["meeting_date"].min()), str(r["meeting_date"].max())]}


def reproduce(t_all: pd.DataFrame, rounds: int = REPRODUCE_ROUNDS, years=REPRODUCE_YEARS,
              last_day: str = REPRODUCE_LAST_DAY, lockbox_start: str = F.LOCKBOX_START,
              monthly: tuple[str, str] | None = None) -> dict:
    """M0 refitted the original way on the targets to ``last_day``, scored against the ledger's two figures; with
    ``monthly`` the monthly folds too, descriptive. Returns the report; rep['ok'] is the pass."""
    from au.model import walk_forward
    from us import leakcheck
    rep = {"built_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "expected": {"mae_log_pooled": EXPECTED_MAE, "mae_log_weighted": EXPECTED_MAE_W,
                        "runners": EXPECTED_RUNNERS, "last_day": last_day,
                        "source": "ledger us-bsp-model-1202 result (run 46848320847) and us-scorecard-1204 result "
                                  "(run 47327060550)"},
           "scheme": {"original": "au.model.walk_forward by year: fit before 1 Jan Y, test Y, no purge, "
                                  f"{rounds} rounds, au.model.PARAMS", "years": list(years)}}
    day = t_all["meeting_date"].astype(str).str[:10]
    t = t_all[day <= last_day]
    rep["targets"] = {"rows_in": len(t_all), "dates_in": [str(day.min()), str(day.max())],
                      "rows_after_last_day_dropped": int(len(t_all) - len(t))}
    rep["lockbox"] = F.lockbox_guard(t, lockbox_start)
    t = t[t["bsp"] > 1].copy()
    rep["targets"]["rows_with_a_bsp"] = len(t)
    d, f0, _ = leakcheck.build(t)
    years = list(range(int(years[0]), int(years[1]) + 1))
    rep["yearly_folds_same_rows_as_walk_forward"] = same_rows_as_walk_forward(d, years)
    r0 = walk_forward(d, f0, years, rounds)
    rep["original_scheme"] = reproduction_scores(r0)
    got = rep["original_scheme"]
    rep["checks"] = {"mae_log_pooled_4dp": round(got["mae_log_pooled"], 4) == round(EXPECTED_MAE, 4),
                     "mae_log_weighted_4dp": round(got["mae_log_weighted"], 4) == round(EXPECTED_MAE_W, 4),
                     "yearly_folds_match": all(rep["yearly_folds_same_rows_as_walk_forward"].values())}
    rep["runners_against_expected"] = got["runners"] - EXPECTED_RUNNERS        # reported, not a stop
    rep["ok"] = all(rep["checks"].values())
    if monthly:
        fl = F.monthly_folds(monthly[0], monthly[1], str(d["meeting_date"].min())[:10], lockbox_start=lockbox_start)
        rm = fit_folds(d, f0, fl, rounds)
        k = KEYS + ["p_model"]
        both = rm.merge(r0[k].rename(columns={"p_model": "p_yearly"}), on=KEYS, how="inner")
        rep["monthly_folds"] = {"descriptive": "additional to the pass; same features, rounds and params",
                                "folds": F.describe(fl), "monthly": reproduction_scores(rm)["gate"]["mae_log_pooled"],
                                "rows_both": len(both),
                                "on_rows_both": {"monthly": reproduction_scores(both)["mae_log_pooled"],
                                                 "yearly": reproduction_scores(both, "p_yearly")["mae_log_pooled"],
                                                 "monthly_weighted": reproduction_scores(both)["mae_log_weighted"],
                                                 "yearly_weighted":
                                                     reproduction_scores(both, "p_yearly")["mae_log_weighted"]}}
    return rep


# ---------------------------------------------------------------------------------------------------------------- CLI

def _targets(arg: str) -> pd.DataFrame:
    if arg == "s3":
        from sources.common import Store
        from us import config
        t = Store().get_parquet(config.TARGETS_KEY)
        if t is None:
            raise SystemExit(f"no data found: {config.TARGETS_KEY} is not in the store")
        return t
    return pd.read_parquet(arg)


def _batch(a) -> dict:
    """A registered batch, read once: the spec is the registration's (us.benter.registration), never the CLI's."""
    from us import benter, leakcheck
    benter.read_guard()
    if not a.read_tag:
        raise SystemExit("a batch runs only as a registered read: --read-tag")
    reg, results = benter.registration(a.read_tag, a.ledger or str(benter.LEDGER))
    if reg is None:
        raise SystemExit(f"{a.read_tag}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{a.read_tag}: the ledger already holds its result: a registered read is read once")
    spec = reg.get("spec") or {}
    need = {"blocks", "test_months", "rounds", "lockbox_start"}
    if not need <= set(spec):
        raise SystemExit(f"{a.read_tag}: the registration's spec lacks {sorted(need - set(spec))}")
    t, rep_cut = F.cut_lockbox(_targets(a.targets), spec["lockbox_start"])
    t = t[t["bsp"] > 1].copy()
    d, f0, _ = leakcheck.build(t)
    blocks = {}
    for name, src in spec["blocks"].items():
        b = _targets(src["path"]) if not src["path"].startswith("s3:") else _store_parquet(src["path"][3:])
        cols = list(src["columns"])
        d = d.merge(b[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
        blocks[name] = cols
    fl = F.folds_for(d, spec["test_months"][0], spec["test_months"][1], lockbox_start=spec["lockbox_start"])
    out = run_batch(d, f0, blocks, fl, int(spec["rounds"]), spec["lockbox_start"], spec.get("price", "p_norm"))
    out["targets"], out["tag"] = rep_cut, a.read_tag
    return out


def _store_parquet(key: str) -> pd.DataFrame:
    from sources.common import Store
    b = Store().get_parquet(key)
    if b is None:
        raise SystemExit(f"no data found: {key} is not in the store")
    return b


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reproduce", action="store_true", help="refit M0 the original way; exit 1 unless 0.7235 / 0.5671")
    mode.add_argument("--power", metavar="READ_JSON", help="races needed, from a prior read's se")
    mode.add_argument("--batch", action="store_true", help="a registered batch (needs --read-tag)")
    ap.add_argument("--targets", default="s3", help="'s3' (sources/us/bsp_targets.parquet) or a local parquet")
    ap.add_argument("--rounds", type=int, default=REPRODUCE_ROUNDS)
    ap.add_argument("--monthly", default="", help="also the monthly folds, YYYY-MM:YYYY-MM (descriptive)")
    ap.add_argument("--lockbox-start", default=F.LOCKBOX_START,
                    help=f"the first day no read may load (default {F.LOCKBOX_START}: the review's proposal, "
                         "not confirmed by the owner)")
    ap.add_argument("--effect", type=float, help="--power: the per-race effect to detect (log loss, nats)")
    ap.add_argument("--alpha", type=float, default=FAMILY_ALPHA)
    ap.add_argument("--power-level", type=float, default=POWER)
    ap.add_argument("--tests", type=int, default=1, help="--power: hypotheses in the Holm family (first bar alpha/m)")
    ap.add_argument("--read-tag", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--out", default="", help="a local folder for the JSON report")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.power:
        if a.effect is None:
            raise SystemExit("--power needs --effect")
        rep = power_from_read(a.power, a.effect, a.alpha, a.power_level, a.tests)
        code = 0
        name = "us_power.json"
    elif a.reproduce:
        monthly = tuple(a.monthly.split(":")) if a.monthly else None
        if monthly and len(monthly) != 2:
            raise SystemExit("--monthly is YYYY-MM:YYYY-MM")
        rep = reproduce(_targets(a.targets), a.rounds, lockbox_start=a.lockbox_start, monthly=monthly)
        code = 0 if rep["ok"] else 1
        name = "us_harness_reproduce.json"
    else:
        rep = _batch(a)
        code = 0
        name = "us_block_batch.json"
    text = json.dumps(rep, indent=1, default=str)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / name).write_text(text)
    print(text)
    if a.reproduce and not rep["ok"]:
        print(f"REPRODUCTION FAILED: pooled {rep['original_scheme']['mae_log_pooled']} (want {EXPECTED_MAE}), "
              f"weighted {rep['original_scheme']['mae_log_weighted']} (want {EXPECTED_MAE_W})", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())

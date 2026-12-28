"""The Benter model-plus-market test for US racing: does a candidate column say anything the Betfair SP does not?

A conditional logit of the winner within a race, fitted by maximum likelihood (au/model._fit_blend with K columns
and a gradient; au/ is imported, never edited):

    stage A   z = beta * log p_bsp                       p_bsp = (1/BSP) normalised within the race
    stage B   z = beta * log p_bsp + sum_k alpha_k * log p_k      the candidate columns (here one: p_model)

Both are fitted on fold 1 and scored on fold 2. The measure is the winners' log loss per race, stage B minus
stage A (below zero: the candidate adds to the BSP), with a 90% interval from resampling whole races
(au.model._race_boot). Every later US candidate (HRN ranks, PSR, last speed, M2, the tote) goes through this module.

Three rules are code, not convention:

  - the whitelist: only WHITELIST columns enter a fit, and a column named like an outcome is refused whatever the
    whitelist says. ``won`` is the label only and is taken from the Betfair result in sources/us/bsp_targets.parquet;
  - the join never sees a result: --join-only drops every column outside JOIN_COLUMNS when the targets are read;
  - the read is registered and read once: --read takes its folds, columns and minimum race count from the
    preregistration line in reports/research_ledger.jsonl, and stops if that line is missing or a result line with
    the same tag is already there. On GitHub Actions a read also needs a manual dispatch and a first attempt
    (read_guard), and the workflow hands it the ledger at the branch tip, so a re-run of an old commit, or a push
    of one, cannot read a second time.

The first candidate is the DRF form model's walk-forward win chance (us/benter_inputs/README.md), joined to Betfair
on the meeting date, the track (us/track_map.csv), the race number and the horse's name.

    python -m us.benter --join-only                       # S3 in; the join report as JSON, no results read
    python -m us.benter --read --tag us-benter-drf-v2     # the registered read, once
    python -m us.benter --export-inputs runner_preds_v2.csv   # rebuild us/benter_inputs/drf_form_preds_v2.csv.gz

A block (US review item 9, us/panel.py): several columns read as one candidate. BLOCKS names them; they enter the
logit as they are (dummies and within-race z scores), not as logs, and the block is judged whole: the likelihood
ratio of stage B over stage A on the fit fold and out of sample, and the delta log loss with its whole-race
bootstrap (evaluate_block). A block's registration carries a race-count trigger instead of dates: block_sample()
fixes the sample and the two halves from the joined races' dates alone, before any result is loaded, and stops a
read that is not yet due. Two blocks under one tag are each read once (spec_for_block_read).

Read-only on Betfair (no key, no login) and on S3 (nothing is written there).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
PREDS = HERE / "benter_inputs" / "drf_form_preds_v2.csv.gz"
TRACK_MAP = HERE / "track_map.csv"
LEDGER = HERE.parent / "reports" / "research_ledger.jsonl"

#: the only columns that may enter a fit (as logs of within-race chances). p_ml is HRN's printed morning line
#: (us/ml2026.py, ledger us-ml-benter-1205)
WHITELIST = ("p_bsp", "p_model", "p_ml")
#: names that are results, or stand for one, and never enter a fit or a predictions file. ``prog`` is here because
#: the DRF source carries a program number for the first three home only (us/benter_inputs/README.md)
OUTCOME_COLUMNS = frozenset({"won", "win", "winner", "pos", "position", "finish_position", "placed", "win_pay",
                             "place_pay", "show_pay", "win_payoff", "place_payoff", "win_lose", "ipmin", "ipmax",
                             "ip_vol", "prog", "program", "result", "label", "y"})
#: what a predictions file holds, and all the join reads from it
PRED_COLUMNS = ("date", "track", "race", "horse", "p_model")
#: all the join reads from the Betfair targets: no result, no in-running column
JOIN_COLUMNS = ("market_id", "selection_id", "horse", "track", "meeting_date", "race_no", "bsp")
REASONS = ("track not mapped", "meeting not on Betfair that day", "race not found",
           "more than one Betfair market for the race", "runner not found", "name disagrees", "no BSP",
           "race incomplete (another runner unmatched)")
BOOT_N, BOOT_SEED = 1000, 7                        # au.model._race_boot's own defaults, stated
#: the candidate blocks of us/panel.py: columns that enter a fit as they are (linear), beside log p_bsp
BLOCKS = {"hrn": ("hrn_r1", "hrn_r2", "hrn_r3", "hrn_r4", "hrn_score_z", "hrn_r1_lead"),
          "psr": ("psr_z", "psr_fts")}
#: Holm over the two blocks at a family level of 0.05 one-sided (a 90% interval clear of zero is 0.05 one-sided):
#: the smaller p must be at or under 0.025, the other at or under 0.05
HOLM_FIRST = 0.025
HOLM_SECOND = 0.05


# -------------------------------------------------------------------------------------------------------- the model

def check_columns(columns, whitelist=WHITELIST) -> list[str]:
    columns = list(columns)
    if not columns:
        raise ValueError("no columns to fit")
    for c in columns:
        if str(c).lower() in OUTCOME_COLUMNS:
            raise ValueError(f"column {c!r} is an outcome: it can never enter the fit")
        if c not in whitelist:
            raise ValueError(f"column {c!r} is not on the whitelist {tuple(whitelist)}")
    return columns


def design(df: pd.DataFrame, columns, whitelist=WHITELIST, linear=()) -> np.ndarray:
    """The fit's matrix: the log of each named column, or the column as it is when it is named in ``linear`` (a
    block's dummies and z scores). A column off the whitelist, or named like an outcome, is refused (ValueError)
    before any number is read."""
    columns = check_columns(columns, whitelist)
    X = np.array(df[columns], dtype=float)                   # a copy: the logged columns are written in place
    if not np.isfinite(X).all():
        raise ValueError("every fitted column must be a number on every runner")
    logged = np.array([c not in linear for c in columns])
    if (X[:, logged] <= 0).any():
        raise ValueError("every fitted column must be a chance above zero on every runner")
    X[:, logged] = np.log(X[:, logged])
    return X


def _groups(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    g = pd.factorize(df["market_id"])[0]
    return g, int(g.max()) + 1 if len(g) else 0


def _log_p(z: np.ndarray, g: np.ndarray, G: int) -> np.ndarray:
    """log softmax of z within each race."""
    zmax = np.full(G, -np.inf)
    np.maximum.at(zmax, g, z)
    e = np.exp(z - zmax[g])
    return z - zmax[g] - np.log(np.bincount(g, e, G))[g]


def fit(df: pd.DataFrame, columns, whitelist=WHITELIST, linear=()) -> dict:
    """Maximum likelihood of the winner within each race on the logs of ``columns``. ``df`` holds one row a runner:
    market_id, won (the label: 1 for the one winner of each race) and the columns. Returns the coefficients, their
    standard errors from the information matrix, and the fit's own log loss per race."""
    from scipy.optimize import minimize
    X = design(df, columns, whitelist, linear)
    g, G = _groups(df)
    won = df["won"].to_numpy() == 1
    if G == 0 or int(won.sum()) != G or (np.bincount(g[won], minlength=G) != 1).any():
        raise ValueError("every race needs exactly one winner")
    xw = X[won].sum(0)

    def nll(th):
        lp = _log_p(X @ th, g, G)
        p = np.exp(lp)
        return -lp[won].sum() / G, -(xw - (p[:, None] * X).sum(0)) / G

    x0 = np.zeros(X.shape[1])
    x0[0] = 1.0
    r = minimize(nll, x0, jac=True, method="BFGS", options={"gtol": 1e-8})
    p = np.exp(_log_p(X @ r.x, g, G))
    mean = np.stack([np.bincount(g, p * X[:, k], G) for k in range(X.shape[1])], 1)[g]
    D = X - mean
    info = (D * p[:, None]).T @ D                             # the information matrix (summed over races)
    try:
        se = np.sqrt(np.diag(np.linalg.inv(info)))
    except np.linalg.LinAlgError:
        se = np.full(X.shape[1], np.nan)
    return {"columns": list(columns), "coef": [float(v) for v in r.x], "se": [float(v) for v in se],
            "races": G, "runners": int(len(df)), "logloss": float(r.fun)}


def winner_logloss(df: pd.DataFrame, columns, coef, whitelist=WHITELIST, linear=()) -> pd.DataFrame:
    """One row a race: the winner's -log p under the fitted coefficients."""
    X = design(df, columns, whitelist, linear)
    g, G = _groups(df)
    lp = _log_p(X @ np.asarray(coef, float), g, G)
    won = df["won"].to_numpy() == 1
    return pd.DataFrame({"market_id": df["market_id"].to_numpy()[won], "ll": -lp[won]})


def prepare(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Joined runners with the Betfair result -> the races the logit can use: every runner with a BSP and a model
    chance, exactly one winner. p_bsp and p_model are normalised within the race here."""
    d = rows.copy()
    n_races = int(d["market_id"].nunique())
    ok_price = d.groupby("market_id")["bsp"].transform(lambda s: bool((s > 1).all()))
    ok_model = d.groupby("market_id")["p_model"].transform(lambda s: bool((s > 0).all()))
    winners = d.assign(w=(d["won"] == 1).astype(int)).groupby("market_id")["w"].transform("sum")
    settled = d.groupby("market_id")["won"].transform(lambda s: bool(s.isin([0, 1]).all()))
    rep = {"races_in": n_races,
           "dropped_races": {"a runner without a BSP or a model chance":
                             int(d.loc[~(ok_price & ok_model), "market_id"].nunique()),
                             "no winner in the Betfair result":
                             int(d.loc[ok_price & ok_model & ((winners == 0) | ~settled), "market_id"].nunique()),
                             "dead heat (more than one winner)":
                             int(d.loc[ok_price & ok_model & settled & (winners > 1), "market_id"].nunique())}}
    d = d[ok_price & ok_model & settled & (winners == 1)].copy()
    inv = 1.0 / d["bsp"]
    d["p_bsp"] = inv / inv.groupby(d["market_id"]).transform("sum")
    d["p_model"] = d["p_model"] / d.groupby("market_id")["p_model"].transform("sum")
    rep["races_out"] = int(d["market_id"].nunique())
    rep["runners_out"] = int(len(d))
    rep["races_in_minus_out_equals_dropped"] = n_races - rep["races_out"] == sum(rep["dropped_races"].values())
    return d, rep


def evaluate(d: pd.DataFrame, spec: dict) -> dict:
    """Fit on the registered fit fold, score on the registered score fold. ``d`` is prepare()'s table with a
    ``date`` column; ``spec`` is the registration's: fit and score date ranges, columns, min_score_races."""
    from au.model import _race_boot                          # import only: the 90% whole-race bootstrap
    cols = check_columns(spec["columns"])
    if cols[0] != "p_bsp" or len(cols) < 2:
        raise ValueError("the columns are p_bsp first, then the candidates")
    f1 = d[(d["date"] >= spec["fit"][0]) & (d["date"] <= spec["fit"][1])]
    f2 = d[(d["date"] >= spec["score"][0]) & (d["date"] <= spec["score"][1])]
    out = {"fit_fold": {"dates": spec["fit"], "races": int(f1["market_id"].nunique()), "runners": int(len(f1))},
           "score_fold": {"dates": spec["score"], "races": int(f2["market_id"].nunique()), "runners": int(len(f2))},
           "min_score_races": int(spec["min_score_races"])}
    if f1.empty or f2.empty:
        out["verdict"] = "no data found: a fold is empty"
        return out
    a = fit(f1, cols[:1])
    b = fit(f1, cols)
    la = winner_logloss(f2, cols[:1], a["coef"])
    lb = winner_logloss(f2, cols, b["coef"])
    s = la.merge(lb, on="market_id", suffixes=("_a", "_b"))
    s["d_ll"] = s["ll_b"] - s["ll_a"]
    lo, hi = _race_boot(s, "d_ll", n=BOOT_N, seed=BOOT_SEED)
    won = f2["won"] == 1
    out["stage_a"] = {"beta": round(a["coef"][0], 4), "se": round(a["se"][0], 4),
                      "fit_logloss": round(a["logloss"], 5), "score_logloss": round(float(s["ll_a"].mean()), 5)}
    out["stage_b"] = {"coef": {c: round(v, 4) for c, v in zip(cols, b["coef"])},
                      "se": {c: round(v, 4) for c, v in zip(cols, b["se"])},
                      "fit_logloss": round(b["logloss"], 5), "score_logloss": round(float(s["ll_b"].mean()), 5)}
    out["delta_logloss_per_race"] = round(float(s["d_ll"].mean()), 6)
    out["ci90"] = [round(lo, 6), round(hi, 6)]
    out["bootstrap"] = {"n": BOOT_N, "seed": BOOT_SEED, "unit": "whole races"}
    cand = f2[cols[1]] / f2.groupby("market_id")[cols[1]].transform("sum")   # the first candidate as a chance of its own
    out["descriptive"] = {"score_logloss_bsp_as_is": round(float(-np.log(f2.loc[won, "p_bsp"]).mean()), 5),
                          "score_logloss_model_alone": round(float(-np.log(cand[won]).mean()), 5),
                          "score_logloss_uniform":
                              round(float(np.log(f2.groupby("market_id")["bsp"].transform("size")[won]).mean()), 5)}
    cand_positive = all(v > 0 for v in b["coef"][1:])
    if out["score_fold"]["races"] < out["min_score_races"]:
        out["verdict"] = "underpowered"
    elif hi < 0 and cand_positive:
        out["verdict"] = "pass"
    else:
        out["verdict"] = "fail"
    return out


# -------------------------------------------------------------------------------------------------------- the blocks

def block_columns(block: str) -> list[str]:
    if block not in BLOCKS:
        raise ValueError(f"block {block!r} is not one of {sorted(BLOCKS)}")
    return ["p_bsp", *BLOCKS[block]]


def block_sample(races: pd.DataFrame, spec: dict) -> dict:
    """The registered sample of a block read, from the joined races' dates alone (``races``: one row a race, with
    market_id and date; no result is needed or read). The sample is every joined race from spec['from'] up to and
    including the first date on which their running count reaches spec['trigger_races']; later dates are not used.
    The fit fold is the earliest dates holding at least half of those races, the score fold the rest. 'due' is False
    until the count is reached, or when a fold would be empty."""
    r = races.drop_duplicates("market_id")
    r = r[r["date"].astype(str) >= str(spec["from"])]
    per = r.groupby(r["date"].astype(str)).size().sort_index()
    cum = per.cumsum()
    need = int(spec["trigger_races"])
    out = {"from": str(spec["from"]), "trigger_races": need, "joined_races": int(per.sum()),
           "dates_held": [per.index.min(), per.index.max()] if len(per) else None, "due": False}
    if not len(per) or int(cum.iloc[-1]) < need:
        return out
    last = cum.index[int(np.argmax(cum.to_numpy() >= need))]
    per, cum = per[:last], cum[:last]
    split = cum.index[int(np.argmax(cum.to_numpy() * 2 >= int(cum.iloc[-1])))]
    out.update(sample_races=int(cum.iloc[-1]), fit=[per.index[0], split],
               score=[per.index[per.index > split].min() if (per.index > split).any() else None, last],
               fit_races=int(cum[split]), score_races=int(cum.iloc[-1] - cum[split]))
    out["due"] = out["score"][0] is not None
    return out


def prepare_block(rows: pd.DataFrame, columns) -> tuple[pd.DataFrame, dict]:
    """Panel rows with the Betfair result joined -> the races a block's logit can use. A runner without a BSP is a
    non-runner and is dropped (counted); a race is kept when every runner left has every block column, the result
    is settled and there is exactly one winner. p_bsp is normalised within the race over the runners left."""
    cols = [c for c in columns if c != "p_bsp"]
    d = rows.copy()
    n_races = int(d["market_id"].nunique())
    priced = d["bsp"] > 1
    rep = {"races_in": n_races, "runners_in": int(len(d)), "runners_without_a_bsp_dropped": int((~priced).sum())}
    gone = n_races - int(d.loc[priced, "market_id"].nunique())
    d = d[priced].copy()
    held = d[cols].notna().all(axis=1).groupby(d["market_id"]).transform("all")
    settled = d["won"].isin([0, 1]).groupby(d["market_id"]).transform("all")
    winners = (d["won"] == 1).astype(int).groupby(d["market_id"]).transform("sum")
    rep["dropped_races"] = {"no runner with a BSP": gone,
                            "a runner without the block's columns": int(d.loc[~held, "market_id"].nunique()),
                            "no winner in the Betfair result":
                                int(d.loc[held & ((winners == 0) | ~settled), "market_id"].nunique()),
                            "dead heat (more than one winner)":
                                int(d.loc[held & settled & (winners > 1), "market_id"].nunique())}
    d = d[held & settled & (winners == 1)].copy()
    inv = 1.0 / d["bsp"]
    d["p_bsp"] = inv / inv.groupby(d["market_id"]).transform("sum")
    rep["races_out"] = int(d["market_id"].nunique())
    rep["runners_out"] = int(len(d))
    rep["races_in_minus_out_equals_dropped"] = n_races - rep["races_out"] == sum(rep["dropped_races"].values())
    return d, rep


def boot_p(s: pd.DataFrame, col: str = "d_ll", n: int = BOOT_N, seed: int = BOOT_SEED) -> float:
    """The share of whole-race resample means at or above zero: the one-sided p that the block does not help. The
    draws are au.model._race_boot's (the same generator, seed and order), so p under 0.05 is its 90% interval
    lying below zero."""
    v = s.groupby("market_id")[col].sum().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    return float((v[idx].mean(1) >= 0).mean())


def evaluate_block(d: pd.DataFrame, block: str, sample: dict) -> dict:
    """Fit stage A (log p_bsp) and stage B (log p_bsp + the block) on the fit fold, score both on the score fold.
    ``d`` is prepare_block()'s table with ``date``; ``sample`` is block_sample()'s. Pass needs both: the 90%
    whole-race bootstrap interval of the delta log loss below zero, and the out-of-sample likelihood ratio above
    zero. Holm over the two blocks is applied to the bootstrap p."""
    from scipy.stats import chi2

    from au.model import _race_boot                          # import only: the 90% whole-race bootstrap
    cols = block_columns(block)
    lin = BLOCKS[block]
    wl = tuple(cols)
    date = d["date"].astype(str)
    f1 = d[(date >= sample["fit"][0]) & (date <= sample["fit"][1])]
    f2 = d[(date >= sample["score"][0]) & (date <= sample["score"][1])]
    out = {"block": block, "columns": cols,
           "fit_fold": {"dates": sample["fit"], "races": int(f1["market_id"].nunique()), "runners": int(len(f1))},
           "score_fold": {"dates": sample["score"], "races": int(f2["market_id"].nunique()), "runners": int(len(f2))}}
    if f1.empty or f2.empty:
        out["verdict"] = "no data found: a fold is empty"
        return out
    a = fit(f1, cols[:1], wl)
    b = fit(f1, cols, wl, lin)
    la = winner_logloss(f2, cols[:1], a["coef"], wl)
    lb = winner_logloss(f2, cols, b["coef"], wl, lin)
    s = la.merge(lb, on="market_id", suffixes=("_a", "_b"))
    s["d_ll"] = s["ll_b"] - s["ll_a"]
    lo, hi = _race_boot(s, "d_ll", n=BOOT_N, seed=BOOT_SEED)
    p = boot_p(s)
    k = len(lin)
    lr_fit = 2.0 * a["races"] * (a["logloss"] - b["logloss"])
    lr_oos = -2.0 * float(s["d_ll"].sum())
    out["stage_a"] = {"beta": round(a["coef"][0], 4), "se": round(a["se"][0], 4),
                      "fit_logloss": round(a["logloss"], 5), "score_logloss": round(float(s["ll_a"].mean()), 5)}
    out["stage_b"] = {"coef": {c: round(v, 4) for c, v in zip(cols, b["coef"])},
                      "se": {c: round(v, 4) for c, v in zip(cols, b["se"])},
                      "fit_logloss": round(b["logloss"], 5), "score_logloss": round(float(s["ll_b"].mean()), 5)}
    out["likelihood_ratio"] = {"fit_fold": round(lr_fit, 3), "df": k,
                               "fit_fold_chi2_p": round(float(chi2.sf(max(lr_fit, 0.0), k)), 5),
                               "out_of_sample": round(lr_oos, 3)}
    out["delta_logloss_per_race"] = round(float(s["d_ll"].mean()), 6)
    out["ci90"] = [round(lo, 6), round(hi, 6)]
    out["bootstrap"] = {"n": BOOT_N, "seed": BOOT_SEED, "unit": "whole races", "p_one_sided": round(p, 4)}
    if hi < 0 and lr_oos > 0 and p <= HOLM_FIRST:
        out["verdict"] = "pass"
    elif hi < 0 and lr_oos > 0:
        out["verdict"] = "pass only if the other block's p is at or under 0.025 (Holm)"
    else:
        out["verdict"] = "fail"
    return out


# --------------------------------------------------------------------------------------------------------- the join

def name_key(x) -> str:
    """us.backtest_picks.name_key after dropping a country suffix: 'Mr Percy (IRE)' -> 'mrpercy'."""
    from us.backtest_picks import name_key as key
    return key(re.sub(r"\s*\([A-Za-z]{2,3}\)\s*$", "", str(x or "")))


def load_preds(path=PREDS) -> pd.DataFrame:
    """A predictions file: exactly PRED_COLUMNS. A file that carries anything else is refused, so a result column
    cannot ride in beside the model's chance."""
    head = pd.read_csv(path, nrows=0)
    extra = [c for c in head.columns if c not in PRED_COLUMNS]
    if extra:
        raise ValueError(f"{path}: columns {extra} are not allowed in a predictions file {PRED_COLUMNS}")
    missing = [c for c in PRED_COLUMNS if c not in head.columns]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    p = pd.read_csv(path, dtype={"date": str, "track": str, "horse": str}, keep_default_na=False)
    p["race"] = p["race"].astype(int)
    p["p_model"] = p["p_model"].astype(float)
    return p


def load_track_map(path=TRACK_MAP) -> dict[str, list[str]]:
    """DRF track code -> Betfair's track names (sources/us/bsp_targets.parquet 'track'). A code with no Betfair name
    is not mapped: Betfair did not list it in the window, or we have not found it."""
    m = pd.read_csv(path, dtype=str, keep_default_na=False, comment="#")
    out: dict[str, list[str]] = {}
    for r in m.itertuples(index=False):
        if r.betfair_track.strip() and r.drf_code.strip():      # a row without a DRF code is a Power Picks track
            out.setdefault(r.drf_code.strip(), []).append(r.betfair_track.strip())
    return out


def join_columns(targets: pd.DataFrame) -> pd.DataFrame:
    """The targets with every column outside JOIN_COLUMNS dropped: the join cannot read a result."""
    return targets[list(JOIN_COLUMNS)].copy()


def _match_names(dk: list[str], bk: list[str]) -> tuple[dict[int, int], list[int], list[int], list[int]]:
    """DRF name keys against one race's Betfair name keys: exact first, then a one-to-one prefix (8+ letters, as
    us.backtest_picks). Returns {drf index: betfair index}, the drf indexes matched by prefix, and what is left on
    each side."""
    pairs: dict[int, int] = {}
    prefix: list[int] = []
    b_free = set(range(len(bk)))
    for i, a in enumerate(dk):
        hit = [j for j in b_free if bk[j] == a and a]
        if len(hit) == 1:
            pairs[i] = hit[0]
            b_free.discard(hit[0])
    for i, a in enumerate(dk):
        if i in pairs or len(a) < 8:
            continue
        hit = [j for j in b_free if len(bk[j]) >= 8 and (bk[j].startswith(a) or a.startswith(bk[j]))]
        if len(hit) == 1:
            pairs[i] = hit[0]
            prefix.append(i)
            b_free.discard(hit[0])
    return pairs, prefix, [i for i in range(len(dk)) if i not in pairs], sorted(b_free)


def join(preds: pd.DataFrame, targets: pd.DataFrame, track_map: dict[str, list[str]]) -> tuple[pd.DataFrame, dict]:
    """Predictions joined to Betfair runners on meeting date, track, race number and name. Only whole races are
    kept: every DRF starter found, and every Betfair runner with a BSP given a model chance. No result is read."""
    t = join_columns(targets)
    lo, hi = preds["date"].min(), preds["date"].max()
    t["meeting_date"] = t["meeting_date"].astype(str)
    t = t[(t["meeting_date"] >= lo) & (t["meeting_date"] <= hi)].copy()
    t["track_l"] = t["track"].astype(str).str.strip().str.lower()
    t["race_no"] = pd.to_numeric(t["race_no"], errors="coerce")
    t["nk"] = t["horse"].map(name_key)
    p = preds.copy()
    p["nk"] = p["horse"].map(name_key)
    by_meeting = {k: g for k, g in t.groupby(["meeting_date", "track_l"])}
    reason = pd.Series("", index=p.index, dtype=object)
    out, disagree, by_prefix = [], [], []
    bf_unmatched = 0
    for (d, code, race), g in p.groupby(["date", "track", "race"], sort=True):
        names = [n.lower() for n in track_map.get(code, [])]
        if not names:
            reason[g.index] = "track not mapped"
            continue
        meet = [by_meeting[(d, n)] for n in names if (d, n) in by_meeting]
        if not meet:
            reason[g.index] = "meeting not on Betfair that day"
            continue
        m = pd.concat(meet)
        r = m[m["race_no"] == race]
        if r.empty:
            reason[g.index] = "race not found"
            continue
        if r["market_id"].nunique() > 1:
            reason[g.index] = "more than one Betfair market for the race"
            continue
        priced = r[r["bsp"] > 1]
        other = r[~(r["bsp"] > 1)]
        pairs, pre, d_left, b_left = _match_names(g["nk"].tolist(), priced["nk"].tolist())
        bf_unmatched += len(b_left)
        for i in pre:
            by_prefix.append({"date": d, "track": code, "race": int(race), "drf": g["horse"].iloc[i],
                              "betfair": priced["horse"].iloc[pairs[i]]})
        whole = not d_left and not b_left
        for i, j in pairs.items():
            if whole:
                b = priced.iloc[j]
                out.append({"date": d, "track": code, "race": int(race), "horse": g["horse"].iloc[i],
                            "bf_track": b["track"], "bf_horse": b["horse"], "market_id": b["market_id"],
                            "selection_id": b["selection_id"], "bsp": float(b["bsp"]),
                            "p_model": float(g["p_model"].iloc[i])})
            else:
                reason[g.index[i]] = "race incomplete (another runner unmatched)"
        no_bsp = set(other["nk"])
        for i in d_left:
            if g["nk"].iloc[i] in no_bsp:
                reason[g.index[i]] = "no BSP"
            elif len(d_left) == 1 and len(b_left) == 1:
                reason[g.index[i]] = "name disagrees"
                disagree.append({"date": d, "track": code, "race": int(race), "drf": g["horse"].iloc[i],
                                 "betfair": priced["horse"].iloc[b_left[0]]})
            else:
                reason[g.index[i]] = "runner not found"
    j = pd.DataFrame(out, columns=["date", "track", "race", "horse", "bf_track", "bf_horse", "market_id",
                                   "selection_id", "bsp", "p_model"])
    p["reason"] = reason
    p["rk"] = p["date"] + "|" + p["track"] + "|" + p["race"].astype(str)
    rep: dict = {"preds_dates": [lo, hi], "rows_in": int(len(p)), "races_in": int(p["rk"].nunique()),
                 "rows_joined": int(len(j)), "races_joined": int(j["market_id"].nunique()) if len(j) else 0}
    rep["rows_dropped"] = {k: int((p["reason"] == k).sum()) for k in REASONS}
    rep["races_touched_by_reason"] = {k: int(p.loc[p["reason"] == k, "rk"].nunique()) for k in REASONS}
    rep["rows_in_minus_joined_equals_dropped"] = rep["rows_in"] - rep["rows_joined"] == sum(rep["rows_dropped"].values())
    rep["duplicate_joined_runners"] = int(j.duplicated(["market_id", "selection_id"]).sum())
    rep["betfair_runners_with_bsp_left_without_a_prediction"] = int(bf_unmatched)
    full = set(j["date"] + "|" + j["track"] + "|" + j["race"].astype(str))
    p["whole"] = p["rk"].isin(full)
    found = ~p["reason"].isin(REASONS[:4])
    rows = []
    for code, g in p.groupby("track"):
        rows.append({"drf_code": code, "betfair_track": "; ".join(track_map.get(code, [])) or None,
                     "races": int(g["rk"].nunique()), "runners": int(len(g)),
                     "races_on_betfair": int(g.loc[found.loc[g.index], "rk"].nunique()),
                     "races_joined_whole": int(g.loc[g["whole"], "rk"].nunique()),
                     "runners_joined": int(g["whole"].sum()),
                     "race_join_rate": round(float(g.loc[g["whole"], "rk"].nunique() / g["rk"].nunique()), 4)})
    rep["by_track"] = sorted(rows, key=lambda r: -r["races"])
    rep["race_join_rate"] = round(rep["races_joined"] / max(rep["races_in"], 1), 4)
    mapped = {n.lower() for v in track_map.values() for n in v}
    seen = t.groupby("track").agg(markets=("market_id", "nunique"), days=("meeting_date", "nunique"),
                                  runners=("selection_id", "size")).reset_index()
    rep["betfair_tracks_in_range"] = [{"track": r.track, "markets": int(r.markets), "days": int(r.days),
                                       "runners": int(r.runners), "mapped": r.track.strip().lower() in mapped}
                                      for r in seen.sort_values("markets", ascending=False).itertuples(index=False)]
    rep["names_matched_by_prefix"] = len(by_prefix)
    rep["prefix_match_examples"] = by_prefix[:100]
    rep["name_disagrees_examples"] = disagree[:300]
    rep["track_suggestions"] = suggest_tracks(p, t)
    return j, rep


def suggest_tracks(p: pd.DataFrame, t: pd.DataFrame, top: int = 3) -> dict:
    """For each DRF code, the Betfair tracks sharing the most runner names on the same date (and how many names a
    day either side: a check that the two dates mean the same day). Evidence for the map; no result is read."""
    a = p[["date", "track", "nk"]].rename(columns={"track": "drf_code"})
    b = t[["meeting_date", "track", "nk"]].rename(columns={"track": "betfair_track"}).drop_duplicates()
    out: dict = {}
    for off in (0, -1, 1):
        day = (pd.to_datetime(a["date"]) + pd.Timedelta(days=off)).dt.strftime("%Y-%m-%d")
        h = a.assign(meeting_date=day).merge(b, on=["meeting_date", "nk"])
        c = h.groupby(["drf_code", "betfair_track"]).size().rename("names").reset_index()
        if off == 0:
            n = a.groupby("drf_code").size()
            for code, g in c.sort_values("names", ascending=False).groupby("drf_code"):
                out[code] = {"runners": int(n[code]),
                             "same_day": [{"betfair_track": r.betfair_track, "names": int(r.names)}
                                          for r in g.head(top).itertuples(index=False)]}
            for code in n.index:
                out.setdefault(code, {"runners": int(n[code]), "same_day": []})
        else:
            tot = c.groupby("drf_code")["names"].sum()
            for code in out:
                out[code][f"names_day_{off:+d}"] = int(tot.get(code, 0))
    return out


# -------------------------------------------------------------------------------------------------------- the ledger

def registration(tag: str, ledger=LEDGER) -> tuple[dict | None, list[dict]]:
    """The tag's preregistration line and its result lines."""
    reg, results = None, []
    for raw in Path(ledger).read_text().splitlines():
        if tag not in raw:
            continue
        d = json.loads(raw)
        if d.get("tag") != tag:
            continue
        if d.get("kind") == "preregistration":
            reg = d
        elif d.get("kind") == "result":
            results.append(d)
    return reg, results


def spec_for_read(tag: str, ledger=LEDGER) -> dict:
    """The registered spec, or SystemExit: no registration, no spec in it, or the read already has its result."""
    reg, results = registration(tag, ledger)
    if reg is None:
        raise SystemExit(f"{tag}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{tag}: the ledger already holds its result: a registered read is read once")
    spec = reg.get("spec")
    if not isinstance(spec, dict) or not {"fit", "score", "columns", "min_score_races"} <= set(spec):
        raise SystemExit(f"{tag}: the registration carries no spec (fit, score, columns, min_score_races)")
    return spec


def spec_for_block_read(tag: str, block: str, ledger=LEDGER) -> dict:
    """One block's registered spec, or SystemExit: no registration, no such block in it, or this block already has
    its result line (a result line of the tag carrying the same "block"). The other block's result does not stop
    this one: each block is read once."""
    reg, results = registration(tag, ledger)
    if reg is None:
        raise SystemExit(f"{tag}: not registered in the ledger: no read before the registration")
    if any(r.get("block") == block or not r.get("block") for r in results):
        raise SystemExit(f"{tag}: the ledger already holds the result of block {block!r}: a registered read is read once")
    spec = ((reg.get("spec") or {}).get("blocks") or {}).get(block)
    if not isinstance(spec, dict) or not {"from", "trigger_races", "columns"} <= set(spec):
        raise SystemExit(f"{tag}: the registration carries no spec for block {block!r} (from, trigger_races, columns)")
    if list(spec["columns"]) != block_columns(block):
        raise SystemExit(f"{tag}: block {block!r} is registered with columns {spec['columns']}, the code holds "
                         f"{block_columns(block)}")
    return spec


def read_guard(env=None) -> None:
    """On GitHub Actions a read runs only from a manual dispatch, first attempt: never from a push (a committed
    switch stays in history, and a push of that commit would read again) and never from "Re-run jobs" (which
    checks out the old commit, whose ledger has no result line yet). Off Actions this does nothing."""
    env = os.environ if env is None else env
    if env.get("GITHUB_ACTIONS") != "true":
        return
    event, attempt = env.get("GITHUB_EVENT_NAME", ""), env.get("GITHUB_RUN_ATTEMPT", "")
    if event != "workflow_dispatch":
        raise SystemExit(f"a registered read runs only from workflow_dispatch, not from '{event}'")
    if attempt != "1":
        raise SystemExit(f"a registered read is not re-run: this is attempt '{attempt}' of the run")


# ------------------------------------------------------------------------------------------------------------ the CLI

def export_inputs(src: str, dst=PREDS) -> dict:
    """The source predictions with only PRED_COLUMNS read, sorted (the source's row order is dropped), gzipped
    with no timestamp so a rerun writes the same bytes."""
    p = pd.read_csv(src, usecols=list(PRED_COLUMNS), dtype={"date": str, "track": str, "horse": str},
                    keep_default_na=False)
    p = p.sort_values(["date", "track", "race", "horse"]).reset_index(drop=True)
    buf = io.StringIO()
    p.to_csv(buf, index=False, lineterminator="\n")
    Path(dst).write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    return {"rows": int(len(p)), "races": int(p.groupby(["date", "track", "race"]).ngroups),
            "dates": [p["date"].min(), p["date"].max()], "tracks": int(p["track"].nunique()),
            "duplicates": int(p.duplicated(["date", "track", "race", "horse"]).sum()),
            "nulls": {c: int((p[c].astype(str) == "").sum()) for c in PRED_COLUMNS}}


def _targets(arg: str) -> pd.DataFrame:
    from us import config
    if arg == "s3":
        from sources.common import Store
        t = Store().get_parquet(config.TARGETS_KEY)
        if t is None:
            raise SystemExit("no data found: sources/us/bsp_targets.parquet is not in the store")
        return t
    return pd.read_parquet(arg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--join-only", action="store_true", help="the join report; no result is read or printed")
    mode.add_argument("--read", action="store_true", help="the registered read (needs --tag)")
    mode.add_argument("--export-inputs", metavar="CSV", help="rebuild the predictions file from its source")
    ap.add_argument("--tag", help="the ledger tag of the registered read")
    ap.add_argument("--targets", default="s3", help="'s3' (sources/us/bsp_targets.parquet) or a local parquet")
    ap.add_argument("--preds", default=str(PREDS))
    ap.add_argument("--track-map", default=str(TRACK_MAP))
    ap.add_argument("--ledger", default=str(LEDGER))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.export_inputs:
        print(json.dumps(export_inputs(args.export_inputs, args.preds), indent=1))
        return 0
    spec = None
    if args.read:
        if not args.tag:
            raise SystemExit("--read needs --tag")
        read_guard()
        spec = spec_for_read(args.tag, args.ledger)          # before anything is loaded
    preds = load_preds(args.preds)
    tmap = load_track_map(args.track_map)
    full = _targets(args.targets)
    rep = {"built_at": now, "mode": "read" if args.read else "join-only",
           "targets_rows": int(len(full)),
           "targets_dates": [str(full["meeting_date"].min()), str(full["meeting_date"].max())]}
    j, rep["join"] = join(preds, full, tmap)
    in_fold = lambda r: int(j.loc[(j["date"] >= r[0]) & (j["date"] <= r[1]), "market_id"].nunique())   # noqa: E731
    if not args.read:
        reg, _ = registration(args.tag, args.ledger) if args.tag else (None, [])
        sp = (reg or {}).get("spec") or {"fit": ["2026-07-15", "2026-08-14"], "score": ["2026-08-15", "2026-09-14"]}
        rep["join"]["races_joined_by_fold"] = {"fit": in_fold(sp["fit"]), "score": in_fold(sp["score"])}
        print(json.dumps(rep, indent=1, default=str))
        return 0
    res = full[["market_id", "selection_id", "won"]].drop_duplicates(["market_id", "selection_id"])
    rows = j.merge(res, on=["market_id", "selection_id"], how="left")      # the label: Betfair's own result
    d, rep["prepare"] = prepare(rows)
    rep["tag"], rep["spec"] = args.tag, spec
    rep["read"] = evaluate(d, spec)
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

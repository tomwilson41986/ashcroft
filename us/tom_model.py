"""The Tom US Model: market-blind GBM members on M0 plus the feature blocks, an ensemble, calibration and a Benter
stage beside the market; and the third model, p_combo, which adds HRN and Cramer (us/hrn_cramer_model.py) to it.

The owner, 8 Dec 2026: "Like my UK and Ireland Ashcroft Model... Full set of blocks and ensemble models for the US?
We want a full automated quantitative betting model for US Racing." 9 Dec 2026: "Lets have a HRN + Cramer Model.
Then compare with a 'Tom US Model' using all of our historic data and our Ashcroft Modelling techniques." and "Add a
third model - HRN, Cramer + Ashcroft". Batch 3 of reports/us_model_review_1207.md (section 4: models, the Benter
stage, calibration). Registered as us-tom-model-1209 in reports/research_ledger.jsonl; the comparison with the HRN +
Cramer model is us/compare_hrn_cramer_tom.py (us-compare-hc-tom-1209).

THE STAGES, each fitted walk-forward (folds of FOLD_MONTHS months, us/folds.py's purge and lockbox):

  (a) members, market-blind, on M0's features (us.leakcheck.build, au/features.py) plus the chosen blocks' columns
      (us/feature_cache.py). Each is fitted on every row dated before its fold (less the 1-day purge):
        lgb_logit  LightGBM on the logit of the normalised BSP chance, au.model.PARAMS: M0's recipe
                   (us/block_batch.fit_folds by import);
        lgb_xent   LightGBM on the UK BFSP model's within-race cross-entropy against the BSP book
                   (model.bfsp_model.race_xent_objective and RaceIndex by import; DEFAULT_PARAMS as served);
        lgb_win    LightGBM binary on the winner, the UK fundamental model's parameters
                   (model.probability_model.FundamentalModel.DEFAULT_PARAMS); market-blind, judged on winners.
      XGBoost is not in requirements.txt (pinned, the owner's 21 Nov 2026 rule), so no XGBoost member is fitted.
  (b) the ensemble: a log-linear pool p_ens ~ prod_m p_m ^ w_m within the race, w on the simplex, w fitted on the
      out-of-sample prices of EARLIER folds only (minimising the race cross-entropy against the BSP chance, the
      forecast's own target). The first fold has no earlier fold: equal weights, and it is a warm-up fold, not scored.
  (c) calibration: the UK isotonic calibrator (model.calibration.IsotonicCalibrator) fitted on earlier folds' p_ens
      against the winner, then renormalised within the race (the review: "fitted on outcomes or per race, never
      stretched to match BSP"). This gives p_tom_blind.
  (d) the Benter stage: a conditional logit of the winner on log p_tom_blind and log p_market (us.benter.fit by
      import), fitted on earlier folds. This gives p_tom. In research the market is the BSP. For a forward day the
      market is a pre-off price the caller passes; MORNINGWAP is refused (ledger us-morningwap-check-1202: it comes
      from the next day's file, so it is not a price anyone could take before the off).

  p_combo (the third model): a within-race conditional logit on log p_tom_blind and log p_hc, ridge-penalised
  towards p_tom_blind alone (coefficients 1 and 0) because the window with both inputs is short; p_combo_mkt is the
  same plus log p_market (penalised towards the market alone). Fitted only on dates where both inputs exist, from
  us.panel.FORWARD_FROM to FREEZE_LAST_DAY. A race without HRN, or without a Cramer file, falls back to p_tom_blind
  (p_tom for p_combo_mkt) and is flagged combo_fallback.

THE FROZEN FIT. Every member, the ensemble weights, the calibrator, the Benter stage and the combo stage are refitted
once on every row dated up to and including FREEZE_LAST_DAY (2026-12-07); the lockbox guard refuses any row dated
2026-12-08 or later in a fit (us.folds.lockbox_guard). ``predict(day)`` prices a forward day from the frozen fit,
reading the day's PRE-OFF starter columns only (every post_off column of the day is blanked before any feature is
built; later days are never read; block sources are cut to rows dated before the day).

THE BLOCKS. Config: the blocks that pass us-blocks-batch2-1208 (its result line in the ledger). Until that read has
run, every block built in the export (us/blocks/batch12_1208/manifest.json), and the report says so.

A pass is a better forecast; a betting rule still needs us/gate.py's deflated Sharpe with every US trial counted.

    python -m us.tom_model --read-tag us-tom-model-1209 --starters s3 --store-prefix us/tom_model/1209 --out out/
    python -m us.tom_model --starters local.parquet --blocks none --test-from 2016-01 --out out/     # a local run

Nothing here reaches Betfair.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from us import folds as F

log = logging.getLogger(__name__)

KEYS = ["market_id", "selection_id"]
TAG = "us-tom-model-1209"
COMPARE_TAG = "us-compare-hc-tom-1209"
BATCH_TAG = "us-blocks-batch2-1208"
EXPORT_PREFIX = "us/blocks/batch12_1208"
STORE_PREFIX = "us/tom_model/1209"
#: the last day any fit may read; the lockbox starts the day after (us/folds.py LOCKBOX_START)
FREEZE_LAST_DAY = "2026-12-07"
LOCKBOX_START = F.LOCKBOX_START
#: the first forward day priced for the comparison (us-compare-hc-tom-1209)
FORWARD_FROM = "2026-12-09"
MEMBERS = ("lgb_logit", "lgb_xent", "lgb_win")
#: a market a Benter stage may stand beside. MORNINGWAP is void as a pre-off price (us-morningwap-check-1202)
MARKETS = ("bsp",)
VOID_MARKETS = {"morningwap": "ledger us-morningwap-check-1202: MORNINGWAP comes from the next day's file and is not "
                              "a pre-off price"}
#: the smallest earlier sample a calibrator or a Benter stage is fitted on; below it the stage is the identity / void
MIN_STAGE_RACES = 200
#: the combo stage's ridge: penalty RIDGE x ||theta - prior||^2 / races added to the mean log loss a race
COMBO_RIDGE = 50.0
P_FLOOR = 1e-6


@dataclass
class TomConfig:
    """What decides a fit. Recorded in every report and in the frozen model."""
    test_from: str = "2024-01"              # the first test month (YYYY-MM); its fold is the warm-up fold
    test_to: str = FREEZE_LAST_DAY[:7]      # the last test month; cut the day before the lockbox
    fold_months: int = 6
    warmup_folds: int = 1
    rounds: dict = field(default_factory=lambda: {"lgb_logit": 400, "lgb_xent": 400, "lgb_win": 400})
    members: tuple = MEMBERS
    market: str = "bsp"
    lockbox_start: str = LOCKBOX_START
    freeze_last_day: str = FREEZE_LAST_DAY
    params_override: dict = field(default_factory=dict)     # tests only: small data needs small leaves

    def check(self) -> None:
        if self.market in VOID_MARKETS:
            raise ValueError(f"market {self.market!r} refused: {VOID_MARKETS[self.market]}")
        if self.market not in MARKETS:
            raise ValueError(f"market {self.market!r} is not one of {MARKETS}")
        bad = set(self.members) - set(MEMBERS)
        if bad or not self.members:
            raise ValueError(f"members {sorted(bad)} are not in {MEMBERS}")
        if self.freeze_last_day >= self.lockbox_start:
            raise F.LockboxError(f"the frozen fit ends {self.freeze_last_day}, on or after the lockbox start "
                                 f"{self.lockbox_start}")


# ------------------------------------------------------------------------------------------------------- the blocks

def choose_blocks(ledger: str | Path | None = None, built: list[str] | None = None) -> dict:
    """The block list: the blocks with a passing read in us-blocks-batch2-1208's result line; before that line
    exists, every block ``built`` (the export's manifest), said so. A void batch, or one with no pass, gives none."""
    from us import benter
    _, results = benter.registration(BATCH_TAG, ledger or benter.LEDGER)
    built = list(built or [])
    if not results:
        return {"blocks": built, "rule": f"fallback: {BATCH_TAG} has not been read, so every built block is used",
                "source": "the export manifest"}
    res = results[-1].get("result") or {}
    dec = res.get("decision") or res
    passed = dec.get("reads_passed") or res.get("reads_passed") or res.get("blocks_passed") or []
    names = sorted({str(k).split(":")[0] for k in passed})
    if dec.get("void") or res.get("void"):
        names = []
    return {"blocks": [b for b in names if b in built] if built else names,
            "rule": f"the blocks with a passing read in {BATCH_TAG}'s result line", "source": "ledger",
            "result_when": results[-1].get("when")}


def manifest_blocks(store, prefix: str = EXPORT_PREFIX) -> dict:
    raw = store.get(f"{prefix}/manifest.json") if store is not None else None
    if not raw:
        return {}
    return json.loads(raw).get("blocks", {})


# ------------------------------------------------------------------------------------------------------ the members

def _params(name: str, override: dict | None = None) -> dict:
    if name == "lgb_logit":
        from au.model import PARAMS
        p = dict(PARAMS)
    elif name == "lgb_xent":
        from model.bfsp_model import DEFAULT_PARAMS
        p = {k: v for k, v in DEFAULT_PARAMS.items() if k not in ("objective", "metric")}
        p["metric"] = "None"
    elif name == "lgb_win":
        from model.probability_model import FundamentalModel
        p = dict(FundamentalModel.DEFAULT_PARAMS)
        p.setdefault("seed", 42)
    else:
        raise ValueError(name)
    p.update(override or {})
    return p


def _softmax_within(market, z: np.ndarray) -> np.ndarray:
    g = pd.factorize(pd.Series(np.asarray(market)).astype(str))[0]
    G = int(g.max()) + 1 if len(g) else 0
    zmax = np.full(G, -np.inf)
    np.maximum.at(zmax, g, z)
    e = np.exp(z - zmax[g])
    return e / np.bincount(g, e, G)[g]


def norm_within(market, p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), P_FLOOR, None)
    s = pd.Series(p).groupby(pd.Series(np.asarray(market)).astype(str).to_numpy()).transform("sum").to_numpy()
    return p / s


def fit_member(name: str, tr: pd.DataFrame, feats: list[str], rounds: int, override: dict | None = None):
    """One member fitted on ``tr`` (rows with p_norm and won). Returns the booster."""
    import lightgbm as lgb

    from au.model import _logit
    X = tr[feats].astype("float32")
    p = _params(name, override)
    if name == "lgb_logit":
        return lgb.train(p, lgb.Dataset(X, _logit(tr["p_norm"].to_numpy())), num_boost_round=rounds)
    if name == "lgb_win":
        return lgb.train(p, lgb.Dataset(X, (tr["won"] == 1).astype(int).to_numpy()), num_boost_round=rounds)
    from model.bfsp_model import RaceIndex, race_xent_objective
    ds = lgb.Dataset(X, tr["p_norm"].to_numpy(), free_raw_data=False)
    ds.race_index = RaceIndex(tr["market_id"].to_numpy())
    p["objective"] = race_xent_objective
    return lgb.train(p, ds, num_boost_round=rounds)


def member_chance(name: str, booster, te: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """The member's chance for each row of ``te``, normalised within the market."""
    raw = booster.predict(te[feats].astype("float32"))
    if name == "lgb_xent":                      # a log-price score: the shorter, the larger the share
        return _softmax_within(te["market_id"], -np.asarray(raw, float))
    if name == "lgb_logit":
        raw = 1.0 / (1.0 + np.exp(-np.asarray(raw, float)))
    return norm_within(te["market_id"], raw)


# ---------------------------------------------------------------------------------------------- ensemble and stages

def _race_groups(market) -> tuple[np.ndarray, int]:
    g = pd.factorize(pd.Series(np.asarray(market)).astype(str))[0]
    return g, int(g.max()) + 1 if len(g) else 0


def pool(frame: pd.DataFrame, weights: dict) -> np.ndarray:
    """The log-linear pool of the members' chances within each race."""
    z = sum(float(w) * np.log(np.clip(frame[f"p_{m}"].to_numpy(float), P_FLOOR, None)) for m, w in weights.items())
    return _softmax_within(frame["market_id"], np.asarray(z, float))


def fit_weights(prev: pd.DataFrame, members) -> dict:
    """Simplex weights minimising the mean race cross-entropy -sum p_norm log p_ens over ``prev`` (earlier folds'
    out-of-sample rows only). Equal weights when ``prev`` is empty."""
    from scipy.optimize import minimize
    members = list(members)
    eq = {m: 1.0 / len(members) for m in members}
    r = prev.dropna(subset=["p_norm"] + [f"p_{m}" for m in members]) if len(prev) else prev
    if not len(r) or len(members) == 1:
        return eq
    L = np.column_stack([np.log(np.clip(r[f"p_{m}"].to_numpy(float), P_FLOOR, None)) for m in members])
    pn = r["p_norm"].to_numpy(float)
    g, G = _race_groups(r["market_id"])

    def loss(th):
        w = np.exp(th - th.max())
        w = w / w.sum()
        z = L @ w
        zmax = np.full(G, -np.inf)
        np.maximum.at(zmax, g, z)
        lse = np.log(np.bincount(g, np.exp(z - zmax[g]), G)) + zmax
        return -float((pn * (z - lse[g])).sum()) / G

    res = minimize(loss, np.zeros(len(members)), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9})
    w = np.exp(res.x - res.x.max())
    w = w / w.sum()
    return {m: float(v) for m, v in zip(members, w)}


def logit_races(df: pd.DataFrame, cols) -> pd.DataFrame:
    """The races a conditional logit can use: every runner with each column above zero, settled, one winner; each
    column normalised within its race."""
    cols = list(cols)
    if df.empty:
        return df.copy()
    held = df[cols].notna().all(axis=1) & (df[cols] > 0).all(axis=1)
    m = df["market_id"]
    ok = held.groupby(m).transform("all") & df["won"].isin([0, 1]).groupby(m).transform("all")
    ok &= (df["won"] == 1).astype(int).groupby(m).transform("sum") == 1
    r = df[ok].copy()
    for c in cols:
        r[c] = r[c] / r.groupby("market_id")[c].transform("sum")
    return r


def fit_calibrator(prev: pd.DataFrame, col: str = "p_ens"):
    """The UK isotonic calibrator on earlier out-of-sample chances against the winner, or None below
    MIN_STAGE_RACES settled races."""
    from model.calibration import IsotonicCalibrator
    r = logit_races(prev, [col]) if len(prev) else prev
    if not len(r) or r["market_id"].nunique() < MIN_STAGE_RACES:
        return None
    return IsotonicCalibrator().fit(r[col].to_numpy(float), r["won"].to_numpy(float))


def calibrate(frame: pd.DataFrame, cal, col: str = "p_ens") -> np.ndarray:
    p = frame[col].to_numpy(float)
    if cal is not None:
        p = cal.calibrate(p)
    return norm_within(frame["market_id"], p)


def fit_benter(prev: pd.DataFrame, model_col: str = "p_tom_blind", market_col: str = "p_norm") -> dict | None:
    """us.benter.fit on earlier folds: stage A log p_market; stage B log p_market + log p_model. None below
    MIN_STAGE_RACES races."""
    from us import benter
    if not len(prev):
        return None
    r = logit_races(prev, [market_col, model_col])
    if r["market_id"].nunique() < MIN_STAGE_RACES:
        return None
    r = r.rename(columns={market_col: "p_bsp", model_col: "p_model"})
    a = benter.fit(r, ["p_bsp"])
    b = benter.fit(r, ["p_bsp", "p_model"])
    return {"a": a["coef"], "b": b["coef"], "b_se": b["se"], "races": b["races"]}


def apply_benter(frame: pd.DataFrame, coef, model_col: str = "p_tom_blind", market_col: str = "p_norm") -> np.ndarray:
    """p ~ p_market ^ beta x p_model ^ alpha within the race; NaN in a race missing either column on any runner."""
    out = np.full(len(frame), np.nan)
    if coef is None or not len(frame):
        return out
    held = (frame[[market_col, model_col]].notna().all(axis=1) & (frame[[market_col, model_col]] > 0).all(axis=1))
    whole = held.groupby(frame["market_id"]).transform("all").to_numpy()
    if not whole.any():
        return out
    f = frame[whole]
    pm = norm_within(f["market_id"], f[market_col])
    z = coef[0] * np.log(pm) + coef[1] * np.log(np.clip(f[model_col].to_numpy(float), P_FLOOR, None))
    out[whole] = _softmax_within(f["market_id"], z)
    return out


def benter_gain(prev: pd.DataFrame, te: pd.DataFrame, model_col: str, market_col: str = "p_norm") -> pd.DataFrame:
    """Per race of ``te``: d_ll = winner log loss of stage B (market + model) less stage A (market alone), both
    fitted on ``prev``. Empty when either side has too few races."""
    from us import benter
    st = fit_benter(prev, model_col, market_col)
    r = logit_races(te, [market_col, model_col]) if len(te) else te
    if st is None or not len(r):
        return pd.DataFrame(columns=["market_id", "d_ll"])
    r = r.rename(columns={market_col: "p_bsp", model_col: "p_model"})
    la = benter.winner_logloss(r, ["p_bsp"], st["a"])
    lb = benter.winner_logloss(r, ["p_bsp", "p_model"], st["b"])
    s = la.merge(lb, on="market_id", suffixes=("_a", "_b"))
    s["d_ll"] = s["ll_b"] - s["ll_a"]
    return s[["market_id", "d_ll"]]


# ------------------------------------------------------------------------------------------------- the walk-forward

def tom_folds(cfg: TomConfig, first_day: str) -> list[F.Fold]:
    """Folds of cfg.fold_months test months from cfg.test_from to cfg.test_to, each fitted on every row dated before
    its first day less the purge (us.folds.monthly_folds, merged), the last cut the day before the lockbox."""
    months = F.monthly_folds(cfg.test_from, cfg.test_to, first_day, inner_months=0, lockbox_start=cfg.lockbox_start)
    out = []
    for i in range(0, len(months), max(int(cfg.fold_months), 1)):
        grp = months[i:i + cfg.fold_months]
        out.append(F.Fold(f"{grp[0].name}..{grp[-1].name}", grp[0].fit_before, grp[0].test_from, grp[-1].test_to))
    return out


def walk_forward(d: pd.DataFrame, f0: list[str], block_cols: list[str], cfg: TomConfig,
                 folds: list[F.Fold]) -> tuple[pd.DataFrame, dict]:
    """Every member and M0 fitted on each fold's fit window and pricing its test window; then, fold by fold, the
    ensemble weights, the calibrator and the Benter stage fitted on the EARLIER folds' out-of-sample rows only.
    Returns one row a priced runner (p_m0, p_<member>, p_ens, p_tom_blind, p_tom, fold, scored) and the per-fold
    stage record."""
    cfg.check()
    F.lockbox_guard(d, cfg.lockbox_start)
    feats = f0 + [c for c in block_cols if c not in f0]
    d = d[d["p_norm"].notna()]
    priced = []
    for f in folds:
        if pd.Timestamp(f.test_to) >= pd.Timestamp(cfg.lockbox_start):
            raise F.LockboxError(f"fold {f.name} tests to {f.test_to}, on or after the lockbox start")
        tr, te = d[f.fit_mask(d["meeting_date"])], d[f.test_mask(d["meeting_date"])].copy()
        if tr.empty or te.empty:
            log.info("fold %s skipped: %d fit rows, %d test rows", f.name, len(tr), len(te))
            continue
        b0 = fit_member("lgb_logit", tr, f0, cfg.rounds.get("lgb_logit", 400), cfg.params_override)
        te["p_m0"] = member_chance("lgb_logit", b0, te, f0)
        for m in cfg.members:
            b = fit_member(m, tr, feats, cfg.rounds.get(m, 400), cfg.params_override)
            te[f"p_{m}"] = member_chance(m, b, te, feats)
        te["fold"] = f.name
        te["fit_rows"] = len(tr)
        priced.append(te)
        log.info("fold %s: fitted on %d rows, priced %d", f.name, len(tr), len(te))
    if not priced:
        raise ValueError("no fold had rows to fit and to price")
    stages, out = [], []
    for k, te in enumerate(priced):
        prev = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        w = fit_weights(prev, cfg.members)
        te["p_ens"] = pool(te, w)
        prev_ens = prev.assign(p_ens=pool(prev, w)) if len(prev) else prev
        cal = fit_calibrator(prev_ens) if len(prev_ens) else None
        te["p_tom_blind"] = calibrate(te, cal)
        prev_blind = prev_ens.assign(p_tom_blind=calibrate(prev_ens, cal)) if len(prev_ens) else prev_ens
        bt = fit_benter(prev_blind)
        te["p_tom"] = apply_benter(te, bt["b"] if bt else None)
        te["scored"] = bool(k >= cfg.warmup_folds and bt is not None)
        stages.append({"fold": te["fold"].iloc[0], "earlier_rows": int(len(prev)),
                       "earlier_folds": [s["fold"] for s in stages], "weights": {m: round(v, 4) for m, v in w.items()},
                       "calibrated": cal is not None, "benter": None if bt is None else
                       {"beta_market": round(bt["b"][0], 4), "alpha_model": round(bt["b"][1], 4),
                        "se": [round(x, 4) for x in bt["b_se"]], "races": bt["races"]},
                       "scored": bool(te["scored"].iloc[0])})
        out.append(te)
    return pd.concat(out, ignore_index=True), {"folds": F.describe(folds), "stages": stages}


# ------------------------------------------------------------------------------------------------------- the scores

def _boot(s: pd.DataFrame, col: str) -> list[float]:
    from au.model import _race_boot
    lo, hi = _race_boot(s, col)
    return [round(lo, 6), round(hi, 6)]


def score(res: pd.DataFrame, models=("m0", "lgb_logit", "lgb_xent", "lgb_win", "ens", "tom_blind")) -> dict:
    """The scored folds against M0: the MAE of log chance against the BSP (pooled, and weighted by p_norm), the
    winners' log loss, paired race differences with 90% race-bootstrap intervals; and the Benter gain beside the BSP
    of p_tom_blind and of M0, each stage fitted on earlier folds only."""
    r = res[res["scored"]].copy()
    models = [m for m in models if f"p_{m}" in r]
    if r.empty:
        return {"verdict_input": "no data found: no scored fold"}
    lb = np.log(r["p_norm"])
    out = {"runners": int(len(r)), "races": int(r["market_id"].nunique()),
           "dates": [str(r["meeting_date"].min()), str(r["meeting_date"].max())],
           "folds": sorted(r["fold"].unique().tolist())}
    for m in models:
        r[f"e_{m}"] = np.abs(np.log(r[f"p_{m}"]) - lb)
        r[f"we_{m}"] = r["p_norm"] * r[f"e_{m}"]
    out["mae_log_pooled"] = {m: round(float(r[f"e_{m}"].mean()), 5) for m in models}
    out["mae_log_weighted"] = {m: round(float(r[f"we_{m}"].sum() / r["p_norm"].sum()), 5) for m in models}
    race = r.groupby("market_id")[[f"we_{m}" for m in models] + [f"e_{m}" for m in models]].sum().reset_index()
    race["d_w"] = race["we_tom_blind"] - race["we_m0"]
    r["d_e"] = r["e_tom_blind"] - r["e_m0"]
    out["paired_tom_blind_minus_m0"] = {
        "weighted_per_race": {"diff": round(float(race["d_w"].mean()), 6), "ci90": _boot(race, "d_w")},
        "pooled_per_runner": {"diff": round(float(r["d_e"].mean()), 6), "ci90": _boot(r, "d_e")}}
    one = (r["won"] == 1).astype(int).groupby(r["market_id"]).transform("sum") == 1
    win = r[one & (r["won"] == 1)].copy()
    cols = models + (["tom"] if "p_tom" in r else [])
    if len(win):
        out["winners_logloss"] = {"races": int(len(win)), "bsp": round(float(-np.log(win["p_norm"]).mean()), 5),
                                  **{m: round(float(-np.log(win[f"p_{m}"]).mean()), 5)
                                     for m in cols if win[f"p_{m}"].notna().all()}}
        win["d_ll"] = np.log(win["p_m0"]) - np.log(win["p_tom_blind"])
        out["winners_logloss_tom_blind_minus_m0"] = {"diff": round(float(win["d_ll"].mean()), 6),
                                                     "ci90": _boot(win, "d_ll")}
    gains = {}
    for name, col in (("tom_blind", "p_tom_blind"), ("m0", "p_m0")):
        per = []
        for fold in res["fold"].unique():
            te = res[(res["fold"] == fold) & res["scored"]]
            if te.empty:
                continue
            prev = res[res["meeting_date"] < te["meeting_date"].min()]
            prev = prev[prev["fold"] != fold]
            per.append(benter_gain(prev, te, col))
        s = pd.concat(per, ignore_index=True) if per else pd.DataFrame(columns=["market_id", "d_ll"])
        gains[name] = ({"races": int(len(s)), "delta_logloss_per_race": round(float(s["d_ll"].mean()), 6),
                        "ci90": _boot(s, "d_ll"), "lr_out_of_sample": round(-2.0 * float(s["d_ll"].sum()), 3)}
                       if len(s) else {"races": 0, "note": "no data found: no race with both stages fitted"})
    out["benter_gain_beside_bsp"] = gains
    return out


# ------------------------------------------------------------------------------------------------- the frozen model

@dataclass
class TomModel:
    """The frozen fit: member boosters, features, ensemble weights, the calibrator, the Benter and combo stages."""
    feats: list
    f0: list
    blocks: dict
    members: dict                 # name -> lightgbm Booster
    weights: dict
    calibrator: object | None
    benter: dict | None
    combo: dict | None
    categories: dict
    meta: dict

    def predict_frame(self, X: pd.DataFrame, market: pd.Series | None = None, hc: pd.Series | None = None,
                      has_psr: pd.Series | None = None) -> pd.DataFrame:
        """p_<member>, p_ens, p_tom_blind for each row of X (market_id + features); p_tom where a pre-off market
        price (decimal odds) is given for every runner of the race; p_combo and p_combo_mkt where p_hc is given."""
        out = X[KEYS].copy().reset_index(drop=True)
        Xr = X.reset_index(drop=True)
        for m, b in self.members.items():
            out[f"p_{m}"] = member_chance(m, b, Xr, self.feats)
        out["p_ens"] = pool(out, self.weights)
        out["p_tom_blind"] = calibrate(out, self.calibrator)
        out["p_market"] = np.nan
        if market is not None:
            px = pd.to_numeric(pd.Series(np.asarray(market)), errors="coerce")
            out["p_market"] = np.where(px > 1, 1.0 / px.where(px > 1), np.nan)
        out["p_tom"] = apply_benter(out, self.benter["b"] if self.benter else None, market_col="p_market")
        if hc is not None:
            out["p_hc"] = np.asarray(hc, float)
            out["has_psr"] = np.asarray(has_psr if has_psr is not None else np.ones(len(out)), float)
            combo_apply(out, self.combo)
        return out

    def save(self, folder: str | Path) -> list[str]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for m, b in self.members.items():
            p = folder / f"member_{m}.txt"
            b.save_model(str(p))
            files.append(p.name)
        cal = None
        if self.calibrator is not None:
            ir = self.calibrator.ir
            cal = {"X_thresholds": ir.X_thresholds_.tolist(), "y_thresholds": ir.y_thresholds_.tolist(),
                   "X_min": float(ir.X_min_), "X_max": float(ir.X_max_)}
        doc = {"feats": self.feats, "f0": self.f0, "blocks": self.blocks, "members": list(self.members),
               "weights": self.weights, "calibrator": cal, "benter": self.benter, "combo": self.combo,
               "categories": self.categories, "meta": self.meta}
        (folder / "tom_model.json").write_text(json.dumps(doc, indent=1, default=str))
        return files + ["tom_model.json"]

    @classmethod
    def load(cls, folder: str | Path) -> TomModel:
        import lightgbm as lgb

        from model.calibration import IsotonicCalibrator
        folder = Path(folder)
        doc = json.loads((folder / "tom_model.json").read_text())
        members = {m: lgb.Booster(model_file=str(folder / f"member_{m}.txt")) for m in doc["members"]}
        cal = None
        if doc.get("calibrator"):
            c = doc["calibrator"]
            cal = IsotonicCalibrator()
            cal.ir.X_thresholds_, cal.ir.y_thresholds_ = np.array(c["X_thresholds"]), np.array(c["y_thresholds"])
            cal.ir.X_min_, cal.ir.X_max_ = c["X_min"], c["X_max"]
            cal.ir.increasing_ = True
            cal.ir._build_f(cal.ir.X_thresholds_, cal.ir.y_thresholds_)
            cal.is_fitted = True
        return cls(doc["feats"], doc["f0"], doc["blocks"], members, doc["weights"], cal, doc["benter"],
                   doc.get("combo"), doc["categories"], doc["meta"])


def freeze(d: pd.DataFrame, f0: list[str], blocks: dict, oos: pd.DataFrame, cfg: TomConfig, categories: dict,
           combo_rows: pd.DataFrame | None = None) -> TomModel:
    """The production fit on every row dated up to and including cfg.freeze_last_day. The lockbox guard runs on the
    fit rows and on the out-of-sample rows the stages read: any row dated on or after the lockbox start raises.
    Members on every row; ensemble weights, the calibrator and the Benter stage on every walk-forward out-of-sample
    row; the combo stage on ``combo_rows`` (p_tom_blind, p_hc, has_psr, won, p_norm, meeting_date)."""
    cfg.check()
    day = F._days(d["meeting_date"])
    late = day > pd.Timestamp(cfg.freeze_last_day)
    if late.any():
        raise F.LockboxError(f"{int(late.sum())} rows dated after the frozen fit's last day {cfg.freeze_last_day}: "
                             "cut them before the fit")
    F.lockbox_guard(d, cfg.lockbox_start)
    F.lockbox_guard(oos, cfg.lockbox_start)
    feats = f0 + [c for cols in blocks.values() for c in cols if c not in f0]
    tr = d[d["p_norm"].notna()]
    members = {m: fit_member(m, tr, feats, cfg.rounds.get(m, 400), cfg.params_override) for m in cfg.members}
    w = fit_weights(oos, cfg.members)
    o = oos.assign(p_ens=pool(oos, w))
    cal = fit_calibrator(o)
    o = o.assign(p_tom_blind=calibrate(o, cal))
    bt = fit_benter(o)
    combo = None
    if combo_rows is not None and len(combo_rows):
        F.lockbox_guard(combo_rows, cfg.lockbox_start)
        combo = combo_fit(combo_rows)
    meta = {"fitted_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "config": asdict(cfg),
            "fit_rows": int(len(tr)), "fit_dates": [str(tr["meeting_date"].min()), str(tr["meeting_date"].max())],
            "stage_rows": int(len(oos)), "stage_dates": [str(oos["meeting_date"].min()), str(oos["meeting_date"].max())]
            if len(oos) else None, "lockbox_start": cfg.lockbox_start}
    return TomModel(feats, list(f0), {k: list(v) for k, v in blocks.items()}, members, w, cal, bt, combo,
                    categories, meta)


# ------------------------------------------------------------------------------------------------- p_combo (model 3)

def _penalised_logit(r: pd.DataFrame, cols: list[str], prior: np.ndarray, ridge: float) -> dict:
    """A conditional logit of the winner on the logs of ``cols`` with a ridge towards ``prior``."""
    from scipy.optimize import minimize

    from us.benter import _log_p
    X = np.log(np.clip(r[cols].to_numpy(float), P_FLOOR, None))
    g, G = _race_groups(r["market_id"])
    won = r["won"].to_numpy() == 1
    xw = X[won].sum(0)

    def nll(th):
        lp = _log_p(X @ th, g, G)
        p = np.exp(lp)
        pen = ridge * float(((th - prior) ** 2).sum()) / G
        grad = -(xw - (p[:, None] * X).sum(0)) / G + 2 * ridge * (th - prior) / G
        return -lp[won].sum() / G + pen, grad

    res = minimize(nll, prior.astype(float).copy(), jac=True, method="BFGS", options={"gtol": 1e-8})
    return {"columns": cols, "coef": [float(v) for v in res.x], "prior": prior.tolist(), "ridge": ridge,
            "races": G, "logloss_penalised": float(res.fun)}


def combo_fit(rows: pd.DataFrame, ridge: float = COMBO_RIDGE) -> dict:
    """p_combo's stage on the races where both inputs exist (every runner with p_tom_blind and p_hc, a Cramer file
    held, one winner): log p_tom_blind + log p_hc, ridge towards (1, 0); and p_combo_mkt's with log p_norm (the BSP)
    added, ridge towards (0, 0, 1). Two and three parameters."""
    F.lockbox_guard(rows, LOCKBOX_START)
    base = rows[rows["has_psr"].fillna(0).astype(bool).groupby(rows["market_id"]).transform("all")]
    r = logit_races(base, ["p_tom_blind", "p_hc"])
    out = {"races": int(r["market_id"].nunique()), "runners": int(len(r)),
           "dates": [str(r["meeting_date"].min()), str(r["meeting_date"].max())] if len(r) else None}
    if r["market_id"].nunique() < 2:
        out["note"] = "no data found: fewer than two races with both inputs; p_combo falls back to p_tom_blind"
        return out
    out["blind"] = _penalised_logit(r, ["p_tom_blind", "p_hc"], np.array([1.0, 0.0]), ridge)
    rm = logit_races(r, ["p_tom_blind", "p_hc", "p_norm"])
    if rm["market_id"].nunique() >= 2:
        out["market"] = _penalised_logit(rm, ["p_tom_blind", "p_hc", "p_norm"], np.array([0.0, 0.0, 1.0]), ridge)
    return out


def combo_apply(frame: pd.DataFrame, combo: dict | None, market_col: str = "p_market") -> pd.DataFrame:
    """In place: p_combo and p_combo_mkt, with combo_fallback 1 on every runner of a race where HRN or Cramer is
    missing (any runner without p_hc, or has_psr not 1), where the stage is not fitted, or where it cannot be applied;
    there p_combo is p_tom_blind and p_combo_mkt is p_tom."""
    m = frame["market_id"]
    hc_ok = (frame["p_hc"].notna() & (frame["p_hc"] > 0) & (frame["has_psr"].fillna(0) == 1)
             & frame["p_tom_blind"].notna())
    whole = hc_ok.groupby(m).transform("all").to_numpy()
    fitted = bool(combo and combo.get("blind"))
    frame["combo_fallback"] = (~whole | (not fitted)).astype(int)
    frame["p_combo"] = frame["p_tom_blind"].to_numpy(float)
    frame["p_combo_mkt"] = frame["p_tom"].to_numpy(float) if "p_tom" in frame else np.nan
    if not fitted or not whole.any():
        return frame
    f = frame[whole]
    lt = np.log(norm_within(f["market_id"], f["p_tom_blind"]))
    lh = np.log(norm_within(f["market_id"], f["p_hc"]))
    a, b = combo["blind"]["coef"]
    frame.loc[whole, "p_combo"] = _softmax_within(f["market_id"], a * lt + b * lh)
    if combo.get("market") and market_col in frame:
        mk = f[market_col].notna() & (f[market_col] > 0)
        mw = mk.groupby(f["market_id"]).transform("all").to_numpy()
        if mw.any():
            g = f[mw]
            c = combo["market"]["coef"]
            z = (c[0] * np.log(norm_within(g["market_id"], g["p_tom_blind"]))
                 + c[1] * np.log(norm_within(g["market_id"], g["p_hc"]))
                 + c[2] * np.log(norm_within(g["market_id"], g[market_col])))
            idx = np.flatnonzero(whole)[mw]
            frame.loc[frame.index[idx], "p_combo_mkt"] = _softmax_within(g["market_id"], z)
    return frame


# ----------------------------------------------------------------------------------------------------- the matrices

def m0_matrix(starters: pd.DataFrame, categories: dict | None = None) -> tuple[pd.DataFrame, list[str], dict]:
    """M0's features on the starter rows with a BSP (us.feature_cache.m0_part's way)."""
    from us import leakcheck
    from us import starters as S
    t = starters[starters["bsp"] > 1].copy()
    d, f0, info = leakcheck.build(t, categories=categories)
    S.assert_pre_off(f0)
    return d, f0, info


def features_for_day(day: str, starters: pd.DataFrame, sources: dict, blocks: list[str],
                     categories: dict | None) -> tuple[pd.DataFrame, list[str]]:
    """The features of ``day``'s runners from pre-off information only:

      - rows dated after ``day`` are dropped before anything is read;
      - every post_off column of the day's rows is blanked (us.starters.COLUMN_SPEC); 'won' is set to 0 there,
        which au/features.py's running sums subtract again, so it is never read;
      - M0's history keeps the earlier rows with a BSP, as at fit time, and the day's rows whatever they hold;
      - each block is built by us.feature_cache.run_block on the pre-off view with its sources cut to rows dated
        strictly before ``day``.
    Returns the day's rows (keys, meeting_date, features) and the feature list."""
    from us import feature_cache as FC
    from us import leakcheck
    from us import starters as S
    days = F._days(starters["meeting_date"])
    st = starters[days <= pd.Timestamp(day)].copy().reset_index(drop=True)
    today = (F._days(st["meeting_date"]) == pd.Timestamp(day)).to_numpy()
    if not today.any():
        raise ValueError(f"no starter rows on {day}")
    for c in [c for c in S.columns(S.POST) if c in st]:
        if pd.api.types.is_numeric_dtype(st[c]) or c in ("bsp", "won"):
            st[c] = pd.to_numeric(st[c], errors="coerce").astype(float)
            st.loc[today, c] = np.nan
        else:
            st[c] = st[c].astype(object)
            st.loc[today, c] = None
    t = st[(~today & (pd.to_numeric(st["bsp"], errors="coerce") > 1)) | today].copy()
    t.loc[F._days(t["meeting_date"]) == pd.Timestamp(day), "won"] = 0.0
    d, f0, _ = leakcheck.build(t, categories=categories)
    out = d[F._days(d["meeting_date"]) == pd.Timestamp(day)].copy()
    feats = list(f0)
    for name in blocks:
        mod = FC.load_block(name)
        use = {}
        for x in mod.SOURCES:
            src = sources[x]
            dc = FC.SOURCES[x]["date_col"]
            use[x] = src[F._days(src[dc]) < pd.Timestamp(day)]
        b = FC.run_block(mod, st, FC.make_ctx(st, use))
        out = out.merge(b[KEYS + list(mod.COLUMNS)], on=KEYS, how="left", validate="one_to_one")
        feats += list(mod.COLUMNS)
    S.assert_pre_off(feats)
    return out.reset_index(drop=True), feats


def predict(day: str, starters: pd.DataFrame, model: TomModel, sources: dict | None = None,
            market: pd.DataFrame | None = None, hc: pd.DataFrame | None = None) -> pd.DataFrame:
    """A forward day priced by the frozen fit from pre-off columns only (``features_for_day``). ``market``: optional
    (market_id, selection_id, price) of a PRE-OFF decimal price for p_tom; a column named morningwap is refused.
    ``hc``: optional (market_id, selection_id, p_hc, has_psr), joined by us/compare_hrn_cramer_tom.join_hc."""
    if market is not None and any(str(c).lower() in VOID_MARKETS for c in market.columns):
        raise ValueError(f"refused: {VOID_MARKETS['morningwap']}")
    X, feats = features_for_day(day, starters, sources or {}, list(model.blocks), model.categories)
    missing = [c for c in model.feats if c not in X]
    if missing:
        raise ValueError(f"features the frozen fit needs are missing: {missing}")
    px = hcv = psr = None
    if market is not None:
        px = X[KEYS].merge(market[KEYS + ["price"]], on=KEYS, how="left")["price"]
    if hc is not None:
        j = X[KEYS].merge(hc[KEYS + ["p_hc", "has_psr"]], on=KEYS, how="left")
        hcv, psr = j["p_hc"], j["has_psr"]
    out = model.predict_frame(X, px, hcv, psr)
    out.insert(2, "meeting_date", day)
    for c in ("track", "race_no", "horse", "off_uk"):
        if c in X:
            out[c] = X[c].to_numpy()
    return out


# -------------------------------------------------------------------------------------------------------------- CLI

def _store():
    from sources.common import Store
    return Store()


def _spec(tag: str, ledger: str | None) -> dict:
    """The registered spec of a read, or SystemExit (us.benter.read_guard and read-once)."""
    from us import benter
    benter.read_guard()
    reg, results = benter.registration(tag, ledger or benter.LEDGER)
    if reg is None:
        raise SystemExit(f"{tag}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{tag}: the ledger already holds its result: a registered read is read once")
    spec = reg.get("spec") or {}
    need = {"test_from", "test_to", "fold_months", "warmup_folds", "rounds", "members", "lockbox_start",
            "freeze_last_day"}
    if not need <= set(spec):
        raise SystemExit(f"{tag}: the registration's spec lacks {sorted(need - set(spec))}")
    return spec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--starters", default="s3", help="'s3' (sources/us/starters.parquet) or a local parquet")
    ap.add_argument("--blocks", default="auto", help="'auto' (the batch read's passes, else every exported block), "
                                                     "'none', or comma-separated names")
    ap.add_argument("--export-prefix", default=EXPORT_PREFIX, help="where the exported block columns are")
    ap.add_argument("--block-dir", default="", help="a local folder of <block>.parquet in place of the export")
    ap.add_argument("--source", action="append", default=[], help="name=s3|path: a block source for forward days")
    ap.add_argument("--read-tag", default="", help="a registered read (us-tom-model-1209): the spec is the ledger's")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--test-from", default="")
    ap.add_argument("--test-to", default="")
    ap.add_argument("--fold-months", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=0, help="every member's rounds (local runs)")
    ap.add_argument("--hc", default="", help="p_hc for the combo stage: 'module' (us.hrn_cramer_model.predict), a "
                                             "local parquet, or blank (no combo stage)")
    ap.add_argument("--panel", default="", help="'s3' or a local folder of <date>.parquet: the HRN/Cramer races")
    ap.add_argument("--forward-from", default=FORWARD_FROM)
    ap.add_argument("--forward-to", default="", help="the last forward day priced (default: the last day held)")
    ap.add_argument("--store-prefix", default="", help="write the frozen model and forward prices under it in S3")
    ap.add_argument("--out", default="", help="a local folder for the report, the model and the prices")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = TomConfig()
    spec = None
    if a.read_tag:
        spec = _spec(a.read_tag, a.ledger or None)
        if a.blocks != "auto" or a.test_from or a.test_to or a.fold_months or a.rounds:
            raise SystemExit("a registered read takes its blocks, dates and rounds from the registration")
        cfg = TomConfig(test_from=spec["test_from"], test_to=spec["test_to"], fold_months=int(spec["fold_months"]),
                        warmup_folds=int(spec["warmup_folds"]), rounds=dict(spec["rounds"]),
                        members=tuple(spec["members"]), lockbox_start=spec["lockbox_start"],
                        freeze_last_day=spec["freeze_last_day"])
    else:
        if a.starters == "s3" and a.store_prefix:
            raise SystemExit("on S3 the model is stored only from the registered read (--read-tag)")
        cfg.test_from = a.test_from or cfg.test_from
        cfg.test_to = a.test_to or cfg.test_to
        cfg.fold_months = a.fold_months or cfg.fold_months
        if a.rounds:
            cfg.rounds = {m: a.rounds for m in MEMBERS}
    cfg.check()
    from us import feature_cache as FC
    from us import starters as S
    store = _store() if (a.starters == "s3" or a.store_prefix or a.hc == "s3" or a.panel == "s3") else None
    st_all = FC._parquet(a.starters, S.STARTERS_KEY)
    rep: dict = {"built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "tag": a.read_tag or None,
                 "config": asdict(cfg), "spec": spec}
    # the fit rows: nothing dated after the frozen fit's last day is read for fitting
    st_fit = st_all[F._days(st_all["meeting_date"]) <= pd.Timestamp(cfg.freeze_last_day)]
    rep["starters"] = {"rows_in": int(len(st_all)), "rows_fit": int(len(st_fit)),
                       "dates_fit": [str(st_fit["meeting_date"].min()), str(st_fit["meeting_date"].max())],
                       "lockbox": F.lockbox_guard(st_fit, cfg.lockbox_start)}
    d, f0, info = m0_matrix(st_fit)
    cats = info["categories"]
    # the blocks
    built = {}
    if a.block_dir:
        built = {p.stem: {"path": str(p)} for p in Path(a.block_dir).glob("*.parquet")}
    elif a.blocks != "none":
        built = manifest_blocks(store, a.export_prefix)
    if a.blocks == "auto":
        choice = choose_blocks(a.ledger or None, sorted(built))
    elif a.blocks == "none":
        choice = {"blocks": [], "rule": "none asked"}
    else:
        choice = {"blocks": [b.strip() for b in a.blocks.split(",") if b.strip()], "rule": "named on the command line"}
    rep["blocks"] = choice
    blocks = {}
    for b in choice["blocks"]:
        path = built.get(b, {}).get("path", f"s3:{a.export_prefix}/{b}.parquet")
        bt = pd.read_parquet(path) if not str(path).startswith("s3:") else FC._parquet("s3", str(path)[3:])
        cols = [c for c in FC.load_block(b).COLUMNS if c in bt]
        d = d.merge(bt[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
        blocks[b] = cols
    rep["matrix"] = {"rows": int(len(d)), "m0_features": len(f0), "block_columns": {k: len(v) for k, v in blocks.items()},
                     "non_null_share": {c: round(float(d[c].notna().mean()), 4) for v in blocks.values() for c in v}}
    fl = tom_folds(cfg, str(d["meeting_date"].min())[:10])
    oos, rep["walk_forward"] = walk_forward(d, f0, [c for v in blocks.values() for c in v], cfg, fl)
    rep["scores"] = score(oos)
    rep["m0_ledger_baseline"] = {"mae_log_pooled": 0.7235, "source": "ledger us-bsp-model-1202 (run 46848320847): "
                                 "every breed, yearly folds; the M0 here is refitted on the thoroughbred starter rows "
                                 "and the same folds as the members, so it is the like-for-like baseline"}
    # the combo stage's rows: both inputs, from the panel's forward start to the frozen fit's last day
    combo_rows = None
    if a.hc:
        from us import compare_hrn_cramer_tom as C
        from us import panel as P
        days = [x.strftime("%Y-%m-%d") for x in pd.date_range(P.FORWARD_FROM, cfg.freeze_last_day)]
        rep["combo_hc"] = {}
        try:
            hc = C.load_hc(a.hc, days, rep["combo_hc"])
            pan = C.load_panel(a.panel or "s3", days, store)
        except (SystemExit, Exception) as exc:           # the combo's inputs never end the run: it falls back
            rep["combo_hc"]["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            hc = pan = None
        if hc is None or pan is None or hc.empty or pan.empty:
            rep["combo"] = {"note": "no data found: p_hc or the panel is missing for "
                                    f"{days[0]} to {days[-1]}; p_combo falls back to p_tom_blind"}
        else:
            try:
                j, rep["combo_join"] = C.join_hc(hc, pan)
                o = oos[["market_id", "selection_id", "meeting_date", "p_tom_blind", "p_norm", "won"]]
                combo_rows = j.merge(o, on=KEYS, how="inner")
            except Exception as exc:                     # a join that fails is reported; p_combo falls back
                rep["combo"] = {"note": f"no data found: the p_hc join failed ({type(exc).__name__}: "
                                        f"{str(exc)[:300]}); p_combo falls back to p_tom_blind"}
                combo_rows = None
    model = freeze(d, f0, blocks, oos, cfg, cats, combo_rows)
    rep["frozen"] = {"meta": model.meta, "weights": model.weights, "benter": model.benter, "combo": model.combo,
                     "calibrated": model.calibrator is not None}
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        rep["model_files"] = model.save(Path(a.out) / "model")
        keep = [c for c in KEYS + ["meeting_date", "track", "race_no", "horse", "bsp", "won", "p_norm", "fold",
                                   "scored", "p_m0", *[f"p_{m}" for m in cfg.members], "p_ens", "p_tom_blind",
                                   "p_tom"] if c in oos]
        oos[keep].to_parquet(Path(a.out) / "tom_oos.parquet", index=False)
    # forward days: priced from pre-off columns by the frozen fit
    fwd_days = sorted(x for x in F._days(st_all["meeting_date"]).dt.strftime("%Y-%m-%d").unique()
                      if x >= a.forward_from and (not a.forward_to or x <= a.forward_to))
    srcs = {}
    for item in a.source:
        name, _, arg = item.partition("=")
        srcs[name] = FC.SOURCES[name]["load"](arg)
    rep["forward"] = {}
    for day in fwd_days:
        try:
            p = predict(day, st_all, model, srcs)
        except Exception as exc:                         # one bad day is reported, not fatal to the rest
            rep["forward"][day] = {"error": str(exc)[:300]}
            continue
        rep["forward"][day] = {"runners": int(len(p)), "races": int(p["market_id"].nunique())}
        if a.out:
            (Path(a.out) / "forward").mkdir(parents=True, exist_ok=True)
            p.to_parquet(Path(a.out) / "forward" / f"{day}.parquet", index=False)
        if a.store_prefix:
            store.put_parquet(f"{a.store_prefix}/forward/{day}.parquet", p)
    if a.store_prefix and a.out:
        for f in (Path(a.out) / "model").iterdir():
            store.put(f"{a.store_prefix}/model/{f.name}", f.read_bytes())
        store.put_parquet(f"{a.store_prefix}/tom_oos.parquet", pd.read_parquet(Path(a.out) / "tom_oos.parquet"))
        rep["written"] = f"s3 sources/{a.store_prefix}/ (model/, tom_oos.parquet, forward/<date>.parquet)"
    text = json.dumps(rep, indent=1, default=str)
    if a.out:
        (Path(a.out) / "us_tom_model.json").write_text(text)
        if a.store_prefix:
            store.put(f"{a.store_prefix}/us_tom_model.json", text.encode())
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The residual member: what our own price, with the miss memory, still leaves on facts it already has (ledger
residual-member-1224, passed on both samples; residual-live-1224, the live record, arm resid_srv).

Serving (``maybe_apply``, called by predict_bfsp_today.py after the miss memory and before the all-weather correction) is
OFF unless RESIDUAL_MEMBER_FILE names a meta file (the model text beside it). With one, the member's price is written to
its own column, predicted_bfsp_residual, and predicted_bfsp is left as it was (the shadow); only with
RESIDUAL_MEMBER_REPLACE=yes does it take predicted_bfsp's place, the price before it kept in predicted_bfsp_pre_residual.
Any failure leaves every price as it was.

    price = the price with the miss memory (predicted_bfsp_memory: the price the member was fitted on)
    z     = trees(price's shape in the race, the served features the member was offered), less its race's mean
    new   = price x exp(z), then the race's book put back to what it came in at

The trees are fitted by the absolute error to log(BSP / price) less its race's mean, on out-of-sample prices only.

- The member reads the price WITH the memory. With no predicted_bfsp_memory on the card (memory off, or it failed) it is
  not applied; and it takes the served price's place only where the memory does too, or it would bring the memory in with it.
- A runner LACKS FEATURES when an input no training runner was ever without is missing on the card. It keeps its price to
  the penny, and the rest of its race share the rest of the book. A race with a price missing, a name blank or doubled, or
  one runner is left as it was.
- One function (``matrix``) makes the inputs in the fit and on the card: features through float32 (the fit's matrix is
  stored in it), the shape in float64, category codes made again from the raw text with the levels the member stores, so a
  later retrain of the price model that adds or drops a level cannot shift them.
- The features are the ones of one setting of model/feature_fixes.py, kept in the meta: under another it is not applied.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from model import feature_fixes

log = logging.getLogger(__name__)

FILE_ENV, REPLACE_ENV = "RESIDUAL_MEMBER_FILE", "RESIDUAL_MEMBER_REPLACE"
BASE = "predicted_bfsp_memory"
SHAPE = ["lf", "n", "rk", "fav", "second", "ent"]
MAX_TREES, STEP = 1200, 50
#: the frozen form of residual-member-1224 (RH)
PARAMS = dict(objective="regression_l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, min_sum_hessian_in_leaf=1.0,
              lambda_l2=20.0, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=7)
#: a feature empty for a whole card of this size, though most training runners had it, was not built
CARD_MIN = 50


# ---------------------------------------------------------------------------------------------- the inputs
def shape(race, price) -> pd.DataFrame:
    """The race's shape from the price alone: log share, field, rank, the first two shares, entropy."""
    r = pd.Series(pd.factorize(np.asarray(race))[0])
    q = pd.Series(1.0 / np.asarray(price, float))
    lf = np.log(q / q.groupby(r).transform("sum"))
    x = pd.DataFrame({"lf": lf, "n": r.groupby(r).transform("size"), "rk": lf.groupby(r).rank(ascending=False),
                      "fav": lf.groupby(r).transform("max")})
    x["second"] = lf.where(x["rk"] == 2).groupby(r).transform("max")
    x["ent"] = -(np.exp(lf) * lf).groupby(r).transform("sum")
    return x[SHAPE]


def _codes(frame: pd.DataFrame, feature: str, levels: dict | None) -> pd.Series:
    """A feature's column; a category's codes made from its raw text with the member's own levels (one unseen: missing)."""
    if levels and feature in levels:
        raw = feature.removesuffix("_cat")
        if raw not in frame.columns:
            raise ValueError(f"no {raw} to code {feature} from")
        return frame[raw].astype("string").map({v: float(k) for k, v in enumerate(levels[feature])}).astype(float)
    return pd.to_numeric(frame[feature], errors="coerce")


def matrix(frame: pd.DataFrame, features: list[str], levels: dict | None = None) -> np.ndarray:
    """The trees' inputs, SHAPE then ``features``, from columns race and price and the features; one path for fit and card."""
    lacking = [c for c in features if c not in frame.columns and c not in (levels or {})]
    if lacking:
        raise ValueError(f"{len(lacking)} inputs not built: {lacking[:10]}")
    X = np.empty((len(frame), len(SHAPE) + len(features)), dtype=np.float64)
    X[:, :len(SHAPE)] = shape(frame["race"], frame["price"]).to_numpy(float)
    for k, c in enumerate(features, len(SHAPE)):
        X[:, k] = _codes(frame, c, levels).to_numpy(np.float64).astype(np.float32)
    return X


# ---------------------------------------------------------------------------------------------- the fit
def fit(frame: pd.DataFrame, features: list[str], trees: int | None = None, choose_from: str | None = None, levels: dict | None = None,
        num_threads: int = 2, tag: str = "", source: str = "", memory: dict | None = None):
    """(booster, meta) on out-of-sample prices. ``frame``: date, race, horse, price (WITH the memory), bsp, the features, and
    the raw column of any <name>_cat feature. ``trees``: fixed, or chosen (0 allowed: then it raises) by the error on the rows
    from ``choose_from`` (default: the last two calendar months), then all rows are fitted with that number."""
    import lightgbm as lgb
    d = frame.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d["race"] = d["date"] + "|" + d["race"].astype(str)
    for c in ("price", "bsp"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d["price"] > 1) & (d["bsp"] > 1)]
    d = d[d.groupby("race")["bsp"].transform("size") > 1].sort_values(["date", "race", "horse"], kind="stable").reset_index(drop=True)
    if d.duplicated(["race", "horse"]).any():
        raise ValueError("the same horse twice in a race")
    y = np.log(d["bsp"] / d["price"])
    y = (y - y.groupby(d["race"]).transform("mean")).to_numpy()
    levels = {c: (levels or {}).get(c) or sorted(d[c.removesuffix("_cat")].astype("string").dropna().unique().tolist())
              for c in features if c.endswith("_cat") and c.removesuffix("_cat") in d.columns}
    X, names, p = matrix(d, features, levels), SHAPE + list(features), {**PARAMS, "num_threads": num_threads}
    train = lambda i, n: lgb.train(p, lgb.Dataset(X[i], label=y[i], feature_name=names, free_raw_data=False), num_boost_round=n)  # noqa: E731
    chosen = None
    if trees is None:
        choose_from = choose_from or str(pd.Period(d["date"].max()[:7], "M") - 1) + "-01"
        a = (d["date"] < choose_from).to_numpy()
        if not a.any() or a.all():
            raise ValueError(f"no rows on one side of {choose_from}")
        b = train(a, MAX_TREES)
        er = {k: float(np.abs(y[~a] - (b.predict(X[~a], num_iteration=k) if k else 0.0)).mean()) for k in range(0, MAX_TREES + 1, STEP)}
        trees = min(er, key=er.get)
        chosen = {"from": choose_from, "error_no_trees": er[0], "error": er[trees]}
        if not trees:
            raise ValueError("no trees chosen: the price with the memory is the best this member can do")
    booster = train(np.ones(len(d), bool), trees)
    miss = np.isnan(X[:, len(SHAPE):]).mean(axis=0)
    return booster, {"tag": tag, "source": source, "base": BASE, "features": list(features), "shape": SHAPE, "levels": levels,
                     "params": PARAMS, "trees": int(trees), "chosen_on": chosen, "rows": len(d), "races": int(d["race"].nunique()),
                     "date_from": d["date"].min(), "date_to": d["date"].max(), "missing_share": dict(zip(features, miss.round(6).tolist())),
                     "never_missing": [c for c, m in zip(features, miss) if m == 0], "memory": memory,
                     "feature_fixes": feature_fixes.setting()}


def save(booster, meta: dict, folder: str | os.PathLike, name: str = "residual_member") -> str:
    """<folder>/<name>.txt and <name>_meta.json (which RESIDUAL_MEMBER_FILE names); the meta holds the model text's digest."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = booster.model_to_string()
    (folder / f"{name}.txt").write_text(text)
    out = folder / f"{name}_meta.json"
    out.write_text(json.dumps({**meta, "model_file": f"{name}.txt", "model_sha256": hashlib.sha256(text.encode()).hexdigest()}, indent=1))
    return str(out)


def load(meta_path: str | os.PathLike):
    """(booster, meta); raises when the model text is not the one the meta was written with, or its inputs are not the meta's."""
    import lightgbm as lgb
    meta_path = Path(meta_path)
    meta = json.loads(meta_path.read_text())
    text = meta_path.with_name(meta["model_file"]).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != meta["model_sha256"]:
        raise ValueError(f"{meta['model_file']} is not the file {meta_path.name} was written with")
    booster = lgb.Booster(model_str=text)
    if booster.feature_name() != SHAPE + list(meta["features"]) or meta.get("base") != BASE:
        raise ValueError("the model's inputs are not the ones the meta names")
    return booster, meta


# ---------------------------------------------------------------------------------------------- the price
def apply(frame: pd.DataFrame, booster, meta: dict, num_threads: int = 2) -> pd.DataFrame:
    """``frame`` (race, price, the features; one row a runner, any order) -> res_shift, res_known and price_res, its index kept."""
    race = pd.factorize(frame["race"].to_numpy())[0]
    px = pd.to_numeric(frame["price"], errors="coerce").to_numpy(float)
    r, features = pd.Series(race), list(meta["features"])
    whole = pd.Series(np.isfinite(px) & (px > 1)).groupby(r).transform("all") & (r.groupby(r).transform("size") > 1)
    X = matrix(frame.assign(race=race, price=np.where(whole, px, np.nan)), features, meta.get("levels"))
    F = X[:, len(SHAPE):]
    if len(frame) >= CARD_MIN:
        gone = [c for c, e in zip(features, np.isnan(F).all(axis=0)) if e and meta["missing_share"].get(c, 1.0) < 0.5]
        if gone:
            raise ValueError(f"{len(gone)} inputs empty for every runner: {gone[:10]}")
    never = [features.index(c) for c in meta["never_missing"]]
    known = whole.to_numpy() & ~np.isnan(F[:, never]).any(axis=1) & ~np.isnan(F).all(axis=1)
    z = pd.Series(np.nan, index=r.index)
    if known.any():
        z[known] = booster.predict(X[known], num_threads=num_threads)
    if not np.isfinite(z[known]).all():
        raise ValueError("a shift that is not a number")
    z = z - z.groupby(r).transform("mean")                         # over the runners it can read; NaN elsewhere
    new = pd.Series(px * np.exp(z))
    kept = (1 / pd.Series(px).where(known)).groupby(r).transform("sum") / (1 / new).groupby(r).transform("sum")
    new = np.maximum(new / kept, 1.01).where(known, px)
    return pd.DataFrame({"res_shift": np.where(known, z, 0.0), "res_known": known, "price_res": new.to_numpy(float)}, index=frame.index)


def maybe_apply(target_df: pd.DataFrame, file: str | None = None, replace: bool | None = None) -> pd.DataFrame:
    """The day's predictions with the member's column added (and, with ``replace``, in place of predicted_bfsp), or unchanged
    when no file is named or anything fails."""
    file = file if file is not None else os.environ.get(FILE_ENV)
    if not file:
        return target_df
    replace = os.environ.get(REPLACE_ENV, "").strip().lower() == "yes" if replace is None else replace
    try:
        booster, meta = load(file)
        if meta.get("feature_fixes") != feature_fixes.setting():
            raise ValueError(f"fitted on features with fixes {meta.get('feature_fixes')!r}, the card's have {feature_fixes.setting()!r}: refit it")
        if BASE not in target_df.columns:
            raise ValueError(f"no {BASE}: the member was fitted on the price with the miss memory (MISS_MEMORY_FILE)")
        if replace and "predicted_bfsp_pre_memory" not in target_df.columns:
            log.warning("residual member: MISS_MEMORY_REPLACE is not on, so the served price does not hold the memory the member "
                        "is built on; written beside it only")
            replace = False
        served, base = (pd.to_numeric(target_df[c], errors="coerce") for c in ("predicted_bfsp", BASE))
        name = target_df["horse_name"].fillna("").astype(str).str.strip().str.lower()
        race = pd.to_datetime(target_df["race_date"]).dt.strftime("%Y-%m-%d") + "|" + target_df["track"].astype(str).str.strip() + "|" \
            + target_df["race_time"].astype(str).str.strip()
        ok = name.ne("") & ~pd.DataFrame({"r": race, "h": name}).duplicated(keep=False)
        use = list(meta["features"]) + [c.removesuffix("_cat") for c in meta.get("levels") or {}]
        x = target_df[[c for c in dict.fromkeys(use) if c in target_df.columns]].assign(
            race=race, price=base.where(ok.groupby(race).transform("all")))        # a doubled or blank name keeps its race's prices
        got = apply(x, booster, meta)
        new = got["price_res"].where(x["price"].notna(), base)
        had = base > 1                                                          # a runner alone in its race is priced 1.0
        if not (np.isfinite(new[had]).all() and (new[had] > 1).all()):
            raise ValueError("a price that is not a price")
        move, k = np.log(new / base), got["res_known"]
        log.info(f"residual member ({meta.get('tag')}, {file}; fitted {meta['date_from']} to {meta['date_to']}, {meta['trees']} trees) "
                 f"{'SERVED' if replace else 'beside the served price (shadow)'}: {int(k.sum())} of {len(k)} runners read, "
                 f"{int((~k).sum())} kept their price; |log move| median {move.abs().median():.3f}, largest {move.abs().max():.3f}")
        out = target_df.copy()
        out["predicted_bfsp_residual"] = new
        if replace:
            out["predicted_bfsp_pre_residual"] = served
            out["predicted_bfsp"] = new
            if "predicted_win_prob_norm" in out.columns:
                p = 1.0 / new
                out["predicted_win_prob_norm"] = p / p.groupby(race).transform("sum")
        return out
    except Exception:  # noqa: BLE001 - never a reason not to serve
        log.warning(f"residual member NOT applied (prices unchanged):\n{traceback.format_exc()}")
        return target_df
